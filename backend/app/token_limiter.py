"""60-second sliding-window TPM TokenLimiter and per-user content-hash finding cache.

NOTE: TokenLimiter window and LLMRouter cooldown state are stored IN-MEMORY per process.
Run with a single worker (`uvicorn ... --workers 1`). For multi-worker horizontal scaling,
back limiter/cooldown state with Redis as a future step.
"""

import asyncio
from collections import OrderedDict, deque
import hashlib
import logging
from threading import Lock
import time
from typing import Any, Callable

from app.config import get_settings, get_tpm_limit_for_model

logger = logging.getLogger(__name__)

WINDOW_SECONDS = 60.0
SAFE_UTILIZATION = 0.85


class TokenLimiter:
    """Thread-safe 60-second sliding-window token limiter capped at 85% of TPM_LIMIT."""

    def __init__(
        self,
        tpm_limit: int,
        *,
        utilization: float = SAFE_UTILIZATION,
        window_seconds: float = WINDOW_SECONDS,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.tpm_limit = max(1, int(tpm_limit))
        self.utilization = utilization
        self.window_seconds = window_seconds
        self.budget = max(1, int(self.tpm_limit * self.utilization))
        self._clock = clock
        self._sleep_fn = sleep_fn
        self._events: deque[tuple[float, int]] = deque()
        self._lock = Lock()

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_seconds
        while self._events and self._events[0][0] <= cutoff:
            self._events.popleft()

    def used_tokens(self) -> int:
        with self._lock:
            self._prune(self._clock())
            return sum(tok for _ts, tok in self._events)

    def reset(self) -> None:
        """Clear recorded window events (used by tests for isolation)."""
        with self._lock:
            self._events.clear()

    def _reserve_or_wait_time(self, tokens: int) -> tuple[bool, float, float]:
        """Try to reserve tokens immediately; otherwise return wait time in seconds."""
        needed = max(1, int(tokens))
        now = self._clock()
        self._prune(now)
        used = sum(tok for _ts, tok in self._events)
        # If a single request itself exceeds the entire 85% window, allow once the window is empty
        if used + needed <= self.budget or (used == 0 and needed > self.budget):
            self._events.append((now, needed))
            return True, 0.0, now
        # Compute how long until enough older events expire to fit `needed`
        freed = 0
        wait = 0.1
        for ts, tok in self._events:
            freed += tok
            if used - freed + needed <= self.budget:
                wait = max(0.05, (ts + self.window_seconds) - now + 0.05)
                break
        return False, wait, now

    def time_until_available(self, tokens: int) -> float:
        """Return seconds until `tokens` fit in the 60s window (0.0 if room exists now)."""
        needed = max(1, int(tokens))
        with self._lock:
            now = self._clock()
            self._prune(now)
            used = sum(tok for _ts, tok in self._events)
            if used + needed <= self.budget or (used == 0 and needed > self.budget):
                return 0.0
            freed = 0
            for ts, tok in self._events:
                freed += tok
                if used - freed + needed <= self.budget:
                    return max(0.05, (ts + self.window_seconds) - now + 0.05)
            return max(0.05, self.window_seconds)

    def try_reserve(self, tokens: int) -> tuple[bool, float, float]:
        """Non-blocking reservation. Returns (acquired, wait_seconds, reserved_ts)."""
        needed = max(1, int(tokens))
        with self._lock:
            now = self._clock()
            self._prune(now)
            used = sum(tok for _ts, tok in self._events)
            if used + needed <= self.budget or (used == 0 and needed > self.budget):
                self._events.append((now, needed))
                return True, 0.0, now
            freed = 0
            wait = self.window_seconds
            for ts, tok in self._events:
                freed += tok
                if used - freed + needed <= self.budget:
                    wait = max(0.05, (ts + self.window_seconds) - now + 0.05)
                    break
            return False, wait, now

    def acquire_sync(self, estimated_tokens: int) -> float:
        """Block (sleep) until the 60s sliding window has room; return reservation timestamp."""
        while True:
            with self._lock:
                ok, wait, ts = self._reserve_or_wait_time(estimated_tokens)
            if ok:
                return ts
            logger.info(
                "TokenLimiter waiting %.2fs for TPM window (requested=%d, budget=%d/%d)",
                wait,
                estimated_tokens,
                self.budget,
                self.tpm_limit,
            )
            self._sleep_fn(wait)

    async def acquire(self, estimated_tokens: int) -> float:
        """Async acquire waiting via asyncio.sleep until enough TPM window frees up."""
        while True:
            with self._lock:
                ok, wait, ts = self._reserve_or_wait_time(estimated_tokens)
            if ok:
                return ts
            logger.info(
                "TokenLimiter (async) waiting %.2fs for TPM window (requested=%d, budget=%d/%d)",
                wait,
                estimated_tokens,
                self.budget,
                self.tpm_limit,
            )
            await asyncio.sleep(wait)

    def record_actual(self, reserved_ts: float, estimated_tokens: int, actual_tokens: int) -> None:
        """Replace an estimated reservation with actual token usage and log both for tuning."""
        actual = max(0, int(actual_tokens))
        with self._lock:
            for idx in range(len(self._events) - 1, -1, -1):
                ts, tok = self._events[idx]
                if ts == reserved_ts and tok == max(1, int(estimated_tokens)):
                    self._events[idx] = (ts, actual)
                    break
        logger.info(
            "LLM token usage: estimated=%d actual=%d (delta=%+d)",
            estimated_tokens,
            actual,
            actual - estimated_tokens,
        )


def extract_usage_tokens(message: Any) -> int | None:
    """Extract total actual tokens from a LangChain/Groq response message if present."""
    usage_meta = getattr(message, "usage_metadata", None)
    if isinstance(usage_meta, dict) and isinstance(usage_meta.get("total_tokens"), int):
        return usage_meta["total_tokens"]
    resp_meta = getattr(message, "response_metadata", None)
    if isinstance(resp_meta, dict):
        tok_usage = resp_meta.get("token_usage") or resp_meta.get("usage")
        if isinstance(tok_usage, dict) and isinstance(tok_usage.get("total_tokens"), int):
            return tok_usage["total_tokens"]
    return None


_LIMITER_LOCK = Lock()
_MODEL_LIMITERS: dict[str, tuple[TokenLimiter, int]] = {}
# Independent limiter per (key_id, model) pair — keys belong to separate Groq organizations
_PAIR_LIMITERS: dict[tuple[str, str], tuple[TokenLimiter, int]] = {}


def get_token_limiter(model: str | None = None) -> TokenLimiter:
    """Return a dedicated TokenLimiter per model so shared models share one 85% TPM window."""
    key = (model or "__default__").strip().lower() or "__default__"
    tpm = get_tpm_limit_for_model(model or "") if model else get_settings().tpm_limit
    with _LIMITER_LOCK:
        existing = _MODEL_LIMITERS.get(key)
        if existing is None or existing[1] != tpm:
            limiter = TokenLimiter(tpm_limit=tpm)
            _MODEL_LIMITERS[key] = (limiter, tpm)
            return limiter
        return existing[0]


def get_pair_token_limiter(key_id: str, model: str) -> TokenLimiter:
    """Return an independent TokenLimiter for a single (key_id, model) pair.

    Every key belongs to a separate Groq org, so limiter state is NEVER shared across keys.
    """
    norm_key = (key_id or "__default__").strip()
    norm_model = (model or "__default__").strip().lower()
    tpm = get_tpm_limit_for_model(model)
    pair = (norm_key, norm_model)
    with _LIMITER_LOCK:
        existing = _PAIR_LIMITERS.get(pair)
        if existing is None or existing[1] != tpm:
            limiter = TokenLimiter(tpm_limit=tpm)
            _PAIR_LIMITERS[pair] = (limiter, tpm)
            return limiter
        return existing[0]


def reset_all_token_limiters() -> None:
    """Clear all per-model and per-(key_id, model) TokenLimiter windows (used by tests)."""
    with _LIMITER_LOCK:
        for limiter, _tpm in _MODEL_LIMITERS.values():
            limiter.reset()
        for limiter, _tpm in _PAIR_LIMITERS.values():
            limiter.reset()
        _PAIR_LIMITERS.clear()


class FileReviewCache:
    """Bounded LRU cache storing non-secret per-file findings keyed by (user_scope, agent, sha256, model)."""

    def __init__(self, max_entries: int = 512) -> None:
        self._max_entries = max(1, max_entries)
        self._store: OrderedDict[tuple[str, str, str, str], list[dict]] = OrderedDict()
        self._lock = Lock()

    @staticmethod
    def content_hash(text: str) -> str:
        return hashlib.sha256((text or "").encode("utf-8", errors="ignore")).hexdigest()

    def get(self, user_scope: str, agent_name: str, model: str, text: str) -> list[dict] | None:
        key = (user_scope, agent_name, model, self.content_hash(text))
        with self._lock:
            val = self._store.get(key)
            if val is None:
                return None
            self._store.move_to_end(key)
            return [dict(item) for item in val]

    def set(self, user_scope: str, agent_name: str, model: str, text: str, findings: list[dict]) -> None:
        key = (user_scope, agent_name, model, self.content_hash(text))
        with self._lock:
            self._store[key] = [dict(item) for item in findings]
            self._store.move_to_end(key)
            while len(self._store) > self._max_entries:
                self._store.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()


class IncrementalRepoCache:
    """Per-(user, repo, branch, model, group) file hash store for incremental reviews."""

    def __init__(self, max_scopes: int = 128) -> None:
        self._max_scopes = max(1, max_scopes)
        self._scopes: OrderedDict[tuple[str, str, str, str, str], dict[str, tuple[str, list[dict]]]] = OrderedDict()
        self._lock = Lock()

    def get_file(
        self,
        user_scope: str,
        repo: str,
        branch: str,
        model: str,
        group_name: str,
        filename: str,
        text: str,
    ) -> list[dict] | None:
        scope_key = (user_scope, repo, branch or "__default__", model, group_name)
        digest = FileReviewCache.content_hash(text)
        with self._lock:
            bucket = self._scopes.get(scope_key)
            if bucket is None:
                return None
            entry = bucket.get(filename)
            if entry is None or entry[0] != digest:
                return None
            self._scopes.move_to_end(scope_key)
            return [dict(item) for item in entry[1]]

    def set_file(
        self,
        user_scope: str,
        repo: str,
        branch: str,
        model: str,
        group_name: str,
        filename: str,
        text: str,
        findings: list[dict],
    ) -> None:
        scope_key = (user_scope, repo, branch or "__default__", model, group_name)
        digest = FileReviewCache.content_hash(text)
        with self._lock:
            bucket = self._scopes.get(scope_key)
            if bucket is None:
                bucket = {}
                self._scopes[scope_key] = bucket
            bucket[filename] = (digest, [dict(item) for item in findings])
            self._scopes.move_to_end(scope_key)
            while len(self._scopes) > self._max_scopes:
                self._scopes.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._scopes.clear()


_FILE_CACHE = FileReviewCache()
_INCREMENTAL_CACHE = IncrementalRepoCache()


def get_file_review_cache() -> FileReviewCache:
    return _FILE_CACHE


def get_incremental_repo_cache() -> IncrementalRepoCache:
    return _INCREMENTAL_CACHE
