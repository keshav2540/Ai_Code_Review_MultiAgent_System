"""Shared LLMRouter: model-first then key-fallback routing with per-(key_id, model) TokenLimiters.

NOTE: Cooldowns, usage stats, and TokenLimiter windows are stored IN-MEMORY per process.
Run with a single worker (`uvicorn ... --workers 1`). For multi-worker deployments,
move cooldown/limiter state to Redis as a future step.
"""

from collections import defaultdict
from datetime import datetime, timezone
import logging
from threading import Lock
import time
from typing import Any, Callable

from app.config import (
    get_agent_models,
    get_model_fallback,
    get_settings,
)
from app.errors import extract_retry_after_seconds, is_http_413
from app.key_pool import KeyEntry, KeyPool
from app.log_filter import redact_secrets
from app.token_limiter import extract_usage_tokens, get_pair_token_limiter

logger = logging.getLogger(__name__)


class AllCombosExhaustedError(RuntimeError):
    """Raised when every (key, model) combo is cooling down, invalid, or failing after max wait."""


def _http_status(exc: Exception) -> int | None:
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status
    resp = getattr(exc, "response", None)
    r_status = getattr(resp, "status_code", None)
    if isinstance(r_status, int):
        return r_status
    text = str(exc)
    for code in (429, 413, 401, 403, 500, 502, 503, 504):
        if f" {code}" in text or f"code: {code}" in text or f"code': {code}" in text:
            return code
    return None


def _is_connection_error(exc: Exception) -> bool:
    return "connection" in type(exc).__name__.lower()


def _is_5xx_or_timeout(exc: Exception) -> bool:
    status = _http_status(exc)
    if status is not None and 500 <= status <= 599:
        return True
    if _is_connection_error(exc):
        return True
    name = type(exc).__name__.lower()
    text = str(exc).lower()
    return "timeout" in name or "timed out" in text or "connection reset" in text


class LLMRouter:
    """Routes calls across (key, model) pairs: exhaust all models on current key, then next key."""

    def __init__(
        self,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
        default_cooldown_seconds: float = 60.0,
    ) -> None:
        self._clock = clock
        self._sleep_fn = sleep_fn
        self._default_cooldown = default_cooldown_seconds
        self._lock = Lock()
        self._cooldowns: dict[tuple[str, str], float] = {}
        self._invalid_keys: set[str] = set()
        self._stats: dict[tuple[str, str], dict[str, Any]] = defaultdict(
            lambda: {
                "calls": 0,
                "errors_429": 0,
                "errors_413": 0,
                "errors_auth": 0,
                "errors_5xx": 0,
                "tokens_estimated": 0,
                "tokens_actual": 0,
                "last_used_at": None,
                "last_fallback_reason": "",
            }
        )

    def reset(self) -> None:
        with self._lock:
            self._cooldowns.clear()
            self._invalid_keys.clear()
            self._stats.clear()

    def clear_key_invalid(self, key_id: str) -> None:
        """Called after a successful manual re-test of a previously invalid key."""
        with self._lock:
            self._invalid_keys.discard(key_id)

    def is_key_invalid(self, key_id: str) -> bool:
        with self._lock:
            return key_id in self._invalid_keys

    def cooldown_remaining(self, key_id: str, model: str) -> float:
        with self._lock:
            deadline = self._cooldowns.get((key_id, model), 0.0)
            rem = deadline - self._clock()
            if rem <= 0:
                self._cooldowns.pop((key_id, model), None)
                return 0.0
            return rem

    def set_cooldown(self, key_id: str, model: str, seconds: float) -> None:
        dur = max(1.0, float(seconds))
        with self._lock:
            self._cooldowns[(key_id, model)] = self._clock() + dur

    def build_model_order(
        self,
        agent_name: str,
        *,
        model_fallback: tuple[str, ...] | None = None,
        override_model: str | None = None,
    ) -> list[str]:
        """Build ordered model list: optional per-agent override first, then MODEL_FALLBACK."""
        base = list(model_fallback or get_model_fallback())
        first = override_model or get_agent_models().get(agent_name)
        if first:
            return [first] + [m for m in base if m != first]
        return base

    def _record_stat(
        self,
        key_id: str,
        model: str,
        *,
        calls: int = 0,
        err_field: str | None = None,
        est: int = 0,
        actual: int = 0,
        reason: str = "",
    ) -> None:
        with self._lock:
            bucket = self._stats[(key_id, model)]
            bucket["calls"] += calls
            if err_field:
                bucket[err_field] += 1
            bucket["tokens_estimated"] += est
            bucket["tokens_actual"] += actual
            bucket["last_used_at"] = datetime.now(timezone.utc).isoformat()
            if reason:
                bucket["last_fallback_reason"] = redact_secrets(reason)[:200]

    def call_with_fallback(
        self,
        *,
        agent_name: str,
        key_pool: KeyPool,
        estimated_tokens: int,
        invoke_fn: Callable[[KeyEntry, str], Any],
        start_key_index: int | None = None,
        model_fallback: tuple[str, ...] | None = None,
        override_model: str | None = None,
        max_total_wait: float | None = None,
        on_invalid_key: Callable[[KeyEntry], None] | None = None,
    ) -> tuple[Any, KeyEntry, str]:
        """Execute invoke_fn(key_entry, model) following model-first, then key fallback.

        Bubbles HTTP 413 immediately WITHOUT rotating keys so the batching layer can split.
        """
        max_wait = get_settings().max_router_wait_seconds if max_total_wait is None else max_total_wait
        models = self.build_model_order(
            agent_name,
            model_fallback=model_fallback,
            override_model=override_model,
        )
        rotated = key_pool.rotated_entries(start_key_index)
        if not rotated:
            raise AllCombosExhaustedError("No active Groq API keys available in KeyPool.")

        waited_so_far = 0.0
        attempt = 0
        fallback_reason = ""
        last_error_msg = ""

        while True:
            attempted_any = False
            earliest_wait: float | None = None
            has_usable_key = False

            # IMPORTANT FALLBACK ORDER: exhaust all models on current key first, then next key
            for key in rotated:
                if self.is_key_invalid(key.id):
                    continue
                has_usable_key = True

                for model in models:
                    cd = self.cooldown_remaining(key.id, model)
                    if cd > 0:
                        earliest_wait = cd if earliest_wait is None else min(earliest_wait, cd)
                        fallback_reason = f"cooldown({cd:.1f}s)"
                        continue

                    limiter = get_pair_token_limiter(key.id, model)
                    acquired, win_wait, reserved_ts = limiter.try_reserve(estimated_tokens)
                    if not acquired:
                        earliest_wait = win_wait if earliest_wait is None else min(earliest_wait, win_wait)
                        fallback_reason = f"tpm_window({win_wait:.1f}s)"
                        continue

                    attempted_any = True
                    # Up to 2 tries on the same combo ONLY for transient 5xx / timeout
                    for same_combo_try in range(2):
                        attempt += 1
                        started = time.perf_counter()
                        try:
                            resp = invoke_fn(key, model)
                            duration_ms = (time.perf_counter() - started) * 1000.0
                            actual = extract_usage_tokens(resp)
                            if actual is not None:
                                limiter.record_actual(reserved_ts, estimated_tokens, actual)
                            self._record_stat(
                                key.id,
                                model,
                                calls=1,
                                est=estimated_tokens,
                                actual=actual or 0,
                                reason=fallback_reason,
                            )
                            logger.info(
                                "LLMRouter call ok agent=%s key_label=%s model=%s attempt=%d "
                                "est_tokens=%d actual_tokens=%s duration_ms=%.1f fallback_reason=%s",
                                agent_name,
                                key.label,
                                model,
                                attempt,
                                estimated_tokens,
                                actual if actual is not None else "n/a",
                                duration_ms,
                                fallback_reason or "none",
                            )
                            return resp, key, model
                        except Exception as exc:
                            duration_ms = (time.perf_counter() - started) * 1000.0
                            safe_err = redact_secrets(str(exc))[:240]
                            last_error_msg = f"{type(exc).__name__}: {safe_err}"
                            status = _http_status(exc)

                            # 413: DO NOT rotate keys — release reservation and bubble for split-and-retry
                            if is_http_413(exc):
                                limiter.record_actual(reserved_ts, estimated_tokens, 0)
                                self._record_stat(key.id, model, err_field="errors_413", reason="http_413_split")
                                logger.warning(
                                    "LLMRouter HTTP 413 agent=%s key_label=%s model=%s attempt=%d "
                                    "duration_ms=%.1f (bubbling to split batch; NOT rotating key)",
                                    agent_name,
                                    key.label,
                                    model,
                                    attempt,
                                    duration_ms,
                                )
                                raise

                            # 401/403: mark key invalid permanently until re-tested; move to next key
                            if status in (401, 403):
                                limiter.record_actual(reserved_ts, estimated_tokens, 0)
                                with self._lock:
                                    self._invalid_keys.add(key.id)
                                self._record_stat(key.id, model, err_field="errors_auth", reason=f"http_{status}_invalid_key")
                                logger.warning(
                                    "LLMRouter invalid key (%s) agent=%s key_label=%s model=%s attempt=%d "
                                    "fallback_reason=invalid_key",
                                    status,
                                    agent_name,
                                    key.label,
                                    model,
                                    attempt,
                                )
                                if on_invalid_key is not None:
                                    try:
                                        on_invalid_key(key)
                                    except Exception:
                                        logger.warning("on_invalid_key callback failed for key_id=%s", key.id)
                                fallback_reason = f"invalid_key_{status}"
                                break  # break out of model loop? handled below

                            # 429: cool down this (key, model) combo and try next combo
                            if status == 429:
                                retry_after = extract_retry_after_seconds(exc) or self._default_cooldown
                                limiter.record_actual(reserved_ts, estimated_tokens, 0)
                                self.set_cooldown(key.id, model, retry_after)
                                self._record_stat(key.id, model, err_field="errors_429", reason=f"http_429_cooldown_{retry_after:.0f}s")
                                logger.warning(
                                    "LLMRouter HTTP 429 agent=%s key_label=%s model=%s attempt=%d "
                                    "cooldown=%.1fs duration_ms=%.1f fallback_reason=rate_limit_429",
                                    agent_name,
                                    key.label,
                                    model,
                                    attempt,
                                    retry_after,
                                    duration_ms,
                                )
                                fallback_reason = f"http_429_{model}"
                                break

                            # 5xx / timeout: retry same combo once, then advance
                            if _is_5xx_or_timeout(exc):
                                self._record_stat(key.id, model, err_field="errors_5xx", reason="transient_5xx_timeout")
                                logger.warning(
                                    "LLMRouter 5xx/timeout agent=%s key_label=%s model=%s attempt=%d "
                                    "same_try=%d duration_ms=%.1f err=%s",
                                    agent_name,
                                    key.label,
                                    model,
                                    attempt,
                                    same_combo_try + 1,
                                    duration_ms,
                                    safe_err,
                                )
                                if same_combo_try == 0:
                                    continue
                                limiter.record_actual(reserved_ts, estimated_tokens, 0)
                                fallback_reason = f"5xx_timeout_{model}"
                                break

                            # 404 model_not_found: skip this model and try next fallback model immediately
                            if status == 404 or "model_not_found" in safe_err.lower() or "does not exist" in safe_err.lower():
                                limiter.record_actual(reserved_ts, estimated_tokens, 0)
                                self.set_cooldown(key.id, model, 3600.0)
                                logger.warning(
                                    "LLMRouter model unavailable (404) agent=%s key_label=%s model=%s (skipping to next model)",
                                    agent_name,
                                    key.label,
                                    model,
                                )
                                fallback_reason = f"model_not_found_{model}"
                                break

                            # Any other non-retryable error (e.g. bad JSON schema) -> bubble directly
                            limiter.record_actual(reserved_ts, estimated_tokens, 0)
                            raise

                    if self.is_key_invalid(key.id):
                        break  # skip remaining models on this invalid key immediately

            if not has_usable_key:
                raise AllCombosExhaustedError(
                    redact_secrets("All Groq API keys are marked invalid. Re-test or add a valid key in Settings.")
                )

            if earliest_wait is None:
                raise AllCombosExhaustedError(
                    redact_secrets(
                        f"All (key, model) combinations failed for agent '{agent_name}'. Last error: {last_error_msg}"
                    )
                )

            if not attempted_any and waited_so_far + earliest_wait <= max_wait:
                sleep_for = max(0.05, earliest_wait)
                logger.info(
                    "LLMRouter all combos busy/cooling for agent=%s; waiting %.2fs (waited=%.2fs/%.2fs)",
                    agent_name,
                    sleep_for,
                    waited_so_far,
                    max_wait,
                )
                self._sleep_fn(sleep_for)
                waited_so_far += sleep_for
                continue

            if attempted_any and waited_so_far < max_wait and earliest_wait is not None:
                # We exhausted newly attempted combos and only cooled combos remain; wait once if within cap
                if waited_so_far + earliest_wait <= max_wait:
                    sleep_for = max(0.05, earliest_wait)
                    self._sleep_fn(sleep_for)
                    waited_so_far += sleep_for
                    continue

            raise AllCombosExhaustedError(
                redact_secrets(
                    f"All (key, model) combinations exhausted for agent '{agent_name}' "
                    f"(waited {waited_so_far:.1f}s / max {max_wait:.1f}s). Last error: {last_error_msg}"
                )
            )

    def get_stats(self, masked_keys: list[dict]) -> list[dict]:
        """Return per-key masked usage and per-model cooldown seconds remaining."""
        now = self._clock()
        out: list[dict] = []
        with self._lock:
            for meta in masked_keys:
                kid = meta["id"]
                models_stats: dict[str, dict[str, Any]] = {}
                any_cooling = False
                for (sk, sm), st in self._stats.items():
                    if sk != kid:
                        continue
                    cd = max(0.0, self._cooldowns.get((sk, sm), 0.0) - now)
                    if cd > 0:
                        any_cooling = True
                    models_stats[sm] = {**st, "cooldown_remaining_seconds": round(cd, 1)}
                for (ck, cm), deadline in self._cooldowns.items():
                    if ck == kid and cm not in models_stats:
                        cd = max(0.0, deadline - now)
                        if cd > 0:
                            any_cooling = True
                            models_stats[cm] = {
                                "calls": 0,
                                "cooldown_remaining_seconds": round(cd, 1),
                            }
                status = meta.get("status", "active")
                if kid in self._invalid_keys:
                    status = "invalid"
                elif any_cooling and status == "active":
                    status = "cooling_down"
                out.append(
                    {
                        "id": kid,
                        "label": meta.get("label", "Key"),
                        "masked_preview": meta.get("masked_preview", "****"),
                        "enabled": bool(meta.get("enabled", True)),
                        "status": status,
                        "models": models_stats,
                    }
                )
        return out


_ROUTER_LOCK = Lock()
_SHARED_ROUTER: LLMRouter | None = None


def get_shared_llm_router() -> LLMRouter:
    """Return the process-shared LLMRouter (single worker; Redis for multi-worker is a future step)."""
    global _SHARED_ROUTER
    with _ROUTER_LOCK:
        if _SHARED_ROUTER is None:
            _SHARED_ROUTER = LLMRouter()
        return _SHARED_ROUTER
