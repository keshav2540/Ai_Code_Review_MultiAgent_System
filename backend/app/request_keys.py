"""Request-scoped decrypted user secret context (never cached, logged, or persisted in memory)."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
import logging
from threading import Lock
import time
import uuid

from app.config import USER_SECRET_DEFS, USER_SECRET_MAP, get_default_groq_model
from app.crypto_service import decrypt_secret
from app.db import get_users_collection
from app.errors import MissingUserKeyError, ReviewPipelineException, make_error

GROQ_MODEL_CTX_KEY = "__GROQ_MODEL__"

logger = logging.getLogger(__name__)

# Holds decrypted keys ONLY for the lifetime of a single authenticated review request.
_ACTIVE_USER_KEYS: ContextVar[dict[str, str] | None] = ContextVar(
    "active_user_keys", default=None
)

# Thread-safe short-lived vault so LangGraph parallel worker threads (which do NOT
# inherit ContextVars automatically) can read the request's decrypted keys via an
# opaque UUID token. Every entry is popped and wiped in finally: when the run ends,
# and expired entries (> 15 minutes) are swept automatically on access.
RUN_KEY_VAULT_TTL_SECONDS = 900.0  # 15 minutes
_RUN_KEY_VAULT: dict[str, tuple[dict[str, str], float]] = {}
_VAULT_LOCK = Lock()


def sweep_expired_run_keys(now: float | None = None) -> int:
    """Remove and wipe any vault entries older than RUN_KEY_VAULT_TTL_SECONDS."""
    cutoff = (time.monotonic() if now is None else now) - RUN_KEY_VAULT_TTL_SECONDS
    expired_buckets: list[dict[str, str]] = []
    with _VAULT_LOCK:
        expired_ids = [
            rid for rid, (_bucket, created_at) in _RUN_KEY_VAULT.items() if created_at < cutoff
        ]
        for rid in expired_ids:
            entry = _RUN_KEY_VAULT.pop(rid, None)
            if entry is not None:
                expired_buckets.append(entry[0])
    for bucket in expired_buckets:
        bucket.clear()
    if expired_buckets:
        logger.warning("Swept %d expired entry/entries from _RUN_KEY_VAULT.", len(expired_buckets))
    return len(expired_buckets)


def register_run_keys(keys: dict[str, str]) -> str:
    """Register decrypted keys under an opaque UUID for one LangGraph run."""
    sweep_expired_run_keys()
    run_id = uuid.uuid4().hex
    with _VAULT_LOCK:
        _RUN_KEY_VAULT[run_id] = (dict(keys), time.monotonic())
    return run_id


def clear_run_keys(run_id: str | None) -> None:
    """Remove and wipe decrypted keys for a finished LangGraph run."""
    if not run_id:
        return
    with _VAULT_LOCK:
        entry = _RUN_KEY_VAULT.pop(run_id, None)
    if entry is not None:
        entry[0].clear()


@contextmanager
def bind_run_keys(state: dict | None) -> Iterator[None]:
    """Bind the run's decrypted keys into the current worker thread's ContextVar."""
    sweep_expired_run_keys()
    run_id = state.get("_run_key_id") if isinstance(state, dict) else None
    if not run_id:
        yield
        return
    with _VAULT_LOCK:
        entry = _RUN_KEY_VAULT.get(run_id)
        snapshot = dict(entry[0]) if entry is not None else None
    if snapshot is None:
        yield
        return
    with use_user_keys(snapshot):
        snapshot.clear()
        yield


def in_user_request_context() -> bool:
    """Return True when running inside an authenticated user review request."""
    return _ACTIVE_USER_KEYS.get() is not None


def get_request_key(key_name: str) -> str | None:
    """Fetch a decrypted key from the current request context, or None if absent."""
    ctx = _ACTIVE_USER_KEYS.get()
    if ctx is None:
        return None
    return ctx.get(key_name)


def require_request_key(key_name: str, *, stage: str = "secrets") -> str:
    """Fail closed: return the active user's key from request context or raise MissingUserKeyError."""
    value = get_request_key(key_name)
    if not value:
        spec = USER_SECRET_MAP.get(key_name)
        raise MissingUserKeyError(key_name, label=spec.label if spec else key_name, stage=stage)
    return value


def get_request_groq_model() -> str:
    """Return the active run's Groq model preference, falling back fresh to server env (no lru_cache)."""
    override = get_request_key(GROQ_MODEL_CTX_KEY)
    if isinstance(override, str) and override.strip():
        return override.strip()
    return get_default_groq_model()


def load_user_review_keys(
    user_id: str,
    *,
    require_groq: bool = True,
    require_github: bool = True,
) -> dict[str, str]:
    """Decrypt a user's saved secrets from MongoDB for one request; fail clearly if required keys are missing."""
    required_names: list[str] = []
    if require_github:
        required_names.append("GITHUB_TOKEN")
    if require_groq:
        required_names.append("GROQ_API_KEY")

    keys: dict[str, str] = {}
    for spec in USER_SECRET_DEFS:
        try:
            value = decrypt_secret(user_id, spec.name)
        except RuntimeError as exc:
            raise ReviewPipelineException(
                make_error(
                    "SECRET_DECRYPTION_FAILED",
                    stage="secrets",
                    root_cause=f"Saved secret '{spec.name}' could not be decrypted.",
                    suggested_fix=f"Open Settings and re-save your {spec.label}, or verify server ENCRYPTION_KEY.",
                ),
                status_code=500,
            ) from exc
        if value:
            keys[spec.name] = value

    for req_name in required_names:
        if not keys.get(req_name):
            # Support users who configured keys in the multi-key Groq KeyPool (or GROQ_API_KEYS seed)
            if req_name == "GROQ_API_KEY":
                from app.key_pool import KeyPool

                pool = KeyPool.load_for_user(user_id)
                try:
                    active = pool.active_entries
                    if active:
                        keys["GROQ_API_KEY"] = active[0].plaintext
                        continue
                finally:
                    pool.wipe()
            label = USER_SECRET_MAP[req_name].label
            raise MissingUserKeyError(req_name, label=label, stage="secrets")

    # Read non-secret per-user GROQ_MODEL preference fresh from MongoDB on every run
    user_doc = get_users_collection().find_one({"user_id": user_id}, {"groq_model": 1})
    user_model = user_doc.get("groq_model") if isinstance(user_doc, dict) else None
    if isinstance(user_model, str) and user_model.strip():
        keys[GROQ_MODEL_CTX_KEY] = user_model.strip()
    else:
        keys[GROQ_MODEL_CTX_KEY] = get_default_groq_model()

    return keys


@contextmanager
def use_user_keys(keys: dict[str, str]) -> Iterator[None]:
    """Bind decrypted keys to the current execution context and wipe immediately on exit."""
    token = _ACTIVE_USER_KEYS.set(dict(keys))
    try:
        yield
    finally:
        # Clear local dict contents before resetting ContextVar
        active = _ACTIVE_USER_KEYS.get()
        if isinstance(active, dict):
            active.clear()
        try:
            _ACTIVE_USER_KEYS.reset(token)
        except ValueError:
            # Generator was exited from a different threadpool Context (e.g. FastAPI StreamingResponse)
            _ACTIVE_USER_KEYS.set(None)
