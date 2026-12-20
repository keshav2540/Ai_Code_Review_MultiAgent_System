"""Swappable MongoDB-backed rate limiter (TTL-indexed fixed window) + safe proxy IP extraction."""

from datetime import datetime, timedelta, timezone
import logging
import time
from typing import Protocol

from fastapi import Request
from pymongo import ReturnDocument
from pymongo.errors import DuplicateKeyError

from app.config import get_settings
from app.db import assert_plain_str, get_rate_limits_collection
from app.errors import ReviewPipelineException, make_error

logger = logging.getLogger(__name__)


class RateLimiter(Protocol):
    """Minimal interface so MongoDB can be swapped for Redis or another store later."""

    def allow(self, scope: str, identity: str, limit: int, window_seconds: int = 60) -> tuple[bool, int]:
        """Record one hit and return (allowed, retry_after_seconds)."""
        ...


class MongoRateLimiter:
    """MongoDB fixed-window counter backed by a TTL index on `expires_at`."""

    def allow(self, scope: str, identity: str, limit: int, window_seconds: int = 60) -> tuple[bool, int]:
        if limit <= 0:
            return True, 0

        clean_scope = assert_plain_str(scope, "scope")
        clean_id = assert_plain_str(identity, "identity")
        now_ts = int(time.time())
        window_id = now_ts // window_seconds
        window_end = (window_id + 1) * window_seconds
        retry_after = max(1, window_end - now_ts)
        bucket_key = f"{clean_scope}:{clean_id}:{window_id}"
        expires_at = datetime.fromtimestamp(window_end + window_seconds, tz=timezone.utc)

        col = get_rate_limits_collection()
        try:
            doc = col.find_one_and_update(
                {"bucket_key": bucket_key},
                {
                    "$inc": {"count": 1},
                    "$setOnInsert": {"expires_at": expires_at, "scope": clean_scope},
                },
                upsert=True,
                return_document=ReturnDocument.AFTER,
            )
        except DuplicateKeyError:
            # Concurrent upsert won the race; retry increment once
            doc = col.find_one_and_update(
                {"bucket_key": bucket_key},
                {"$inc": {"count": 1}},
                return_document=ReturnDocument.AFTER,
            )
        count = int((doc or {}).get("count", 1))
        return count <= limit, retry_after


_limiter: RateLimiter = MongoRateLimiter()


def get_rate_limiter() -> RateLimiter:
    return _limiter


def reset_rate_limits() -> None:
    """Clear all rate-limit buckets in MongoDB (used by tests)."""
    try:
        get_rate_limits_collection().delete_many({})
    except Exception:
        pass


def get_real_client_ip(request: Request) -> str:
    """Extract the real client IP safely behind Render's proxy (trusting only configured proxy hops).

    Clients can prepend fake entries to X-Forwarded-For, so we count backwards
    from the right edge appended by the trusted proxy hop(s).
    """
    hops = get_settings().trust_proxy_hops
    direct_ip = request.client.host if request.client else "unknown"
    if hops <= 0:
        return direct_ip

    xff = request.headers.get("x-forwarded-for", "").strip()
    if not xff:
        return direct_ip

    parts = [part.strip() for part in xff.split(",") if part.strip()]
    if not parts:
        return direct_ip

    # Rightmost `hops` entries come from trusted proxies; the client IP sits at -hops
    idx = max(0, len(parts) - hops)
    candidate = parts[idx]
    return candidate[:64] if candidate else direct_ip


def check_rate_limit(
    *,
    scope: str,
    identity: str,
    limit: int,
    stage: str,
    summary: str | None = None,
    window_seconds: int = 60,
) -> None:
    """Raise HTTP 429 ReviewPipelineException with Retry-After when limit is exceeded."""
    allowed, retry_after = get_rate_limiter().allow(scope, identity, limit, window_seconds)
    if not allowed:
        err = make_error(
            "API_RATE_LIMIT",
            stage=stage,
            summary=summary or f"Rate limit exceeded for {scope}. Please retry shortly.",
            root_cause=f"Exceeded {limit} requests per {window_seconds}s for {scope}.",
            suggested_fix=f"Wait {retry_after} second(s) and try again.",
        )
        raise ReviewPipelineException(err, status_code=429, headers={"Retry-After": str(retry_after)})
