"""Shared MongoDB Atlas client lifecycle, index setup, and NoSQL-injection validators."""

import logging
from typing import Any
from pymongo import ASCENDING, DESCENDING, MongoClient
from pymongo.collection import Collection
from pymongo.database import Database

from app.config import get_settings

logger = logging.getLogger(__name__)

_client: MongoClient | None = None
_db: Database | None = None


def assert_plain_str(value: Any, field_name: str) -> str:
    """Validate that a query field is a plain non-empty string (blocks dict/$operator injection)."""
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a plain string")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} cannot be empty")
    if "$" in cleaned or "\x00" in cleaned:
        raise ValueError(f"{field_name} contains disallowed characters")
    return cleaned


REVIEW_TTL_SECONDS = 2592000  # 30 days


def ensure_indexes(db: Database) -> None:
    """Create required unique, lookup, and TTL indexes idempotently."""
    db["users"].create_index([("user_id", ASCENDING)], unique=True, name="uniq_users_user_id")
    db["user_secrets"].create_index(
        [("user_id", ASCENDING), ("key_name", ASCENDING)],
        unique=True,
        name="uniq_user_secrets_user_key",
    )
    reviews = db["reviews"]
    reviews.create_index([("review_id", ASCENDING)], unique=True, name="uniq_reviews_review_id")
    reviews.create_index(
        [("owner_user_id", ASCENDING), ("created_at", DESCENDING)],
        name="idx_reviews_owner_created",
    )
    reviews.create_index(
        [("created_at", ASCENDING)],
        expireAfterSeconds=REVIEW_TTL_SECONDS,
        name="ttl_reviews_created_at",
    )
    rate_limits = db["rate_limits"]
    rate_limits.create_index([("bucket_key", ASCENDING)], unique=True, name="uniq_rate_limits_bucket")
    rate_limits.create_index(
        [("expires_at", ASCENDING)],
        expireAfterSeconds=0,
        name="ttl_rate_limits_expires_at",
    )


def init_db() -> Database:
    """Initialize the single shared MongoClient and ensure indexes exist."""
    global _client, _db
    if _db is not None:
        return _db
    settings = get_settings()
    if not settings.mongodb_uri:
        raise RuntimeError(
            "MONGODB_URI is missing. Set your MongoDB Atlas connection string (mongodb+srv://...) in backend/.env."
        )
    _client = MongoClient(settings.mongodb_uri, serverSelectionTimeoutMS=10000)
    _db = _client[settings.mongodb_db_name]
    ensure_indexes(_db)
    logger.info("Connected to MongoDB database '%s' and ensured indexes.", settings.mongodb_db_name)
    return _db


def get_db() -> Database:
    """Return the active shared Database instance."""
    if _db is None:
        return init_db()
    return _db


def get_users_collection() -> Collection:
    return get_db()["users"]


def get_user_secrets_collection() -> Collection:
    return get_db()["user_secrets"]


def get_reviews_collection() -> Collection:
    return get_db()["reviews"]


def get_rate_limits_collection() -> Collection:
    return get_db()["rate_limits"]


def set_db_client_for_tests(client: Any, db_name: str = "reviewbot_test") -> Database:
    """Inject a mongomock (or isolated test) MongoClient and create indexes."""
    global _client, _db
    _client = client
    _db = client[db_name]
    ensure_indexes(_db)
    return _db


def close_db() -> None:
    """Close the shared MongoClient cleanly on application shutdown."""
    global _client, _db
    if _client is not None:
        try:
            _client.close()
        except Exception:
            pass
    _client = None
    _db = None
