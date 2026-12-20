"""Shared mongomock auth helper for API tests."""

import base64
import os
from unittest.mock import patch

from fastapi.testclient import TestClient
import mongomock

from app.auth import reset_login_rate_limits
from app.config import get_settings
from app.crypto_service import encrypt_secret
from app.db import set_db_client_for_tests

TEST_ENC_KEY = base64.b64encode(b"0" * 32).decode("ascii")
TEST_JWT_SECRET = "test-jwt-secret-key-for-api-tests-123456"


def setup_authenticated_client(app, *, user_id: str = "test_user", save_keys: bool = True):
    """Patch required auth/crypto env vars, bind mongomock, register user, and return (client, env_patch)."""
    env_patch = patch.dict(
        os.environ,
        {
            "MONGODB_URI": "mongodb://mock-local/test",
            "MONGODB_DB_NAME": "reviewbot_test",
            "JWT_SECRET": TEST_JWT_SECRET,
            "ENCRYPTION_KEY": TEST_ENC_KEY,
            "ENCRYPTION_KEY_VERSION": "1",
            "COOKIE_SECURE": "false",
            "LOGIN_RATE_LIMIT_PER_MINUTE": "50",
        },
    )
    env_patch.start()
    get_settings.cache_clear()
    set_db_client_for_tests(mongomock.MongoClient(), "reviewbot_test")
    reset_login_rate_limits()
    client = TestClient(app)
    client.post("/auth/register", json={"user_id": user_id, "password": "TestPassword123!"})
    if save_keys:
        encrypt_secret(user_id, "GROQ_API_KEY", "gsk_TestMockGroqKey123456")
        encrypt_secret(user_id, "GITHUB_TOKEN", "ghp_TestMockGitHubToken123456")
    return client, env_patch
