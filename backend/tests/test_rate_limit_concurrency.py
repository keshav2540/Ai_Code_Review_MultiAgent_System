"""Tests for Phase 3: MongoDB rate limiter, proxy IP extraction, concurrency semaphore, vault TTL & PyGithub retry."""

import base64
import os
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import mongomock

from app.config import get_settings
from app.crypto_service import encrypt_secret
from app.db import get_rate_limits_collection, set_db_client_for_tests
from app.main import _get_review_semaphore, app
from app.rate_limit import get_real_client_ip, reset_rate_limits
from app.request_keys import _RUN_KEY_VAULT, register_run_keys, sweep_expired_run_keys, use_user_keys

TEST_ENC_KEY = base64.b64encode(os.urandom(32)).decode("ascii")
TEST_JWT_SECRET = "test-jwt-secret-key-for-phase3-tests-123456"


class TestRateLimitAndConcurrency(unittest.TestCase):
    def setUp(self) -> None:
        self.env_patch = patch.dict(
            os.environ,
            {
                "MONGODB_URI": "mongodb://mock-local/test",
                "MONGODB_DB_NAME": "reviewbot_test",
                "JWT_SECRET": TEST_JWT_SECRET,
                "ENCRYPTION_KEY": TEST_ENC_KEY,
                "ENCRYPTION_KEY_VERSION": "1",
                "COOKIE_SECURE": "false",
                "LOGIN_RATE_LIMIT_PER_MINUTE": "5",
                "REGISTER_RATE_LIMIT_PER_MINUTE": "2",
                "SETTINGS_RATE_LIMIT_PER_MINUTE": "30",
                "SETTINGS_TEST_RATE_LIMIT_PER_MINUTE": "2",
                "RATE_LIMIT_PER_MINUTE": "1",
                "MAX_CONCURRENT_REVIEWS": "1",
                "TRUST_PROXY_HOPS": "1",
                "GITHUB_TIMEOUT_SECONDS": "12",
            },
        )
        self.env_patch.start()
        get_settings.cache_clear()
        set_db_client_for_tests(mongomock.MongoClient(), "reviewbot_test")
        reset_rate_limits()

    def tearDown(self) -> None:
        self.env_patch.stop()
        get_settings.cache_clear()

    def test_rate_limits_indexes_include_unique_and_ttl(self) -> None:
        indexes = get_rate_limits_collection().index_information()
        self.assertTrue(indexes["uniq_rate_limits_bucket"]["unique"])
        self.assertEqual(indexes["ttl_rate_limits_expires_at"]["expireAfterSeconds"], 0)

    def test_real_client_ip_uses_trusted_rightmost_hop(self) -> None:
        fake_req = SimpleNamespace(
            client=SimpleNamespace(host="10.0.0.1"),
            headers={"x-forwarded-for": "1.1.1.1, 203.0.113.9"},
        )
        self.assertEqual(get_real_client_ip(fake_req), "203.0.113.9")

        with patch.dict(os.environ, {"TRUST_PROXY_HOPS": "2"}):
            get_settings.cache_clear()
            self.assertEqual(get_real_client_ip(fake_req), "1.1.1.1")
        get_settings.cache_clear()

    def test_register_and_settings_test_rate_limits_return_retry_after(self) -> None:
        c = TestClient(app)
        self.assertEqual(c.post("/auth/register", json={"user_id": "u_one", "password": "Password123!"}).status_code, 201)
        self.assertEqual(c.post("/auth/register", json={"user_id": "u_two", "password": "Password123!"}).status_code, 201)
        blocked_reg = c.post("/auth/register", json={"user_id": "u_three", "password": "Password123!"})
        self.assertEqual(blocked_reg.status_code, 429)
        self.assertIn("retry-after", {k.lower() for k in blocked_reg.headers.keys()})

        # Settings /test is rate-limited per user_id
        self.assertEqual(c.post("/settings/secrets/test", json={"key_name": "GROQ_API_KEY"}).status_code, 200)
        self.assertEqual(c.post("/settings/secrets/test", json={"key_name": "GROQ_API_KEY"}).status_code, 200)
        blocked_test = c.post("/settings/secrets/test", json={"key_name": "GROQ_API_KEY"})
        self.assertEqual(blocked_test.status_code, 429)
        self.assertIn("retry-after", {k.lower() for k in blocked_test.headers.keys()})

    def test_per_user_rate_limit_isolates_alice_and_bob(self) -> None:
        alice = TestClient(app)
        bob = TestClient(app)
        self.assertEqual(alice.post("/auth/register", json={"user_id": "alice_rl", "password": "Password123!"}).status_code, 201)
        self.assertEqual(bob.post("/auth/register", json={"user_id": "bob_rl", "password": "Password123!"}).status_code, 201)
        for uid in ("alice_rl", "bob_rl"):
            encrypt_secret(uid, "GROQ_API_KEY", "gsk_MockKey12345678")
            encrypt_secret(uid, "GITHUB_TOKEN", "ghp_MockToken12345678")

        with patch("app.main.execute_review", return_value={"id": "1", "decision": "COMMENT"}):
            self.assertEqual(alice.post("/review", json={"repo": "example/r", "pr_number": 1}).status_code, 200)
            # Alice is rate-limited on her 2nd request
            self.assertEqual(alice.post("/review", json={"repo": "example/r", "pr_number": 1}).status_code, 429)
            # Bob still has his own independent quota
            self.assertEqual(bob.post("/review", json={"repo": "example/r", "pr_number": 1}).status_code, 200)

    def test_concurrency_semaphore_returns_429_with_retry_after(self) -> None:
        c = TestClient(app)
        self.assertEqual(c.post("/auth/register", json={"user_id": "sem_user", "password": "Password123!"}).status_code, 201)
        encrypt_secret("sem_user", "GROQ_API_KEY", "gsk_MockKey12345678")
        encrypt_secret("sem_user", "GITHUB_TOKEN", "ghp_MockToken12345678")

        sem = _get_review_semaphore()
        self.assertTrue(sem.acquire(blocking=False))
        try:
            resp = c.post("/review", json={"repo": "example/r", "pr_number": 1})
            self.assertEqual(resp.status_code, 429)
            self.assertEqual(resp.headers.get("retry-after"), "15")
            self.assertEqual(resp.json()["error"]["stage"], "concurrency")
        finally:
            sem.release()

    def test_run_key_vault_sweeps_entries_older_than_15_minutes(self) -> None:
        _RUN_KEY_VAULT.clear()
        old_id = register_run_keys({"GROQ_API_KEY": "gsk_OldKey12345678"})
        fresh_id = register_run_keys({"GROQ_API_KEY": "gsk_FreshKey12345678"})
        # Backdate old_id past 15-minute TTL
        old_bucket, _ = _RUN_KEY_VAULT[old_id]
        _RUN_KEY_VAULT[old_id] = (old_bucket, time.monotonic() - 950.0)

        swept = sweep_expired_run_keys()
        self.assertEqual(swept, 1)
        self.assertNotIn(old_id, _RUN_KEY_VAULT)
        self.assertEqual(old_bucket, {})
        self.assertIn(fresh_id, _RUN_KEY_VAULT)
        _RUN_KEY_VAULT.pop(fresh_id, None)

    def test_pygithub_client_sets_timeout_and_retry(self) -> None:
        from app.github_client import _get_github_client

        with (
            use_user_keys({"GITHUB_TOKEN": "ghp_TestToken12345678"}),
            patch("app.github_client.Github") as mock_gh_cls,
        ):
            _get_github_client()
            kwargs = mock_gh_cls.call_args.kwargs
            self.assertEqual(kwargs["timeout"], 12)
            retry_cfg = kwargs["retry"]
            self.assertEqual(retry_cfg.total, 3)
            self.assertIn(429, retry_cfg.status_forcelist)


if __name__ == "__main__":
    unittest.main()
