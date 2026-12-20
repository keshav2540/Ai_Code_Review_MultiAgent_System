"""Tests for Phase 6: non-secret per-user GROQ_MODEL preference with hot-reload (no lru_cache)."""

import base64
import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import mongomock

from app import auth as auth_module
from app.agents import base as agents_base
from app.config import get_default_groq_model, get_settings
from app.db import set_db_client_for_tests
from app.main import _RATE_BUCKETS, app
from app.request_keys import (
    GROQ_MODEL_CTX_KEY,
    bind_run_keys,
    clear_run_keys,
    get_request_groq_model,
    load_user_review_keys,
    register_run_keys,
    use_user_keys,
)

TEST_ENC_KEY = base64.b64encode(os.urandom(32)).decode("ascii")
TEST_JWT_SECRET = "test-jwt-secret-phase6-model-1234567890"
FAKE_GROQ_KEY = "gsk_" + "M" * 24
FAKE_GH_TOKEN = "ghp_" + "N" * 24


class TestPhase6GroqModelHotReload(unittest.TestCase):
    def setUp(self) -> None:
        self.env_patch = patch.dict(
            os.environ,
            {
                "MONGODB_URI": "mongodb://mock-local/test",
                "MONGODB_DB_NAME": "reviewbot_test_p6",
                "JWT_SECRET": TEST_JWT_SECRET,
                "ENCRYPTION_KEY": TEST_ENC_KEY,
                "ENCRYPTION_KEY_VERSION": "1",
                "APP_ENV": "development",
                "COOKIE_SECURE": "false",
                "GROQ_MODEL": "server-default-model",
                "LOGIN_RATE_LIMIT_PER_MINUTE": "50",
                "REGISTER_RATE_LIMIT_PER_MINUTE": "50",
                "SETTINGS_RATE_LIMIT_PER_MINUTE": "50",
            },
        )
        self.env_patch.start()
        get_settings.cache_clear()
        self.mock_client = mongomock.MongoClient()
        set_db_client_for_tests(self.mock_client, "reviewbot_test_p6")
        auth_module.reset_login_rate_limits()
        _RATE_BUCKETS.clear()

    def tearDown(self) -> None:
        self.env_patch.stop()
        get_settings.cache_clear()

    def _register_and_seed_keys(self, user_id: str) -> TestClient:
        client = TestClient(app)
        r = client.post("/auth/register", json={"user_id": user_id, "password": "StrongPassword1!"})
        self.assertEqual(r.status_code, 201, r.text)
        self.assertEqual(
            client.put("/settings/secrets", json={"key_name": "GROQ_API_KEY", "value": FAKE_GROQ_KEY}).status_code,
            200,
        )
        self.assertEqual(
            client.put("/settings/secrets", json={"key_name": "GITHUB_TOKEN", "value": FAKE_GH_TOKEN}).status_code,
            200,
        )
        return client

    def test_unauthenticated_preferences_returns_401(self) -> None:
        client = TestClient(app)
        self.assertEqual(client.get("/settings/preferences").status_code, 401)
        self.assertEqual(client.put("/settings/preferences", json={"groq_model": "x-model"}).status_code, 401)

    def test_default_model_reads_env_fresh_without_lru_cache(self) -> None:
        # Warm settings cache once
        self.assertEqual(get_settings().groq_model, "server-default-model")
        self.assertEqual(get_default_groq_model(), "server-default-model")

        # Change env WITHOUT clearing get_settings cache
        with patch.dict(os.environ, {"GROQ_MODEL": "hot-env-model-v2"}):
            self.assertEqual(get_default_groq_model(), "hot-env-model-v2")
            self.assertEqual(get_request_groq_model(), "hot-env-model-v2")

    def test_per_user_model_hot_reload_isolation_and_reset(self) -> None:
        alice = self._register_and_seed_keys("alice")
        bob = self._register_and_seed_keys("bob")

        # Initially both see server default
        self.assertEqual(alice.get("/settings/preferences").json()["effective_groq_model"], "server-default-model")
        self.assertFalse(alice.get("/settings/preferences").json()["is_custom"])

        # Alice sets a custom model
        r_set = alice.put("/settings/preferences", json={"groq_model": "openai/gpt-oss-120b"})
        self.assertEqual(r_set.status_code, 200, r_set.text)
        self.assertEqual(r_set.json()["effective_groq_model"], "openai/gpt-oss-120b")
        self.assertTrue(r_set.json()["is_custom"])

        # Alice's next review loads her new model; Bob still gets server default
        alice_keys = load_user_review_keys("alice")
        bob_keys = load_user_review_keys("bob")
        self.assertEqual(alice_keys[GROQ_MODEL_CTX_KEY], "openai/gpt-oss-120b")
        self.assertEqual(bob_keys[GROQ_MODEL_CTX_KEY], "server-default-model")

        with use_user_keys(alice_keys):
            llm = agents_base._get_plain_llm()
            self.assertEqual(llm.model_name, "openai/gpt-oss-120b")

        # Parallel LangGraph vault propagation carries the exact model
        run_id = register_run_keys(alice_keys)
        try:
            with bind_run_keys({"_run_key_id": run_id}):
                self.assertEqual(get_request_groq_model(), "openai/gpt-oss-120b")
        finally:
            clear_run_keys(run_id)

        # Hot-update Alice's model again (no restart / no cache clear)
        alice.put("/settings/preferences", json={"groq_model": "llama-3.1-8b-instant"})
        alice_keys_2 = load_user_review_keys("alice")
        with use_user_keys(alice_keys_2):
            self.assertEqual(agents_base._get_plain_llm().model_name, "llama-3.1-8b-instant")

        # Reset back to server default via empty string
        r_reset = alice.put("/settings/preferences", json={"groq_model": ""})
        self.assertEqual(r_reset.status_code, 200)
        self.assertFalse(r_reset.json()["is_custom"])
        self.assertEqual(r_reset.json()["effective_groq_model"], "server-default-model")

    def test_invalid_model_name_rejected(self) -> None:
        alice = self._register_and_seed_keys("alice")
        for bad in ("bad model name", "$ne", "a", "model;rm"):
            r = alice.put("/settings/preferences", json={"groq_model": bad})
            self.assertEqual(r.status_code, 400, f"Expected 400 for {bad!r}, got {r.status_code}")


if __name__ == "__main__":
    unittest.main()
