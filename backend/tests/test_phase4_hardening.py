"""Tests for Phase 4: cookie config, CSRF Origin/Referer defense, timing equalization, deleted user /auth/me, log redaction, and stored masked_preview."""

import base64
import logging
import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import mongomock

from app import auth as auth_module
from app import settings_routes
from app.config import Settings, get_settings, validate_startup_config
from app.crypto_service import encrypt_secret
from app.db import (
    get_user_secrets_collection,
    get_users_collection,
    set_db_client_for_tests,
)
from app.log_filter import RedactingFormatter, SecretRedactingFilter, redact_secrets
from app.main import _RATE_BUCKETS, app

TEST_ENC_KEY = base64.b64encode(os.urandom(32)).decode("ascii")
TEST_JWT_SECRET = "test-jwt-secret-phase4-hardening-987654321"
FAKE_GROQ_KEY = "gsk_" + "A" * 24
FAKE_GH_TOKEN = "ghp_" + "B" * 24
FAKE_GH_PAT = "github_pat_" + "C" * 24


class TestPhase4Hardening(unittest.TestCase):
    def setUp(self) -> None:
        self.env_patch = patch.dict(
            os.environ,
            {
                "MONGODB_URI": "mongodb://mock-local/test",
                "MONGODB_DB_NAME": "reviewbot_test_p4",
                "JWT_SECRET": TEST_JWT_SECRET,
                "ENCRYPTION_KEY": TEST_ENC_KEY,
                "ENCRYPTION_KEY_VERSION": "1",
                "APP_ENV": "development",
                "COOKIE_SECURE": "false",
                "COOKIE_SAMESITE": "lax",
                "CORS_ALLOWED_ORIGINS": "http://localhost:5173,http://127.0.0.1:5173",
                "LOGIN_RATE_LIMIT_PER_MINUTE": "50",
                "REGISTER_RATE_LIMIT_PER_MINUTE": "50",
                "SETTINGS_RATE_LIMIT_PER_MINUTE": "50",
            },
        )
        self.env_patch.start()
        get_settings.cache_clear()
        self.mock_client = mongomock.MongoClient()
        set_db_client_for_tests(self.mock_client, "reviewbot_test_p4")
        auth_module.reset_login_rate_limits()
        _RATE_BUCKETS.clear()

    def tearDown(self) -> None:
        self.env_patch.stop()
        get_settings.cache_clear()

    def _register(self, client: TestClient, user_id: str = "alice", password: str = "StrongPassword1!") -> None:
        r = client.post("/auth/register", json={"user_id": user_id, "password": password})
        self.assertEqual(r.status_code, 201, r.text)

    # --- Startup cookie validation ---

    def test_startup_rejects_insecure_cookie_in_production(self) -> None:
        cfg = Settings(
            mongodb_uri="mongodb+srv://u:p@cluster.example/db",
            mongodb_db_name="db",
            jwt_secret=TEST_JWT_SECRET,
            encryption_key=TEST_ENC_KEY,
            app_env="production",
            cookie_secure=False,
            cookie_samesite="lax",
        )
        with self.assertRaises(RuntimeError) as ctx:
            validate_startup_config(cfg)
        self.assertIn("COOKIE_SECURE", str(ctx.exception))

    def test_startup_rejects_samesite_none_without_secure(self) -> None:
        cfg = Settings(
            mongodb_uri="mongodb+srv://u:p@cluster.example/db",
            mongodb_db_name="db",
            jwt_secret=TEST_JWT_SECRET,
            encryption_key=TEST_ENC_KEY,
            app_env="development",
            cookie_secure=False,
            cookie_samesite="none",
        )
        with self.assertRaises(RuntimeError) as ctx:
            validate_startup_config(cfg)
        self.assertIn("COOKIE_SAMESITE=none", str(ctx.exception))

    def test_startup_rejects_invalid_samesite_value(self) -> None:
        cfg = Settings(
            mongodb_uri="mongodb+srv://u:p@cluster.example/db",
            mongodb_db_name="db",
            jwt_secret=TEST_JWT_SECRET,
            encryption_key=TEST_ENC_KEY,
            app_env="development",
            cookie_secure=False,
            cookie_samesite="invalid",
        )
        with self.assertRaises(RuntimeError) as ctx:
            validate_startup_config(cfg)
        self.assertIn("COOKIE_SAMESITE", str(ctx.exception))

    def test_startup_allows_dev_http_and_prod_samesite_none_secure(self) -> None:
        dev_cfg = Settings(
            mongodb_uri="mongodb+srv://u:p@cluster.example/db",
            mongodb_db_name="db",
            jwt_secret=TEST_JWT_SECRET,
            encryption_key=TEST_ENC_KEY,
            app_env="development",
            cookie_secure=False,
            cookie_samesite="lax",
        )
        validate_startup_config(dev_cfg)

        prod_cfg = Settings(
            mongodb_uri="mongodb+srv://u:p@cluster.example/db",
            mongodb_db_name="db",
            jwt_secret=TEST_JWT_SECRET,
            encryption_key=TEST_ENC_KEY,
            app_env="production",
            cookie_secure=True,
            cookie_samesite="none",
        )
        validate_startup_config(prod_cfg)

    def test_cookie_samesite_attribute_from_env(self) -> None:
        with patch.dict(os.environ, {"COOKIE_SECURE": "true", "COOKIE_SAMESITE": "none"}):
            get_settings.cache_clear()
            client = TestClient(app)
            r = client.post("/auth/register", json={"user_id": "carol", "password": "StrongPassword1!"})
            self.assertEqual(r.status_code, 201, r.text)
            set_cookie = r.headers.get("set-cookie", "").lower()
            self.assertIn("httponly", set_cookie)
            self.assertIn("secure", set_cookie)
            self.assertIn("samesite=none", set_cookie)

    # --- CSRF Origin/Referer middleware ---

    def test_csrf_blocks_evil_origin_null_origin_and_bad_referer(self) -> None:
        client = TestClient(app)
        self._register(client)

        # Evil Origin on PUT /settings/secrets
        r1 = client.put(
            "/settings/secrets",
            json={"key_name": "GROQ_API_KEY", "value": FAKE_GROQ_KEY},
            headers={"Origin": "https://evil.example"},
        )
        self.assertEqual(r1.status_code, 403, r1.text)
        self.assertEqual(r1.json()["error"]["code"], "CSRF_ORIGIN_REJECTED")

        # Origin: null on DELETE /reviews
        r2 = client.delete("/reviews", headers={"Origin": "null"})
        self.assertEqual(r2.status_code, 403, r2.text)
        self.assertEqual(r2.json()["error"]["code"], "CSRF_ORIGIN_REJECTED")

        # Bad Referer (no Origin) on POST /review
        r3 = client.post(
            "/review",
            json={"repo": "example/repo", "pr_number": 1},
            headers={"Referer": "https://evil.example/attack.html"},
        )
        self.assertEqual(r3.status_code, 403, r3.text)
        self.assertEqual(r3.json()["error"]["code"], "CSRF_ORIGIN_REJECTED")

    def test_csrf_allows_matching_origin_and_referer(self) -> None:
        client = TestClient(app)
        self._register(client)

        r1 = client.put(
            "/settings/secrets",
            json={"key_name": "GROQ_API_KEY", "value": FAKE_GROQ_KEY},
            headers={"Origin": "http://localhost:5173"},
        )
        self.assertEqual(r1.status_code, 200, r1.text)

        # Allowed Referer without Origin
        r2 = client.delete(
            "/reviews",
            headers={"Referer": "http://localhost:5173/dashboard"},
        )
        self.assertEqual(r2.status_code, 200, r2.text)

    # --- Login dummy Argon2 verify & deleted user /auth/me ---

    def test_login_runs_dummy_argon2_verify_for_missing_user(self) -> None:
        client = TestClient(app)
        calls: list[tuple[str, str]] = []
        real_hasher = auth_module._hasher

        class _SpyHasher:
            def verify(self, hashed: str, password: str) -> bool:
                calls.append((hashed, password))
                return real_hasher.verify(hashed, password)

            def __getattr__(self, name: str):
                return getattr(real_hasher, name)

        with patch.object(auth_module, "_hasher", _SpyHasher()):
            r = client.post("/auth/login", json={"user_id": "nonexistent", "password": "SomePassword1!"})
        self.assertEqual(r.status_code, 401)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], auth_module._DUMMY_PASSWORD_HASH)

    def test_auth_me_rejects_deleted_user(self) -> None:
        client = TestClient(app)
        self._register(client, user_id="tempuser")
        self.assertEqual(client.get("/auth/me").status_code, 200)

        get_users_collection().delete_one({"user_id": "tempuser"})
        r = client.get("/auth/me")
        self.assertEqual(r.status_code, 401, r.text)
        self.assertEqual(r.json()["error"]["code"], "API_UNAUTHORIZED")

    # --- Log redaction filter & formatter ---

    def test_redaction_scrubs_secrets_uris_headers_and_tracebacks(self) -> None:
        sample = (
            f"groq={FAKE_GROQ_KEY} gh={FAKE_GH_TOKEN} pat={FAKE_GH_PAT} "
            f"uri=mongodb+srv://admin:SuperSecretPass99@cluster0.mongodb.net/db "
            f"jwt={TEST_JWT_SECRET} enc={TEST_ENC_KEY}\n"
            "Authorization: Bearer topsecret.jwt.token\n"
            "Cookie: reviewbot_session=abc.def.ghi\n"
            "Set-Cookie: reviewbot_session=xyz; HttpOnly"
        )
        scrubbed = redact_secrets(sample)
        for leak in (
            FAKE_GROQ_KEY,
            FAKE_GH_TOKEN,
            FAKE_GH_PAT,
            "SuperSecretPass99",
            TEST_JWT_SECRET,
            TEST_ENC_KEY,
            "topsecret.jwt.token",
            "abc.def.ghi",
            "reviewbot_session=xyz",
        ):
            self.assertNotIn(leak, scrubbed)
        self.assertIn("mongodb+srv://admin:[REDACTED]@cluster0.mongodb.net/db", scrubbed)

        # Verify SecretRedactingFilter scrubs exc_text and RedactingFormatter scrubs exc_info
        flt = SecretRedactingFilter()
        fmt = RedactingFormatter(logging.Formatter("%(levelname)s %(message)s"))
        try:
            raise RuntimeError(f"boom with {FAKE_GROQ_KEY} and mongodb+srv://u:p@host/db")
        except RuntimeError:
            import sys

            rec = logging.LogRecord(
                name="test",
                level=logging.ERROR,
                pathname=__file__,
                lineno=1,
                msg="failed calling %s",
                args=(FAKE_GH_TOKEN,),
                exc_info=sys.exc_info(),
            )
            rec.exc_text = f"raw trace {TEST_JWT_SECRET}"
            self.assertTrue(flt.filter(rec))
            self.assertNotIn(TEST_JWT_SECRET, rec.exc_text)
            rendered = fmt.format(rec)
            self.assertNotIn(FAKE_GROQ_KEY, rendered)
            self.assertNotIn(FAKE_GH_TOKEN, rendered)
            self.assertNotIn(":p@host", rendered)

    # --- Stored masked_preview & lazy migration ---

    def test_get_secrets_uses_stored_mask_without_decrypt_and_migrates_legacy(self) -> None:
        client = TestClient(app)
        self._register(client, user_id="dave")

        # Save via PUT (stores masked_preview)
        put_resp = client.put(
            "/settings/secrets",
            json={"key_name": "GROQ_API_KEY", "value": FAKE_GROQ_KEY},
        )
        self.assertEqual(put_resp.status_code, 200, put_resp.text)

        doc = get_user_secrets_collection().find_one({"user_id": "dave", "key_name": "GROQ_API_KEY"})
        self.assertEqual(doc["masked_preview"], f"{FAKE_GROQ_KEY[:4]}****{FAKE_GROQ_KEY[-4:]}")

        # GET must NOT call decrypt_secret when masked_preview is present
        with patch.object(settings_routes, "decrypt_secret", wraps=settings_routes.decrypt_secret) as mock_dec:
            r = client.get("/settings/secrets")
        self.assertEqual(r.status_code, 200)
        mock_dec.assert_not_called()
        groq_item = next(i for i in r.json()["secrets"] if i["key_name"] == "GROQ_API_KEY")
        self.assertEqual(groq_item["masked_preview"], f"{FAKE_GROQ_KEY[:4]}****{FAKE_GROQ_KEY[-4:]}")

        # Simulate legacy record lacking masked_preview
        get_user_secrets_collection().update_one(
            {"user_id": "dave", "key_name": "GROQ_API_KEY"},
            {"$unset": {"masked_preview": ""}},
        )
        with patch.object(settings_routes, "decrypt_secret", wraps=settings_routes.decrypt_secret) as mock_dec:
            r_mig = client.get("/settings/secrets")
        self.assertEqual(r_mig.status_code, 200)
        mock_dec.assert_called_once_with("dave", "GROQ_API_KEY")
        groq_item2 = next(i for i in r_mig.json()["secrets"] if i["key_name"] == "GROQ_API_KEY")
        self.assertEqual(groq_item2["masked_preview"], f"{FAKE_GROQ_KEY[:4]}****{FAKE_GROQ_KEY[-4:]}")

        # Subsequent GET skips decrypt again (mask persisted)
        with patch.object(settings_routes, "decrypt_secret", wraps=settings_routes.decrypt_secret) as mock_dec:
            r_after = client.get("/settings/secrets")
        self.assertEqual(r_after.status_code, 200)
        mock_dec.assert_not_called()

        # Also ensure encrypt_secret directly writes masked_preview
        encrypt_secret("dave", "GITHUB_TOKEN", FAKE_GH_TOKEN)
        gh_doc = get_user_secrets_collection().find_one({"user_id": "dave", "key_name": "GITHUB_TOKEN"})
        self.assertEqual(gh_doc["masked_preview"], f"{FAKE_GH_TOKEN[:4]}****{FAKE_GH_TOKEN[-4:]}")


if __name__ == "__main__":
    unittest.main()
