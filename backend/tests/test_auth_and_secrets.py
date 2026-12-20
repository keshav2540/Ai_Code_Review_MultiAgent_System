"""Tests for auth, AES-256-GCM encryption, MongoDB persistence, isolation, rate limiting & per-request keys."""

import base64
import os
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
import mongomock
from pymongo.errors import DuplicateKeyError

from app.auth import reset_login_rate_limits
from app.config import get_settings, validate_startup_config
from app.crypto_service import decrypt_secret, encrypt_secret
from app.db import assert_plain_str, get_user_secrets_collection, set_db_client_for_tests
from app.log_filter import redact_secrets
from app.main import _RATE_BUCKETS, app
from app.request_keys import load_user_review_keys, use_user_keys

TEST_ENC_KEY = base64.b64encode(os.urandom(32)).decode("ascii")
TEST_JWT_SECRET = "test-jwt-secret-key-with-plenty-of-length-12345"


class TestAuthAndEncryptedSecrets(unittest.TestCase):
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
                "RATE_LIMIT_PER_MINUTE": "100",
                "GROQ_API_KEY": "",
                "GITHUB_TOKEN": "",
            },
        )
        self.env_patch.start()
        get_settings.cache_clear()
        self.mock_client = mongomock.MongoClient()
        set_db_client_for_tests(self.mock_client, "reviewbot_test")
        reset_login_rate_limits()
        _RATE_BUCKETS.clear()
        self.client = TestClient(app)

    def tearDown(self) -> None:
        self.env_patch.stop()
        get_settings.cache_clear()

    def _register(self, client: TestClient, user_id: str, password: str = "StrongPass123!") -> None:
        resp = client.post("/auth/register", json={"user_id": user_id, "password": password})
        self.assertEqual(resp.status_code, 201, resp.text)

    def test_startup_validation_fails_without_required_env(self) -> None:
        with patch.dict(os.environ, {"MONGODB_URI": ""}):
            get_settings.cache_clear()
            with self.assertRaises(RuntimeError) as ctx:
                validate_startup_config()
            self.assertIn("MONGODB_URI", str(ctx.exception))
        with patch.dict(os.environ, {"ENCRYPTION_KEY": "not-valid-base64"}):
            get_settings.cache_clear()
            with self.assertRaises(RuntimeError) as ctx:
                validate_startup_config()
            self.assertIn("ENCRYPTION_KEY", str(ctx.exception))
        get_settings.cache_clear()

    def test_encrypt_decrypt_roundtrip_and_unique_ciphertexts(self) -> None:
        secret = "gsk_1234567890abcdef"
        encrypt_secret("alice", "GROQ_API_KEY", secret)
        doc1 = dict(get_user_secrets_collection().find_one({"user_id": "alice", "key_name": "GROQ_API_KEY"}))
        self.assertEqual(decrypt_secret("alice", "GROQ_API_KEY"), secret)
        self.assertNotIn(secret, doc1["ciphertext"])

        # Encrypt same plaintext again -> fresh random nonce & different ciphertext
        encrypt_secret("alice", "GROQ_API_KEY", secret)
        doc2 = dict(get_user_secrets_collection().find_one({"user_id": "alice", "key_name": "GROQ_API_KEY"}))
        self.assertNotEqual(doc1["nonce"], doc2["nonce"])
        self.assertNotEqual(doc1["ciphertext"], doc2["ciphertext"])

    def test_tampered_ciphertext_and_cross_user_copy_fail_to_decrypt(self) -> None:
        secret = "ghp_abcdefgh12345678"
        encrypt_secret("alice", "GITHUB_TOKEN", secret)
        col = get_user_secrets_collection()
        orig = col.find_one({"user_id": "alice", "key_name": "GITHUB_TOKEN"})

        # Copy alice's ciphertext into bob's document -> AAD mismatch must fail
        col.insert_one(
            {
                "user_id": "bob",
                "key_name": "GITHUB_TOKEN",
                "ciphertext": orig["ciphertext"],
                "nonce": orig["nonce"],
                "key_version": orig["key_version"],
            }
        )
        with self.assertRaises(RuntimeError):
            decrypt_secret("bob", "GITHUB_TOKEN")

        # Tamper ciphertext byte -> InvalidTag must fail
        raw = bytearray(base64.b64decode(orig["ciphertext"]))
        raw[0] ^= 0xFF
        col.update_one(
            {"_id": orig["_id"]},
            {"$set": {"ciphertext": base64.b64encode(bytes(raw)).decode("ascii")}},
        )
        with self.assertRaises(RuntimeError):
            decrypt_secret("alice", "GITHUB_TOKEN")

    def test_nosql_injection_and_duplicate_compound_index(self) -> None:
        with self.assertRaises(ValueError):
            assert_plain_str({"$ne": ""}, "user_id")
        with self.assertRaises(ValueError):
            assert_plain_str("alice$gt", "user_id")

        col = get_user_secrets_collection()
        col.insert_one(
            {
                "user_id": "alice",
                "key_name": "GROQ_API_KEY",
                "ciphertext": "abc",
                "nonce": "def",
                "key_version": 1,
            }
        )
        with self.assertRaises(DuplicateKeyError):
            col.insert_one(
                {
                    "user_id": "alice",
                    "key_name": "GROQ_API_KEY",
                    "ciphertext": "xyz",
                    "nonce": "uvw",
                    "key_version": 1,
                }
            )

    def test_unauthenticated_access_returns_401(self) -> None:
        self.assertEqual(self.client.get("/auth/me").status_code, 401)
        self.assertEqual(self.client.get("/settings/secrets").status_code, 401)
        self.assertEqual(
            self.client.put("/settings/secrets", json={"key_name": "GROQ_API_KEY", "value": "gsk_12345678"}).status_code,
            401,
        )
        self.assertEqual(self.client.get("/reviews").status_code, 401)
        self.assertEqual(
            self.client.post("/review", json={"repo": "example/repo", "pr_number": 1}).status_code,
            401,
        )

    def test_settings_masked_preview_empty_rejected_and_persistence_across_restart(self) -> None:
        self._register(self.client, "alice")
        groq_val = "gsk_AlphaSecretKey9999"
        save = self.client.put(
            "/settings/secrets",
            json={"key_name": "GROQ_API_KEY", "value": groq_val},
        )
        self.assertEqual(save.status_code, 200)
        self.assertEqual(save.json()["masked_preview"], "gsk_****9999")
        self.assertNotIn(groq_val, save.text)

        # GET /settings/secrets never returns plaintext
        listed = self.client.get("/settings/secrets")
        self.assertEqual(listed.status_code, 200)
        self.assertNotIn(groq_val, listed.text)
        by_name = {s["key_name"]: s for s in listed.json()["secrets"]}
        self.assertTrue(by_name["GROQ_API_KEY"]["is_saved"])
        self.assertEqual(by_name["GROQ_API_KEY"]["masked_preview"], "gsk_****9999")
        self.assertFalse(by_name["GITHUB_TOKEN"]["is_saved"])

        # Saving empty/whitespace value is rejected (400) and old value remains intact
        empty_resp = self.client.put(
            "/settings/secrets",
            json={"key_name": "GROQ_API_KEY", "value": "   "},
        )
        self.assertEqual(empty_resp.status_code, 400)
        self.assertEqual(decrypt_secret("alice", "GROQ_API_KEY"), groq_val)

        # Invalid prefix format rejected
        bad_fmt = self.client.put(
            "/settings/secrets",
            json={"key_name": "GROQ_API_KEY", "value": "invalid_prefix_123456"},
        )
        self.assertEqual(bad_fmt.status_code, 400)

        # Logout, simulate server restart (re-inject same DB client), login again -> values persist
        self.assertEqual(self.client.post("/auth/logout").status_code, 200)
        self.assertEqual(self.client.get("/settings/secrets").status_code, 401)
        set_db_client_for_tests(self.mock_client, "reviewbot_test")
        relogin = self.client.post("/auth/login", json={"user_id": "alice", "password": "StrongPass123!"})
        self.assertEqual(relogin.status_code, 200)
        relisted = self.client.get("/settings/secrets")
        self.assertEqual(relisted.status_code, 200)
        re_by_name = {s["key_name"]: s for s in relisted.json()["secrets"]}
        self.assertTrue(re_by_name["GROQ_API_KEY"]["is_saved"])
        self.assertEqual(re_by_name["GROQ_API_KEY"]["masked_preview"], "gsk_****9999")

    def test_user_isolation_and_updated_key_used_in_review(self) -> None:
        client_a = TestClient(app)
        client_b = TestClient(app)
        self._register(client_a, "alice")
        self._register(client_b, "bob")

        client_a.put("/settings/secrets", json={"key_name": "GROQ_API_KEY", "value": "gsk_AliceKey11111111"})
        client_a.put("/settings/secrets", json={"key_name": "GITHUB_TOKEN", "value": "ghp_AliceToken111111"})
        client_b.put("/settings/secrets", json={"key_name": "GROQ_API_KEY", "value": "gsk_BobKey2222222222"})

        # Bob cannot see Alice's keys
        bob_secrets = {s["key_name"]: s for s in client_b.get("/settings/secrets").json()["secrets"]}
        self.assertEqual(bob_secrets["GROQ_API_KEY"]["masked_preview"], "gsk_****2222")
        self.assertFalse(bob_secrets["GITHUB_TOKEN"]["is_saved"])

        # Missing required key blocks review with exact Settings guidance
        missing_resp = client_b.post("/review", json={"repo": "example/repo", "pr_number": 1})
        self.assertEqual(missing_resp.status_code, 400)
        self.assertEqual(missing_resp.json()["error"]["code"], "MISSING_USER_SECRET")
        self.assertIn("Settings", missing_resp.json()["error"]["summary"])

        # Updating a key re-encrypts it and next review loads the new key
        client_a.put("/settings/secrets", json={"key_name": "GROQ_API_KEY", "value": "gsk_AliceNewKey99999"})
        loaded = load_user_review_keys("alice", require_groq=True, require_github=True)
        self.assertEqual(loaded["GROQ_API_KEY"], "gsk_AliceNewKey99999")
        with use_user_keys(loaded):
            from app.request_keys import get_request_key

            self.assertEqual(get_request_key("GROQ_API_KEY"), "gsk_AliceNewKey99999")

    def test_login_rate_limit_and_generic_error(self) -> None:
        self._register(self.client, "alice")
        self.client.post("/auth/logout")

        for _ in range(5):
            r = self.client.post("/auth/login", json={"user_id": "missing_user", "password": "wrong"})
            self.assertEqual(r.status_code, 401)
            self.assertEqual(r.json()["error"]["summary"], "Invalid credentials")

        blocked = self.client.post("/auth/login", json={"user_id": "alice", "password": "StrongPass123!"})
        self.assertEqual(blocked.status_code, 429)

    def test_parallel_langgraph_threads_receive_user_keys_and_vault_clears(self) -> None:
        from app.agents.base import _resolve_active_groq_key
        from app.graph import build_full_review_graph
        from app.main import _run_graph_sync
        from app.request_keys import _RUN_KEY_VAULT
        from app.state import IssueList

        self._register(self.client, "carol")
        self.client.put("/settings/secrets", json={"key_name": "GROQ_API_KEY", "value": "gsk_CarolThreadKey7777"})
        self.client.put("/settings/secrets", json={"key_name": "GITHUB_TOKEN", "value": "ghp_CarolToken7777777"})
        keys = load_user_review_keys("carol", require_groq=True, require_github=True)
        seen_keys: list[str] = []

        def fake_fetch(_state):
            return {
                "pr_title": "Thread test",
                "diff_files": [{"filename": "a.py", "status": "full", "patch": "@@ -0,0 +1,1 @@\n+x = 1", "valid_lines": [1]}],
                "token_estimate": 10,
                "token_budget": 1000,
                "batch_count": 1,
                "trimmed_files": [],
                "files_scanned": 1,
                "files_skipped": 0,
            }

        def fake_invoke(_sys, _usr):
            seen_keys.append(_resolve_active_groq_key())
            return IssueList(issues=[]), []

        with (
            patch("app.graph.fetch_repo_files", side_effect=fake_fetch),
            patch("app.agents.base._invoke_with_retry", side_effect=fake_invoke),
            patch("app.agents.quality._run_llm_issue_pass", return_value=([], [])),
        ):
            rec = _run_graph_sync(
                build_full_review_graph(),
                "full_code",
                {"mode": "full_code", "repo": "example/repo", "branch": "main", "target_path": "", "ignore_globs": [], "findings": [], "errors": [], "post_to_github": False},
                user_keys=keys,
                owner_user_id="carol",
            )

        self.assertEqual(len(seen_keys), 5)
        self.assertTrue(all(k == "gsk_CarolThreadKey7777" for k in seen_keys), seen_keys)
        self.assertEqual(len(_RUN_KEY_VAULT), 0)
        self.assertNotIn("_run_key_id", rec)
        self.assertNotIn("gsk_CarolThreadKey7777", str(rec))

    def test_fail_closed_never_falls_back_to_server_env(self) -> None:
        from app.agents.aggregator import summarize
        from app.agents.base import _resolve_active_groq_key
        from app.agents.quality import coverage_and_recheck_agent, fix_verifier_agent
        from app.config import USER_SECRET_DEFS
        from app.errors import MissingUserKeyError
        from app.github_client import _get_github_client

        # Confirm LANGCHAIN_API_KEY was removed completely from user secret definitions
        self.assertEqual([s.name for s in USER_SECRET_DEFS], ["GROQ_API_KEY", "GITHUB_TOKEN"])

        # Even if legacy server env vars are populated, every client helper MUST fail closed
        with patch.dict(
            os.environ,
            {"GROQ_API_KEY": "gsk_ServerOwnerSecret123", "GITHUB_TOKEN": "ghp_ServerOwnerToken123"},
        ):
            get_settings.cache_clear()
            with self.assertRaises(MissingUserKeyError):
                _get_github_client()
            with self.assertRaises(MissingUserKeyError):
                _resolve_active_groq_key()
            with self.assertRaises(MissingUserKeyError):
                summarize(
                    {
                        "final_findings": [
                            {
                                "agent": "security",
                                "file": "a.py",
                                "line": 1,
                                "severity": "high",
                                "message": "Issue",
                                "suggestion": "Fix",
                            }
                        ]
                    }
                )
            with self.assertRaises(MissingUserKeyError):
                coverage_and_recheck_agent({"diff_files": [{"filename": "a.py", "patch": "@@ -0,0 +1,1 @@\n+x = 1"}]})
            with self.assertRaises(MissingUserKeyError):
                fix_verifier_agent(
                    {
                        "diff_files": [{"filename": "a.py", "patch": "@@ -0,0 +1,1 @@\n+x = 1"}],
                        "final_findings": [{"agent": "bug_logic", "file": "a.py", "line": 1, "severity": "low", "message": "m", "suggestion": "s"}],
                    }
                )
        get_settings.cache_clear()

        # And a logged-in user without saved keys receives 400 MISSING_USER_SECRET even when server env has keys
        self._register(self.client, "nokey_user")
        with patch.dict(
            os.environ,
            {"GROQ_API_KEY": "gsk_ServerOwnerSecret123", "GITHUB_TOKEN": "ghp_ServerOwnerToken123"},
        ):
            get_settings.cache_clear()
            resp = self.client.post("/review", json={"repo": "example/repo", "pr_number": 1})
        get_settings.cache_clear()
        self.assertEqual(resp.status_code, 400)
        self.assertEqual(resp.json()["error"]["code"], "MISSING_USER_SECRET")
        listed = self.client.get("/settings/secrets").json()["secrets"]
        self.assertEqual([s["key_name"] for s in listed], ["GROQ_API_KEY", "GITHUB_TOKEN"])

    def test_log_redaction_filter(self) -> None:
        raw = "Calling Groq gsk_SecretAbc123 and GitHub ghp_TokenXyz987 and github_pat_11AAA999BBB"
        redacted = redact_secrets(raw)
        self.assertNotIn("SecretAbc123", redacted)
        self.assertNotIn("TokenXyz987", redacted)
        self.assertNotIn("11AAA999BBB", redacted)
        self.assertEqual(redacted.count("[REDACTED]"), 3)


if __name__ == "__main__":
    unittest.main()
