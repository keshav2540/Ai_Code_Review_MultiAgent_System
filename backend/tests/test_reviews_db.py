"""Tests for Phase 2: MongoDB-backed review history, TTL index, limit cap, persistence & IDOR isolation."""

import base64
import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import mongomock

from app.auth import reset_login_rate_limits
from app.config import get_settings
from app.db import REVIEW_TTL_SECONDS, get_reviews_collection, set_db_client_for_tests
from app.main import _RATE_BUCKETS, _build_review_record, app

TEST_ENC_KEY = base64.b64encode(os.urandom(32)).decode("ascii")
TEST_JWT_SECRET = "test-jwt-secret-key-for-reviews-db-123456"


class TestReviewsPersistence(unittest.TestCase):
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
                "LOGIN_RATE_LIMIT_PER_MINUTE": "50",
            },
        )
        self.env_patch.start()
        get_settings.cache_clear()
        self.mock_client = mongomock.MongoClient()
        set_db_client_for_tests(self.mock_client, "reviewbot_test")
        reset_login_rate_limits()
        _RATE_BUCKETS.clear()

    def tearDown(self) -> None:
        self.env_patch.stop()
        get_settings.cache_clear()

    def _register(self, client: TestClient, user_id: str) -> None:
        r = client.post("/auth/register", json={"user_id": user_id, "password": "StrongPassword1!"})
        self.assertEqual(r.status_code, 201, r.text)

    def _insert_review(self, owner: str, repo: str = "example/repo", pr: int = 1) -> dict:
        return _build_review_record(
            mode="pr_review",
            initial_state={"repo": repo, "pr_number": pr},
            final_state={"pr_title": f"PR {pr}", "decision": "COMMENT", "summary": "ok", "final_findings": []},
            pipeline_steps={"fastapi": "completed"},
            agent_statuses={"security": "completed"},
            post_to_github=False,
            owner_user_id=owner,
        )

    def test_reviews_indexes_include_unique_id_owner_and_30d_ttl(self) -> None:
        indexes = get_reviews_collection().index_information()
        self.assertTrue(indexes["uniq_reviews_review_id"]["unique"])
        self.assertIn("idx_reviews_owner_created", indexes)
        self.assertEqual(indexes["ttl_reviews_created_at"]["expireAfterSeconds"], REVIEW_TTL_SECONDS)
        self.assertEqual(REVIEW_TTL_SECONDS, 2592000)

    def test_review_persists_across_restart_and_isolated_per_user(self) -> None:
        alice = TestClient(app)
        bob = TestClient(app)
        self._register(alice, "alice")
        self._register(bob, "bob")

        rec_a = self._insert_review("alice", repo="alice/app", pr=10)

        # Simulate server restart by re-binding the same DB client
        set_db_client_for_tests(self.mock_client, "reviewbot_test")

        # Alice still sees her review
        alice_list = alice.get("/reviews")
        self.assertEqual(alice_list.status_code, 200)
        self.assertEqual([r["id"] for r in alice_list.json()], [rec_a["id"]])
        self.assertEqual(alice.get(f"/reviews/{rec_a['id']}").status_code, 200)

        # Bob cannot see or delete Alice's review
        bob_list = bob.get("/reviews")
        self.assertEqual(bob_list.status_code, 200)
        self.assertEqual(bob_list.json(), [])
        self.assertEqual(bob.get(f"/reviews/{rec_a['id']}").status_code, 404)
        self.assertEqual(bob.delete("/reviews").json()["cleared"], 0)
        self.assertEqual(len(alice.get("/reviews").json()), 1)

        # Alice clearing deletes only her own reviews
        self.assertEqual(alice.delete("/reviews").json()["cleared"], 1)
        self.assertEqual(alice.get("/reviews").json(), [])

    def test_list_reviews_respects_limit_and_newest_first(self) -> None:
        from datetime import datetime, timedelta, timezone

        alice = TestClient(app)
        self._register(alice, "alice")
        ids = []
        base = datetime.now(timezone.utc) - timedelta(seconds=10)
        for i in range(1, 6):
            rec = self._insert_review("alice", pr=i)
            get_reviews_collection().update_one(
                {"review_id": rec["id"]},
                {"$set": {"created_at": base + timedelta(seconds=i)}},
            )
            ids.append(rec["id"])

        resp = alice.get("/reviews?limit=3")
        self.assertEqual(resp.status_code, 200)
        got = [r["id"] for r in resp.json()]
        self.assertEqual(len(got), 3)
        self.assertEqual(got, list(reversed(ids[-3:])))

        # Out-of-bounds limit rejected
        self.assertEqual(alice.get("/reviews?limit=0").status_code, 422)
        self.assertEqual(alice.get("/reviews?limit=201").status_code, 422)

    def test_list_reviews_rejects_operator_injection_in_repo_filter(self) -> None:
        alice = TestClient(app)
        self._register(alice, "alice")
        resp = alice.get("/reviews?repo=$ne")
        self.assertEqual(resp.status_code, 400)


if __name__ == "__main__":
    unittest.main()
