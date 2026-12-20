"""End-to-end scenario tests for dry-run PR review, Full Code Review, fallbacks, and overflows."""

import os
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.agents import base as _agents_base  # noqa: F401
from app.config import get_settings
from app.graph import build_full_review_graph, build_review_graph
from app.main import _RATE_BUCKETS, app
from app.state import Issue, IssueList
from tests.test_helpers import setup_authenticated_client

TEST_REPO = "example/sample-repo"


class TestEndToEndScenarios(unittest.TestCase):
    def setUp(self) -> None:
        _RATE_BUCKETS.clear()
        self.client, self._env_patch = setup_authenticated_client(app)

    def tearDown(self) -> None:
        self._env_patch.stop()
        get_settings.cache_clear()

    def test_e2e_pr_review_dry_run_and_groq_timeout_fallback(self) -> None:
        mock_pr = MagicMock()
        mock_pr.title = "Add user query"
        mock_pr.body = "PR body"
        mock_pr.head.sha = "head123"
        mock_pr.get_files.return_value = [
            SimpleNamespace(
                filename="app/db.py",
                status="modified",
                patch="@@ -1,1 +1,2 @@\n+def get_user(uid):\n+    return f'SELECT * FROM users WHERE id={uid}'",
            )
        ]

        mock_repo = MagicMock()
        mock_repo.get_pull.return_value = mock_pr
        from github import GithubException

        mock_repo.get_contents.side_effect = GithubException(404, {"message": "Not Found"}, None)
        mock_gh = MagicMock()
        mock_gh.get_repo.return_value = mock_repo

        def fake_invoke(_sys_prompt: str, _user_prompt: str) -> IssueList:
            return IssueList(
                issues=[
                    Issue(
                        file="app/db.py",
                        line=2,
                        severity="critical",
                        message="SQL injection via string interpolation",
                        suggestion="Use parameterized query",
                    )
                ]
            )

        with (
            patch.dict(os.environ, {"GROQ_API_KEY": "gsk_test"}),
            patch("app.github_client._get_github_client", return_value=mock_gh),
            patch("app.agents.base._invoke_with_retry", side_effect=fake_invoke),
            patch("app.agents.quality._run_llm_issue_pass", return_value=([], [])),
            patch("app.agents.quality._get_structured_llm", side_effect=TimeoutError("skip")),
            patch("app.agents.quality._get_plain_llm", side_effect=TimeoutError("skip")),
            patch("app.agents.aggregator.ChatGroq", side_effect=TimeoutError("Groq request timed out")),
        ):
            get_settings.cache_clear()
            with patch("app.main.review_app", build_review_graph()):
                resp = self.client.post(
                    "/review",
                    json={"repo": TEST_REPO, "pr_number": 5, "dry_run": True},
                )
        get_settings.cache_clear()

        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["mode"], "pr_review")
        self.assertFalse(data["posted_to_github"])
        mock_pr.create_review.assert_not_called()
        self.assertEqual(data["decision"], "REQUEST_CHANGES")
        self.assertEqual(data["pipeline_steps"]["post_review"], "skipped")
        self.assertEqual(len(data["findings"]), 1)
        self.assertIn("SQL injection via string interpolation", data["summary"])
        error_codes = {e["code"] for e in data["errors"]}
        self.assertIn("GROQ_RATE_LIMIT_OR_TIMEOUT", error_codes)

    def test_e2e_token_budget_overflow_and_comment_cap_overflow(self) -> None:
        # 28 valid lines in file a.py + 2 large files that exceed token_budget
        big_patch = "@@ -1,1 +1,30 @@\n" + "\n".join(f"+val_{i} = {i}" for i in range(1, 31))
        mock_pr = MagicMock()
        mock_pr.title = "Large PR"
        mock_pr.body = ""
        mock_pr.head.sha = "head999"
        mock_pr.get_files.return_value = [
            SimpleNamespace(filename="app/a.py", status="modified", patch=big_patch),
            SimpleNamespace(
                filename="app/b.py",
                status="modified",
                patch="@@ -1,1 +1,40 @@\n" + "\n".join(f"+longer_variable_name_{i} = 'value_{i}'" for i in range(1, 41)),
            ),
            SimpleNamespace(
                filename="app/c.py",
                status="modified",
                patch="@@ -1,1 +1,40 @@\n" + "\n".join(f"+another_variable_name_{i} = 'value_{i}'" for i in range(1, 41)),
            ),
        ]

        mock_repo = MagicMock()
        mock_repo.get_pull.return_value = mock_pr
        from github import GithubException

        mock_repo.get_contents.side_effect = GithubException(404, {"message": "Not Found"}, None)
        mock_gh = MagicMock()
        mock_gh.get_repo.return_value = mock_repo

        many_issues = IssueList(
            issues=[
                Issue(
                    file="app/a.py",
                    line=i,
                    severity="low",
                    message=f"Rename val_{i} to descriptive_identifier_{i}",
                    suggestion=f"Use descriptive_identifier_{i} instead of val_{i}",
                )
                for i in range(1, 28)
            ]
        )

        with (
            patch("app.github_client._get_github_client", return_value=mock_gh),
            patch("app.agents.base._invoke_with_retry", return_value=many_issues),
        ):
            get_settings.cache_clear()
            with patch("app.main.review_app", build_review_graph()):
                resp = self.client.post(
                    "/review",
                    json={
                        "repo": TEST_REPO,
                        "pr_number": 9,
                        "dry_run": False,
                        "token_budget": 260,
                        "enabled_agents": ["style"],
                    },
                )
        get_settings.cache_clear()

        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertTrue(data["posted_to_github"])
        self.assertEqual(data["inline_comment_count"], 25)
        self.assertEqual(data["summary_only_count"], 2)
        self.assertEqual(data["trimmed_files"], [])
        self.assertEqual(data["files_scanned"], 3)
        self.assertGreater(data["batch_count"], 1)
        error_codes = {e["code"] for e in data["errors"]}
        self.assertIn("TOKEN_BUDGET_EXCEEDED", error_codes)
        self.assertIn("COMMENT_CAP_OVERFLOW", error_codes)
        mock_pr.create_review.assert_called_once()
        posted_kwargs = mock_pr.create_review.call_args.kwargs
        self.assertEqual(len(posted_kwargs["comments"]), 25)
        self.assertIn("### Additional Findings", posted_kwargs["body"])

    def test_e2e_full_code_review_with_stream(self) -> None:
        tree_items = [
            SimpleNamespace(type="blob", path="app/auth.py", size=120),
            SimpleNamespace(type="blob", path="app/node_modules/x.js", size=50),
        ]
        mock_repo = MagicMock()
        mock_repo.get_branch.return_value = SimpleNamespace(commit=SimpleNamespace(sha="sha_main"))
        mock_repo.get_git_tree.return_value = SimpleNamespace(tree=tree_items)

        def fake_contents(path: str, ref: str):
            if path in (".reviewbot.yml", "CONTRIBUTING.md"):
                from github import GithubException

                raise GithubException(404, {"message": "Not Found"}, None)
            return SimpleNamespace(decoded_content=b"TOKEN = 'hardcoded_secret_123'\n")

        mock_repo.get_contents.side_effect = fake_contents
        mock_gh = MagicMock()
        mock_gh.get_repo.return_value = mock_repo

        sec_issue = IssueList(
            issues=[
                Issue(
                    file="app/auth.py",
                    line=1,
                    severity="critical",
                    message="Hardcoded secret token",
                    suggestion="Load from environment variable",
                )
            ]
        )

        with (
            patch("app.github_client._get_github_client", return_value=mock_gh),
            patch("app.agents.base._invoke_with_retry", return_value=sec_issue),
        ):
            get_settings.cache_clear()
            with patch("app.main.full_review_app", build_full_review_graph()):
                resp = self.client.post(
                    "/full-review/stream",
                    json={
                        "repo": TEST_REPO,
                        "branch": "main",
                        "target_path": "app",
                        "enabled_agents": ["security"],
                    },
                )
        get_settings.cache_clear()

        self.assertEqual(resp.status_code, 200)
        self.assertIn("event: step", resp.text)
        self.assertIn("event: result", resp.text)
        self.assertIn("Hardcoded secret token", resp.text)
        mock_repo.get_pull.assert_not_called()


if __name__ == "__main__":
    unittest.main()
