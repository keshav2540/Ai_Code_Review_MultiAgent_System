"""Unit tests for Full Code Review scoping, oversized guards, and safe SSE streaming."""

import base64
import json
import os
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.agents import base as _agents_base  # noqa: F401
from app.config import get_settings
from app.errors import ReviewPipelineException, make_error
from app.github_client import fetch_repo_files
from app.graph import full_review_app
from app.main import FullReviewRequest, _RATE_BUCKETS, app
from app.state import Issue, IssueList

TEST_REPO = "example/sample-repo"


class TestFullCodeReview(unittest.TestCase):
    def setUp(self) -> None:
        _RATE_BUCKETS.clear()
        self.client = TestClient(app)

    def test_full_review_graph_has_no_post_review_node(self) -> None:
        node_names = set(full_review_app.get_graph().nodes.keys())
        self.assertIn("fetch_repo_files", node_names)
        self.assertNotIn("post_review", node_names)

    def test_full_review_request_rejects_path_traversal_and_oversized_limits(self) -> None:
        with self.assertRaises(ValueError):
            FullReviewRequest(repo=TEST_REPO, target_path="../etc")
        with self.assertRaises(ValueError):
            FullReviewRequest(repo=TEST_REPO, branch="main..dev")
        with self.assertRaises(ValueError):
            FullReviewRequest(repo=TEST_REPO, token_budget=999999)
        req = FullReviewRequest(repo=TEST_REPO, max_files=500)
        self.assertEqual(req.max_files, 500)

    def test_fetch_repo_files_scopes_ignores_and_batches_large_files_without_skipping(self) -> None:
        large_content = "\n".join(f"value_{i} = 'payload_{i}'" for i in range(1, 220)) + "\n"
        tree_items = [
            SimpleNamespace(type="blob", path="app/main.py", size=120),
            SimpleNamespace(type="blob", path="app/node_modules/pkg/index.js", size=100),
            SimpleNamespace(type="blob", path="app/huge.py", size=len(large_content)),
            SimpleNamespace(type="blob", path="docs/readme.md", size=100),
        ]
        mock_tree = SimpleNamespace(tree=tree_items)
        mock_branch = SimpleNamespace(commit=SimpleNamespace(sha="sha_branch_1"))

        def fake_get_contents(path: str, ref: str):
            if path in (".reviewbot.yml", "CONTRIBUTING.md"):
                from github import GithubException

                raise GithubException(404, {"message": "Not Found"}, None)
            content = large_content if path == "app/huge.py" else "def ok():\n    return 1\n"
            return SimpleNamespace(decoded_content=content.encode("utf-8"))

        mock_repo = MagicMock()
        mock_repo.get_branch.return_value = mock_branch
        mock_repo.get_git_tree.return_value = mock_tree
        mock_repo.get_contents.side_effect = fake_get_contents

        mock_gh = MagicMock()
        mock_gh.get_repo.return_value = mock_repo

        with patch("app.github_client._get_github_client", return_value=mock_gh):
            result = fetch_repo_files(
                {
                    "repo": TEST_REPO,
                    "branch": "main",
                    "target_path": "app",
                    "ignore_globs": ["**/node_modules/**"],
                    "token_budget": 500,
                    "include_reviewbot_yml": True,
                    "include_contributing_md": True,
                }
            )

        self.assertEqual([f["filename"] for f in result["diff_files"]], ["app/main.py", "app/huge.py"])
        self.assertEqual(result["trimmed_files"], [])
        self.assertEqual(result["files_scanned"], 2)
        self.assertGreater(result["batch_count"], 1)
        codes = [e["code"] for e in result.get("errors", [])]
        self.assertIn("TOKEN_BUDGET_EXCEEDED", codes)

        with patch("app.github_client._get_github_client", return_value=mock_gh):
            selected_large = fetch_repo_files(
                {
                    "repo": TEST_REPO,
                    "branch": "main",
                    "selected_files": ["app/huge.py"],
                    "token_budget": 500,
                }
            )
        self.assertEqual([f["filename"] for f in selected_large["diff_files"]], ["app/huge.py"])
        self.assertEqual(selected_large["trimmed_files"], [])
        self.assertGreater(selected_large["batch_count"], 1)

    def test_fetch_repo_files_auto_detects_default_branch_and_hints_on_404(self) -> None:
        from github import GithubException

        mock_repo = MagicMock()
        mock_repo.default_branch = "master"
        mock_repo.get_branch.side_effect = GithubException(404, {"message": "Branch not found"}, None)
        mock_gh = MagicMock()
        mock_gh.get_repo.return_value = mock_repo

        with patch("app.github_client._get_github_client", return_value=mock_gh):
            with self.assertRaises(ReviewPipelineException) as ctx:
                fetch_repo_files({"repo": TEST_REPO, "branch": "main"})
        self.assertIn("master", ctx.exception.error.suggested_fix)

        mock_repo.get_branch.side_effect = None
        mock_repo.get_branch.return_value = SimpleNamespace(commit=SimpleNamespace(sha="sha_master"))
        mock_repo.get_git_tree.return_value = SimpleNamespace(tree=[])
        mock_repo.get_contents.side_effect = GithubException(404, {"message": "Not Found"}, None)

        with patch("app.github_client._get_github_client", return_value=mock_gh):
            res = fetch_repo_files({"repo": TEST_REPO, "branch": ""})
        mock_repo.get_branch.assert_called_with("master")
        self.assertIn("master", res["pr_title"])

    def test_fetch_repo_files_allows_more_than_25_small_files_within_token_budget(self) -> None:
        from github import GithubException

        tree_items = [
            SimpleNamespace(type="blob", path=f"src/f{i}.py", size=20)
            for i in range(30)
        ]
        mock_repo = MagicMock()
        mock_repo.default_branch = "main"
        mock_repo.get_branch.return_value = SimpleNamespace(commit=SimpleNamespace(sha="sha_1"))
        mock_repo.get_git_tree.return_value = SimpleNamespace(tree=tree_items)

        def fake_contents(path: str, ref: str):
            if path in (".reviewbot.yml", "CONTRIBUTING.md"):
                raise GithubException(404, {"message": "Not Found"}, None)
            return SimpleNamespace(decoded_content=b"x = 1\n")

        mock_repo.get_contents.side_effect = fake_contents
        mock_gh = MagicMock()
        mock_gh.get_repo.return_value = mock_repo

        with patch("app.github_client._get_github_client", return_value=mock_gh):
            res = fetch_repo_files({"repo": TEST_REPO, "token_budget": 6000})

        self.assertEqual(len(res["diff_files"]), 30)
        self.assertEqual(res["trimmed_files"], [])

        with patch("app.github_client._get_github_client", return_value=mock_gh):
            selected_res = fetch_repo_files(
                {"repo": TEST_REPO, "selected_files": ["src/f1.py", "src/f2.py"], "token_budget": 6000}
            )
        self.assertEqual([f["filename"] for f in selected_res["diff_files"]], ["src/f1.py", "src/f2.py"])

    def test_paths_suggest_endpoint_filters_noise_dirs_and_lists_branches(self) -> None:
        from github import GithubException

        mock_repo = MagicMock()
        mock_repo.default_branch = "main"
        mock_repo.get_branches.return_value = [
            SimpleNamespace(name="dev"),
            SimpleNamespace(name="main"),
        ]

        def fake_get_branch(name: str):
            if name == "missing-branch":
                raise GithubException(404, {"message": "Branch not found"}, None)
            return SimpleNamespace(commit=SimpleNamespace(sha="sha_p"))

        mock_repo.get_branch.side_effect = fake_get_branch
        mock_repo.get_git_tree.return_value = SimpleNamespace(
            tree=[
                SimpleNamespace(type="tree", path="src"),
                SimpleNamespace(type="tree", path="src/api"),
                SimpleNamespace(type="tree", path="node_modules"),
                SimpleNamespace(type="tree", path="node_modules/pkg"),
                SimpleNamespace(type="blob", path="src/main.py"),
            ]
        )
        mock_gh = MagicMock()
        mock_gh.get_repo.return_value = mock_repo

        with (
            patch.dict(os.environ, {"REVIEW_API_KEY": ""}),
            patch("app.github_client._get_github_client", return_value=mock_gh),
        ):
            get_settings.cache_clear()
            resp = self.client.post(
                "/paths/suggest", json={"repo": TEST_REPO, "branch": "missing-branch"}
            )
        get_settings.cache_clear()

        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["paths"], ["src", "src/api"])
        self.assertEqual(data["branches"], ["main", "dev"])
        self.assertEqual(data["default_branch"], "main")
        self.assertEqual(data["requested_branch_not_found"], "missing-branch")

    def test_prs_suggest_endpoint_lists_open_prs_first(self) -> None:
        mock_repo = MagicMock()
        mock_repo.get_pulls.return_value = [
            SimpleNamespace(number=2, title="Closed fix", state="closed", head=SimpleNamespace(ref="fix")),
            SimpleNamespace(number=5, title="Open feat", state="open", head=SimpleNamespace(ref="feat")),
            SimpleNamespace(number=9, title="Newer open PR", state="open", head=SimpleNamespace(ref="new")),
        ]
        mock_gh = MagicMock()
        mock_gh.get_repo.return_value = mock_repo

        with (
            patch.dict(os.environ, {"REVIEW_API_KEY": ""}),
            patch("app.github_client._get_github_client", return_value=mock_gh),
        ):
            get_settings.cache_clear()
            resp = self.client.post("/prs/suggest", json={"repo": TEST_REPO})
        get_settings.cache_clear()

        self.assertEqual(resp.status_code, 200)
        pulls = resp.json()["pulls"]
        self.assertEqual([p["number"] for p in pulls], [9, 5, 2])
        self.assertEqual(pulls[0]["title"], "Newer open PR")
        self.assertEqual(pulls[0]["head_ref"], "new")

    def test_files_preview_pr_404_hints_available_pr_numbers(self) -> None:
        from github import GithubException

        mock_repo = MagicMock()
        mock_repo.get_pull.side_effect = GithubException(404, {"message": "Not Found"}, None)
        mock_repo.get_pulls.return_value = [
            SimpleNamespace(number=7, title="Add login", state="open", head=SimpleNamespace(ref="auth")),
        ]
        mock_gh = MagicMock()
        mock_gh.get_repo.return_value = mock_repo

        with (
            patch.dict(os.environ, {"REVIEW_API_KEY": ""}),
            patch("app.github_client._get_github_client", return_value=mock_gh),
        ):
            get_settings.cache_clear()
            resp = self.client.post(
                "/files/preview",
                json={"repo": TEST_REPO, "mode": "pr_review", "pr_number": 99},
            )
        get_settings.cache_clear()

        self.assertEqual(resp.status_code, 404)
        err = resp.json()["error"]
        self.assertIn("#99", err["summary"])
        self.assertIn("#7 (Add login)", err["suggested_fix"])

    def test_full_review_endpoint_reuses_agents_without_posting(self) -> None:
        mock_fetch_result = {
            "pr_title": "Full Code Review — main (app)",
            "pr_body": "",
            "repo_context": "",
            "diff_files": [
                {
                    "filename": "app/db.py",
                    "status": "full",
                    "patch": "@@ -0,0 +1,2 @@\n+def q(uid):\n+    return f'SELECT * FROM u WHERE id={uid}'",
                    "valid_lines": [1, 2],
                }
            ],
            "token_estimate": 30,
            "token_budget": 6000,
            "trimmed_files": [],
            "files_scanned": 1,
            "files_skipped": 0,
        }

        fake_issue = IssueList(
            issues=[
                Issue(
                    file="app/db.py",
                    line=2,
                    severity="critical",
                    message="SQL injection",
                    suggestion="Use parameterized query",
                )
            ]
        )

        with (
            patch.dict(os.environ, {"GROQ_API_KEY": "", "REVIEW_API_KEY": ""}),
            patch("app.graph.fetch_repo_files", return_value=mock_fetch_result),
            patch("app.agents.base._invoke_with_retry", return_value=fake_issue),
            patch("app.github_client.post_review") as mock_post,
        ):
            get_settings.cache_clear()
            # Rebuild full_review_app with patched fetch_repo_files
            from app.graph import build_full_review_graph

            with patch("app.main.full_review_app", build_full_review_graph()):
                resp = self.client.post(
                    "/full-review",
                    json={
                        "repo": TEST_REPO,
                        "branch": "main",
                        "target_path": "app",
                        "enabled_agents": ["security"],
                    },
                )
        get_settings.cache_clear()

        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["mode"], "full_code")
        self.assertFalse(data["posted_to_github"])
        self.assertEqual(data["decision"], "REQUEST_CHANGES")
        self.assertEqual(data["pipeline_steps"]["post_review"], "skipped")
        self.assertEqual(data["agent_statuses"]["security"], "completed")
        self.assertEqual(data["agent_statuses"]["style"], "skipped")
        self.assertEqual(len(data["findings"]), 1)
        mock_post.assert_not_called()

    def test_stream_full_review_emits_steps_and_sanitized_errors(self) -> None:
        mock_fetch_result = {
            "pr_title": "Full Code Review — main",
            "pr_body": "",
            "repo_context": "",
            "diff_files": [],
            "token_estimate": 0,
            "token_budget": 6000,
            "trimmed_files": [],
            "files_scanned": 0,
            "files_skipped": 0,
        }

        with (
            patch.dict(os.environ, {"REVIEW_API_KEY": ""}),
            patch("app.graph.fetch_repo_files", return_value=mock_fetch_result),
        ):
            get_settings.cache_clear()
            from app.graph import build_full_review_graph

            with patch("app.main.full_review_app", build_full_review_graph()):
                resp = self.client.post(
                    "/full-review/stream",
                    json={"repo": TEST_REPO, "branch": "main"},
                )
        get_settings.cache_clear()

        self.assertEqual(resp.status_code, 200)
        body = resp.text
        self.assertIn("event: step", body)
        self.assertIn("event: result", body)

    def test_stream_pr_review_emits_structured_error_event_on_pipeline_failure(self) -> None:
        def failing_fetch(_state):
            raise ReviewPipelineException(
                make_error("GITHUB_AUTH_OR_SCOPE_ERROR", "fetch_diff"),
                status_code=401,
            )

        with (
            patch.dict(os.environ, {"REVIEW_API_KEY": ""}),
            patch("app.graph.fetch_diff", side_effect=failing_fetch),
        ):
            get_settings.cache_clear()
            from app.graph import build_review_graph

            with patch("app.main.review_app", build_review_graph()):
                resp = self.client.post(
                    "/review/stream",
                    json={"repo": TEST_REPO, "pr_number": 1, "dry_run": True},
                )
        get_settings.cache_clear()

        self.assertEqual(resp.status_code, 200)
        self.assertIn("event: error", body := resp.text)
        self.assertIn("GITHUB_AUTH_OR_SCOPE_ERROR", body)
        self.assertNotIn("Traceback", body)


if __name__ == "__main__":
    unittest.main()
