"""Core unit tests for diff parsing, chunking, token budgets, schema validation, errors, and FastAPI."""

import os
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

TEST_REPO = "example/sample-repo"

from fastapi.testclient import TestClient
from github import GithubException
from langchain_core.exceptions import OutputParserException

from app.agents.aggregator import aggregate, summarize
from app.agents.base import (
    _split_large_patch,
    apply_token_budget,
    build_token_batches,
    chunk_diff_files,
    parse_issue_list_json,
    run_specialist_agent,
)
from app.config import get_settings
from app.github_client import extract_valid_right_lines, fetch_diff, post_review, should_skip_file
from app.graph import review_app
from app.main import ManualReviewRequest, _RATE_BUCKETS, app
from tests.test_helpers import setup_authenticated_client


class TestGitHubDiffUtils(unittest.TestCase):
    def test_extract_valid_right_lines(self) -> None:
        patch_text = (
            "@@ -10,4 +10,5 @@ def foo():\n"
            " line_10\n"
            "-old_11\n"
            "+new_11\n"
            "+new_12\n"
            " line_13\n"
            "\\ No newline at end of file\n"
        )
        self.assertEqual(extract_valid_right_lines(patch_text), {10, 11, 12, 13})

    def test_should_skip_file(self) -> None:
        self.assertTrue(should_skip_file("package-lock.json", "modified", "@@ -1 +1 @@\n+a"))
        self.assertTrue(should_skip_file("static/app.min.js", "modified", "@@ -1 +1 @@\n+a"))
        self.assertTrue(should_skip_file("logo.png", "added", None))
        self.assertTrue(should_skip_file("old.py", "removed", "@@ -1 +0,0 @@\n-a"))
        self.assertFalse(should_skip_file("app/db.py", "modified", "@@ -1 +1 @@\n+a"))

    def test_fetch_diff_skips_none_patch_with_warning_and_caps_context(self) -> None:
        mock_files = [
            SimpleNamespace(filename="moved.py", status="renamed", patch=None),
            SimpleNamespace(filename="app/a.py", status="modified", patch="@@ -1,1 +1,1 @@\n+x = 1"),
        ]
        mock_pr = MagicMock()
        mock_pr.title = "Test PR"
        mock_pr.body = "Desc"
        mock_pr.head.sha = "abc123"
        mock_pr.get_files.return_value = mock_files

        mock_repo = MagicMock()
        mock_repo.get_pull.return_value = mock_pr
        mock_repo.get_contents.side_effect = [
            SimpleNamespace(decoded_content=b"rules: " + b"a" * 3000),
            SimpleNamespace(decoded_content=b"contrib: " + b"b" * 3000),
        ]
        mock_gh = MagicMock()
        mock_gh.get_repo.return_value = mock_repo

        with patch("app.github_client._get_github_client", return_value=mock_gh):
            result = fetch_diff(
                {
                    "repo": TEST_REPO,
                    "pr_number": 1,
                    "include_reviewbot_yml": True,
                    "include_contributing_md": True,
                    "token_budget": 6000,
                }
            )

        self.assertEqual(len(result["diff_files"]), 1)
        self.assertEqual(result["diff_files"][0]["filename"], "app/a.py")
        self.assertLessEqual(len(result["repo_context"]), 2000)
        codes = [e["code"] for e in result.get("errors", [])]
        self.assertIn("MISSING_PATCH_OR_RENAMED_FILE", codes)

    def test_fetch_diff_maps_github_rate_limit_error(self) -> None:
        mock_gh = MagicMock()
        mock_gh.get_repo.side_effect = GithubException(
            403, {"message": "API rate limit exceeded"}, None
        )
        with patch("app.github_client._get_github_client", return_value=mock_gh):
            with self.assertRaises(Exception) as ctx:
                fetch_diff({"repo": TEST_REPO, "pr_number": 1})
        self.assertEqual(ctx.exception.error.code, "GITHUB_RATE_LIMIT")
        self.assertEqual(ctx.exception.status_code, 429)


class TestChunkingBudgetAndAggregation(unittest.TestCase):
    def test_chunk_diff_files_splits_respecting_limit(self) -> None:
        files = [
            {"filename": "a.py", "patch": "x" * 40},
            {"filename": "b.py", "patch": "y" * 40},
        ]
        chunks = chunk_diff_files(files, max_chars=70)
        self.assertEqual(len(chunks), 2)
        self.assertIn("FILE: a.py", chunks[0])
        self.assertIn("FILE: b.py", chunks[1])

    def test_apply_token_budget_trims_and_warns(self) -> None:
        files = [
            {"filename": "a.py", "patch": "x" * 800},
            {"filename": "b.py", "patch": "y" * 800},
            {"filename": "c.py", "patch": "z" * 800},
        ]
        kept, _ctx, est, trimmed, warnings = apply_token_budget(files, "", token_budget=300)
        self.assertLessEqual(est, 320)
        self.assertLess(len(kept), 3)
        self.assertTrue(trimmed)
        self.assertEqual(warnings[0]["code"], "TOKEN_BUDGET_EXCEEDED")

    def test_build_token_batches_splits_without_dropping_any_file(self) -> None:
        files = [
            {
                "filename": "a.py",
                "patch": "@@ -0,0 +1,30 @@\n" + "\n".join(f"+alpha_variable_{i} = 'payload_{i}'" for i in range(1, 31)),
            },
            {
                "filename": "b.py",
                "patch": "@@ -0,0 +1,30 @@\n" + "\n".join(f"+beta_variable_{i} = 'payload_{i}'" for i in range(1, 31)),
            },
            {
                "filename": "c.py",
                "patch": "@@ -0,0 +1,30 @@\n" + "\n".join(f"+gamma_variable_{i} = 'payload_{i}'" for i in range(1, 31)),
            },
        ]
        batches, _ctx, total_est, warnings = build_token_batches(files, token_budget=250)
        self.assertGreater(len(batches), 1)
        self.assertGreater(total_est, 250)
        seen_files = {item["filename"] for batch in batches for item in batch}
        self.assertEqual(seen_files, {"a.py", "b.py", "c.py"})
        self.assertEqual(warnings[0]["code"], "TOKEN_BUDGET_EXCEEDED")

    def test_split_large_patch_preserves_right_side_line_numbers(self) -> None:
        patch_text = "@@ -0,0 +10,30 @@\n" + "\n".join(f"+line_{i} = 'value_{i}'" for i in range(10, 40))
        parts = _split_large_patch("app/big.py", patch_text, max_chars=220)
        self.assertGreater(len(parts), 1)
        all_lines = set()
        for part in parts:
            self.assertTrue(part["patch"].startswith("@@"))
            all_lines.update(extract_valid_right_lines(part["patch"]))
        self.assertEqual(all_lines, set(range(10, 40)))

    def test_run_specialist_agent_reviews_every_batch_and_merges_findings(self) -> None:
        from app.state import Issue, IssueList

        state = {
            "diff_files": [
                {"filename": f"app/f{i}.py", "patch": "@@ -0,0 +1,30 @@\n" + "\n".join(f"+val_{j} = 'payload_{j}'" for j in range(1, 31))}
                for i in range(3)
            ],
            "token_budget": 250,
        }
        calls: list[str] = []

        def fake_invoke(_sys_prompt: str, user_prompt: str):
            calls.append(user_prompt)
            idx = len(calls)
            return (
                IssueList(
                    issues=[
                        Issue(
                            file=f"app/f{min(idx - 1, 2)}.py",
                            line=idx,
                            severity="medium",
                            message=f"Batch {idx} finding",
                            suggestion="Fix it",
                        )
                    ]
                ),
                [],
            )

        with patch("app.agents.base._invoke_with_retry", side_effect=fake_invoke):
            result = run_specialist_agent("bug_logic", "prompt", state)

        self.assertGreater(len(calls), 1)
        self.assertEqual(len(result["findings"]), len(calls))
        for filename in ("app/f0.py", "app/f1.py", "app/f2.py"):
            self.assertTrue(any(filename in call for call in calls), f"{filename} was not sent to any batch")

    def test_aggregate_drops_invalid_schema_and_dedupes(self) -> None:
        state = {
            "findings": [
                {
                    "agent": "security",
                    "file": "app/db.py",
                    "line": -5,
                    "severity": "critical",
                    "message": "Bad line",
                    "suggestion": "Fix",
                },
                {
                    "agent": "bug_logic",
                    "file": "app/db.py",
                    "line": 10,
                    "severity": "extreme",
                    "message": "Bad severity",
                    "suggestion": "Fix",
                },
                {
                    "agent": "style",
                    "file": "app/db.py",
                    "line": 42,
                    "severity": "low",
                    "message": "SQL injection via string concatenation",
                    "suggestion": "Format query safely",
                },
                {
                    "agent": "security",
                    "file": "app/db.py",
                    "line": 42,
                    "severity": "critical",
                    "message": "SQL injection",
                    "suggestion": "Use parameterized query",
                },
                {
                    "agent": "tests",
                    "file": "app/api.py",
                    "line": 10,
                    "severity": "medium",
                    "message": "Missing edge case test",
                    "suggestion": "Add empty input test",
                },
            ]
        }
        result = aggregate(state)
        self.assertEqual(result["decision"], "REQUEST_CHANGES")
        self.assertEqual(len(result["final_findings"]), 2)
        self.assertEqual(result["final_findings"][0]["severity"], "critical")
        self.assertEqual(result["final_findings"][1]["severity"], "medium")
        self.assertEqual(len(result["errors"]), 2)
        self.assertTrue(all(e["code"] == "INVALID_LLM_SCHEMA" for e in result["errors"]))

    def test_aggregate_comment_when_only_low_or_medium(self) -> None:
        state = {
            "findings": [
                {
                    "agent": "style",
                    "file": "app/main.py",
                    "line": 5,
                    "severity": "low",
                    "message": "Add docstring",
                    "suggestion": "Add docstring",
                }
            ]
        }
        result = aggregate(state)
        self.assertEqual(result["decision"], "COMMENT")

    def test_summarize_deterministic_fallback_emits_diagnostic(self) -> None:
        state = {
            "pr_title": "Fix bug",
            "decision": "REQUEST_CHANGES",
            "final_findings": [
                {
                    "agent": "security",
                    "file": "app/db.py",
                    "line": 42,
                    "severity": "critical",
                    "message": "SQL injection",
                    "suggestion": "Parameterize query",
                }
            ],
        }
        from app.request_keys import use_user_keys

        with (
            use_user_keys({"GROQ_API_KEY": "gsk_dummy"}),
            patch("app.agents.aggregator.ChatGroq", side_effect=TimeoutError("429 timed out")),
        ):
            result = summarize(state)

        self.assertIn("REQUEST_CHANGES", result["summary"])
        self.assertIn("SQL injection", result["summary"])
        self.assertEqual(result["errors"][0]["code"], "GROQ_RATE_LIMIT_OR_TIMEOUT")

    def test_run_specialist_agent_maps_output_parser_exception_to_invalid_schema(self) -> None:
        state = {
            "diff_files": [{"filename": "app/a.py", "patch": "@@ -1 +1 @@\n+x = 1"}],
            "token_estimate": 10,
        }
        with patch(
            "app.agents.base._invoke_with_retry",
            side_effect=OutputParserException("Malformed JSON"),
        ):
            result = run_specialist_agent("security", "prompt", state)
        self.assertEqual(result["findings"], [])
        self.assertEqual(result["errors"][0]["code"], "INVALID_LLM_SCHEMA")

    def test_parse_issue_list_json_normalizes_and_recovers_valid_items(self) -> None:
        raw = (
            "```json\n"
            '{"issues": [\n'
            '  {"file": "app.py", "line": "3", "severity": "HIGH", "message": "Hardcoded key", "suggestion": "Use os.getenv(\'KEY\')\nwith fallback"},\n'
            '  {"file": "app.py", "line": "bad", "severity": "info", "message": "Broken", "suggestion": "Drop me"}\n'
            "]}\n"
            "```"
        )
        parsed, dropped = parse_issue_list_json(raw)
        self.assertEqual(len(parsed.issues), 1)
        self.assertEqual(parsed.issues[0].line, 3)
        self.assertEqual(parsed.issues[0].severity, "high")
        self.assertEqual(len(dropped), 1)
        self.assertIn("item[1]", dropped[0])

    def test_invoke_with_retry_recovers_from_groq_json_validate_failed(self) -> None:
        from app.agents.base import _invoke_with_retry

        class FakeJsonValidateError(Exception):
            def __init__(self) -> None:
                super().__init__("Error code: 400 - json_validate_failed")
                self.body = {
                    "error": {
                        "code": "json_validate_failed",
                        "failed_generation": (
                            '```json\n{"issues":[{"file":"app.py","line":3,"severity":"high",'
                            '"message":"Hardcoded key","suggestion":"Use env var"}]}\n```'
                        ),
                    }
                }

        mock_llm = MagicMock()
        mock_llm.invoke.side_effect = FakeJsonValidateError()
        with patch("app.agents.base._get_structured_llm", return_value=mock_llm):
            parsed, dropped = _invoke_with_retry("sys", "usr")
        self.assertEqual(dropped, [])
        self.assertEqual(len(parsed.issues), 1)
        self.assertEqual(parsed.issues[0].file, "app.py")

    def test_post_review_reports_unmapped_and_comment_cap_overflow(self) -> None:
        findings = [
            {
                "agent": "style",
                "file": "app/a.py",
                "line": i,
                "severity": "low",
                "message": f"Issue {i}",
                "suggestion": "Fix",
            }
            for i in range(1, 28)
        ] + [
            {
                "agent": "bug_logic",
                "file": "app/a.py",
                "line": 999,
                "severity": "high",
                "message": "Outside hunk",
                "suggestion": "Check",
            }
        ]
        state = {
            "post_to_github": False,
            "diff_files": [{"filename": "app/a.py", "valid_lines": list(range(1, 30))}],
            "final_findings": findings,
        }
        result = post_review(state)
        self.assertEqual(result["inline_comment_count"], 25)
        self.assertEqual(result["summary_only_count"], 3)
        codes = {e["code"] for e in result["errors"]}
        self.assertIn("INLINE_LINE_UNMAPPED", codes)
        self.assertIn("COMMENT_CAP_OVERFLOW", codes)


class TestGraphAndApi(unittest.TestCase):
    def setUp(self) -> None:
        _RATE_BUCKETS.clear()
        self.client, self._env_patch = setup_authenticated_client(app)

    def tearDown(self) -> None:
        self._env_patch.stop()
        get_settings.cache_clear()

    def test_graph_compiled(self) -> None:
        self.assertIsNotNone(review_app)

    def test_manual_review_defaults_to_dry_run_true(self) -> None:
        req = ManualReviewRequest(repo=TEST_REPO, pr_number=1)
        self.assertTrue(req.dry_run)

    def test_health_endpoint(self) -> None:
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json(), {"status": "ok"})

    def test_cors_allows_configured_origin(self) -> None:
        resp = self.client.options(
            "/review",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "POST",
            },
        )
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.headers.get("access-control-allow-origin"), "http://localhost:5173")

    def test_protected_routes_require_jwt_cookie(self) -> None:
        unauth_client = TestClient(app)
        checks = [
            ("post", "/prs/suggest", {"repo": TEST_REPO}),
            ("post", "/paths/suggest", {"repo": TEST_REPO}),
            ("post", "/files/preview", {"repo": TEST_REPO, "mode": "pr_review", "pr_number": 1}),
            ("post", "/review", {"repo": TEST_REPO, "pr_number": 1}),
            ("post", "/review/stream", {"repo": TEST_REPO, "pr_number": 1}),
            ("post", "/full-review", {"repo": TEST_REPO}),
            ("post", "/full-review/stream", {"repo": TEST_REPO}),
            ("get", "/reviews/nonexistent", None),
            ("get", "/reviews", None),
            ("delete", "/reviews", None),
        ]
        for method, path, body in checks:
            resp = getattr(unauth_client, method)(path, json=body) if body is not None else getattr(unauth_client, method)(path)
            self.assertEqual(resp.status_code, 401, f"{method.upper()} {path} returned {resp.status_code}")
            self.assertEqual(resp.json()["error"]["code"], "API_UNAUTHORIZED")

    def test_review_endpoint_rate_limit(self) -> None:
        with (
            patch.dict(os.environ, {"RATE_LIMIT_PER_MINUTE": "1"}),
            patch("app.main.execute_review", return_value={"id": "1", "decision": "COMMENT"}),
        ):
            get_settings.cache_clear()
            first = self.client.post(
                "/review",
                json={"repo": TEST_REPO, "pr_number": 1},
            )
            second = self.client.post(
                "/review",
                json={"repo": TEST_REPO, "pr_number": 1},
            )
            self.assertEqual(first.status_code, 200)
            self.assertEqual(second.status_code, 429)
            self.assertEqual(second.json()["error"]["code"], "API_RATE_LIMIT")
        get_settings.cache_clear()

    def test_files_preview_pr_mode_computes_token_budget_fit(self) -> None:
        mock_files = [
            SimpleNamespace(filename="app/small.py", status="modified", patch="@@ -1 +1 @@\n+x = 1"),
            SimpleNamespace(filename="package-lock.json", status="modified", patch="@@ -1 +1 @@\n+lock"),
            SimpleNamespace(filename="app/big.py", status="modified", patch="@@ -1 +1 @@\n" + "+a = 1\n" * 200),
        ]
        mock_pr = MagicMock()
        mock_pr.get_files.return_value = mock_files
        mock_repo = MagicMock()
        mock_repo.get_pull.return_value = mock_pr
        mock_gh = MagicMock()
        mock_gh.get_repo.return_value = mock_repo

        with patch("app.github_client._get_github_client", return_value=mock_gh):
            resp = self.client.post(
                "/files/preview",
                json={"repo": TEST_REPO, "mode": "pr_review", "pr_number": 2, "token_budget": 400},
            )

        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["reviewable_files"], 2)
        by_path = {f["path"]: f for f in data["files"]}
        self.assertTrue(by_path["app/small.py"]["within_budget"])
        self.assertTrue(by_path["package-lock.json"]["skipped"])
        self.assertEqual(by_path["package-lock.json"]["skip_reason"], "lockfile")
        self.assertFalse(by_path["app/big.py"]["within_budget"])

    def test_fetch_diff_honors_selected_files(self) -> None:
        mock_files = [
            SimpleNamespace(filename="app/a.py", status="modified", patch="@@ -1 +1 @@\n+a = 1"),
            SimpleNamespace(filename="app/b.py", status="modified", patch="@@ -1 +1 @@\n+b = 2"),
        ]
        mock_pr = MagicMock()
        mock_pr.title = "Selected files PR"
        mock_pr.body = ""
        mock_pr.head.sha = "sha1"
        mock_pr.get_files.return_value = mock_files
        mock_repo = MagicMock()
        mock_repo.get_pull.return_value = mock_pr
        mock_repo.get_contents.side_effect = GithubException(404, {"message": "Not Found"}, None)
        mock_gh = MagicMock()
        mock_gh.get_repo.return_value = mock_repo

        with patch("app.github_client._get_github_client", return_value=mock_gh):
            result = fetch_diff(
                {
                    "repo": TEST_REPO,
                    "pr_number": 1,
                    "selected_files": ["app/b.py"],
                    "token_budget": 4000,
                }
            )
        self.assertEqual([f["filename"] for f in result["diff_files"]], ["app/b.py"])


if __name__ == "__main__":
    unittest.main()
