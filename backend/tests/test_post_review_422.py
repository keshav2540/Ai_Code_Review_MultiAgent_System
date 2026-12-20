"""Tests for GitHub HTTP 422 diagnostics and safe fallbacks in post_review."""

import unittest
from unittest.mock import MagicMock, patch

from github import GithubException

from app.errors import classify_github_exception
from app.github_client import post_review
from app.request_keys import use_user_keys


class TestPostReview422(unittest.TestCase):
    def _base_state(self, decision: str = "REQUEST_CHANGES") -> dict:
        return {
            "repo": "example/repo",
            "pr_number": 7,
            "post_to_github": True,
            "decision": decision,
            "summary": "Review summary.",
            "diff_files": [{"filename": "app.py", "valid_lines": [1, 2, 3]}],
            "final_findings": [
                {
                    "agent": "bug_logic",
                    "file": "app.py",
                    "line": 2,
                    "severity": "high",
                    "category": "bug",
                    "message": "Wrong operator.",
                    "suggestion": "Use + instead of -.",
                }
            ],
        }

    def test_classify_422_surfaces_errors_array_details(self) -> None:
        exc = GithubException(
            422,
            data={
                "message": "Unprocessable Entity",
                "errors": ["Can not request changes on your own pull request"],
            },
        )
        res = classify_github_exception(exc, "post_review")
        self.assertEqual(res.status_code, 422)
        self.assertIn("Can not request changes on your own pull request", res.error.root_cause)
        self.assertIn("REQUEST_CHANGES", res.error.suggested_fix)

        exc_line = GithubException(
            422,
            data={
                "message": "Unprocessable Entity",
                "errors": [{"resource": "PullRequestReviewComment", "field": "line", "code": "invalid"}],
            },
        )
        res_line = classify_github_exception(exc_line, "post_review")
        self.assertIn("line: invalid", res_line.error.root_cause)
        self.assertIn("diff", res_line.error.suggested_fix.lower())

    def test_post_review_downgrades_self_request_changes_to_comment(self) -> None:
        mock_pr = MagicMock()
        mock_pr.create_review.side_effect = [
            GithubException(
                422,
                data={
                    "message": "Unprocessable Entity",
                    "errors": ["Can not request changes on your own pull request"],
                },
            ),
            None,
        ]
        mock_gh = MagicMock()
        mock_gh.get_repo.return_value.get_pull.return_value = mock_pr

        with use_user_keys({"GITHUB_TOKEN": "ghp_dummy1234567890"}):
            with patch("app.github_client._get_github_client", return_value=mock_gh):
                result = post_review(self._base_state("REQUEST_CHANGES"))

        self.assertEqual(mock_pr.create_review.call_count, 2)
        second_kwargs = mock_pr.create_review.call_args_list[1].kwargs
        self.assertEqual(second_kwargs["event"], "COMMENT")
        self.assertEqual(len(second_kwargs["comments"]), 1)
        self.assertIn("does not allow `REQUEST_CHANGES` on your own pull request", second_kwargs["body"])
        self.assertEqual(result["inline_comment_count"], 1)
        downgraded = next(e for e in result["errors"] if e["code"] == "REVIEW_EVENT_DOWNGRADED")
        self.assertEqual(downgraded["severity"], "warning")

    def test_post_review_falls_back_to_summary_when_inline_comments_422(self) -> None:
        mock_pr = MagicMock()
        mock_pr.create_review.side_effect = [
            GithubException(
                422,
                data={
                    "message": "Unprocessable Entity",
                    "errors": [{"field": "line", "code": "invalid"}],
                },
            ),
            None,
        ]
        mock_gh = MagicMock()
        mock_gh.get_repo.return_value.get_pull.return_value = mock_pr

        with use_user_keys({"GITHUB_TOKEN": "ghp_dummy1234567890"}):
            with patch("app.github_client._get_github_client", return_value=mock_gh):
                result = post_review(self._base_state("COMMENT"))

        self.assertEqual(mock_pr.create_review.call_count, 2)
        second_kwargs = mock_pr.create_review.call_args_list[1].kwargs
        self.assertEqual(second_kwargs["comments"], [])
        self.assertIn("### Additional Findings", second_kwargs["body"])
        self.assertEqual(result["inline_comment_count"], 0)
        self.assertEqual(result["summary_only_count"], 1)
        self.assertIn("INLINE_LINE_UNMAPPED", {e["code"] for e in result["errors"]})

    def test_post_review_handles_self_review_and_inline_422_together(self) -> None:
        mock_pr = MagicMock()
        mock_pr.create_review.side_effect = [
            GithubException(
                422,
                data={"message": "Unprocessable Entity", "errors": ["Can not request changes on your own pull request"]},
            ),
            GithubException(
                422,
                data={"message": "Unprocessable Entity", "errors": [{"field": "position", "code": "invalid"}]},
            ),
            None,
        ]
        mock_gh = MagicMock()
        mock_gh.get_repo.return_value.get_pull.return_value = mock_pr

        with use_user_keys({"GITHUB_TOKEN": "ghp_dummy1234567890"}):
            with patch("app.github_client._get_github_client", return_value=mock_gh):
                result = post_review(self._base_state("REQUEST_CHANGES"))

        self.assertEqual(mock_pr.create_review.call_count, 3)
        final_kwargs = mock_pr.create_review.call_args_list[2].kwargs
        self.assertEqual(final_kwargs["event"], "COMMENT")
        self.assertEqual(final_kwargs["comments"], [])
        self.assertEqual(result["inline_comment_count"], 0)
        self.assertEqual(result["summary_only_count"], 1)


if __name__ == "__main__":
    unittest.main()
