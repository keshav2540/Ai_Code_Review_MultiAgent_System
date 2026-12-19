"""Structured error diagnostics and exception mapping for ReviewBot."""

from typing import Literal
from github import GithubException
from pydantic import BaseModel

ErrorSeverity = Literal["error", "warning"]


class ReviewError(BaseModel):
    """Structured, user-actionable diagnostic returned by backend and displayed in UI."""

    code: str
    stage: str
    severity: ErrorSeverity = "error"
    summary: str
    root_cause: str
    suggested_fix: str
    retryable: bool = False


class ReviewPipelineException(Exception):
    """Controlled exception carrying a structured ReviewError and HTTP status code."""

    def __init__(self, error: ReviewError, status_code: int = 500) -> None:
        super().__init__(error.summary)
        self.error = error
        self.status_code = status_code


ERROR_CATALOG: dict[str, dict] = {
    "GITHUB_AUTH_OR_SCOPE_ERROR": {
        "severity": "error",
        "summary": "GitHub authentication or permission check failed.",
        "root_cause": "GITHUB_TOKEN is missing, expired, or lacks repository Pull Request/Contents permissions.",
        "suggested_fix": "Check GITHUB_TOKEN in .env, confirm it is not expired, and grant Pull requests (read/write) and Contents (read) scopes.",
        "retryable": False,
    },
    "GITHUB_RATE_LIMIT": {
        "severity": "error",
        "summary": "GitHub API rate limit reached.",
        "root_cause": "Primary or secondary GitHub REST API rate limit was exceeded for the configured token.",
        "suggested_fix": "Wait for the GitHub rate-limit window to reset, reduce manual review frequency, or switch to a GitHub App installation token.",
        "retryable": True,
    },
    "MISSING_PATCH_OR_RENAMED_FILE": {
        "severity": "warning",
        "summary": "One or more PR files had no unified diff patch and were skipped.",
        "root_cause": "GitHub omitted file.patch for a binary, overly large, or pure rename/permission-change file.",
        "suggested_fix": "No action needed for binary/renamed files; review oversized diffs manually if required.",
        "retryable": False,
    },
    "GROQ_RATE_LIMIT_OR_TIMEOUT": {
        "severity": "warning",
        "summary": "Groq LLM request timed out or hit a rate limit.",
        "root_cause": "Groq API returned a 429 rate limit or request timeout; deterministic fallback was used where supported.",
        "suggested_fix": "Lower the token budget slider, disable unused specialist agents, or retry after a short backoff.",
        "retryable": True,
    },
    "TOKEN_BUDGET_EXCEEDED": {
        "severity": "warning",
        "summary": "PR diff exceeded the configured token budget and was trimmed.",
        "root_cause": "Total diff + context characters exceeded the fixed per-run token budget before calling ChatGroq.",
        "suggested_fix": "Increase the token budget, disable .reviewbot.yml / CONTRIBUTING.md context, or narrow scope in Full Code Review mode.",
        "retryable": False,
    },
    "INVALID_LLM_SCHEMA": {
        "severity": "warning",
        "summary": "An agent returned malformed or out-of-schema findings that were safely dropped.",
        "root_cause": "LLM output missed required fields, used an invalid severity, or returned a non-positive line number.",
        "suggested_fix": "Inspect the affected agent log, keep temperature=0, or re-run with a smaller diff batch.",
        "retryable": True,
    },
    "INLINE_LINE_UNMAPPED": {
        "severity": "warning",
        "summary": "Some findings could not map to a RIGHT-side diff line and moved to the summary.",
        "root_cause": "The reported line number fell outside the changed unified diff hunks for that file.",
        "suggested_fix": "Review those items under Additional Findings in the PR summary body; no GitHub comment was lost.",
        "retryable": False,
    },
    "COMMENT_CAP_OVERFLOW": {
        "severity": "warning",
        "summary": "More than 25 inline findings were detected; overflow items moved to the summary.",
        "root_cause": "The post_review node caps inline PR comments at 25 to avoid flooding the pull request.",
        "suggested_fix": "Inspect the Additional Findings section of the summary or split large PRs into smaller changes.",
        "retryable": False,
    },
    "API_UNAUTHORIZED": {
        "severity": "error",
        "summary": "API key missing or invalid for protected review endpoint.",
        "root_cause": "REVIEW_API_KEY is enabled on the backend and the request lacked a matching X-API-Key header.",
        "suggested_fix": "Provide the matching X-API-Key header in ReviewBot Studio or unset REVIEW_API_KEY for local-only dev.",
        "retryable": False,
    },
    "API_RATE_LIMIT": {
        "severity": "error",
        "summary": "Too many review requests sent in a short window.",
        "root_cause": "Backend per-minute rate limit for manual review triggers was exceeded.",
        "suggested_fix": "Wait up to 60 seconds before triggering another manual review.",
        "retryable": True,
    },
    "INTERNAL_REVIEW_ERROR": {
        "severity": "error",
        "summary": "An unexpected internal error occurred while running the review pipeline.",
        "root_cause": "An unhandled exception occurred in the backend workflow.",
        "suggested_fix": "Check the FastAPI server logs for sanitized diagnostics and retry the request.",
        "retryable": True,
    },
}


def make_error(
    code: str,
    stage: str,
    *,
    root_cause: str | None = None,
    summary: str | None = None,
    suggested_fix: str | None = None,
    severity: ErrorSeverity | None = None,
    retryable: bool | None = None,
) -> ReviewError:
    """Construct a ReviewError populated from ERROR_CATALOG with optional overrides."""
    template = ERROR_CATALOG.get(code, ERROR_CATALOG["INTERNAL_REVIEW_ERROR"])
    return ReviewError(
        code=code,
        stage=stage,
        severity=severity or template["severity"],
        summary=summary or template["summary"],
        root_cause=root_cause or template["root_cause"],
        suggested_fix=suggested_fix or template["suggested_fix"],
        retryable=template["retryable"] if retryable is None else retryable,
    )


def is_groq_rate_limit_or_timeout(exc: Exception) -> bool:
    """Return True when an exception indicates an LLM rate limit or network timeout."""
    name = type(exc).__name__.lower()
    text = str(exc).lower()
    return (
        "ratelimit" in name
        or "timeout" in name
        or "429" in text
        or "rate limit" in text
        or "timed out" in text
    )


def classify_github_exception(exc: GithubException, stage: str) -> ReviewPipelineException:
    """Map a PyGithub GithubException into a sanitized ReviewPipelineException."""
    status = getattr(exc, "status", 500) or 500
    data = getattr(exc, "data", None)
    message = data.get("message", "") if isinstance(data, dict) else str(exc)
    lowered = message.lower()

    if status == 429 or (status == 403 and ("rate limit" in lowered or "secondary rate" in lowered)):
        return ReviewPipelineException(
            make_error(
                "GITHUB_RATE_LIMIT",
                stage,
                root_cause=f"GitHub responded with HTTP {status}: {message[:200]}",
            ),
            status_code=429,
        )

    if status in (401, 403):
        return ReviewPipelineException(
            make_error(
                "GITHUB_AUTH_OR_SCOPE_ERROR",
                stage,
                root_cause=f"GitHub responded with HTTP {status}: {message[:200]}",
            ),
            status_code=status,
        )

    if status == 404:
        return ReviewPipelineException(
            make_error(
                "GITHUB_AUTH_OR_SCOPE_ERROR",
                stage,
                summary="GitHub repository, pull request, or branch was not found.",
                root_cause=f"GitHub returned HTTP 404 ({message[:160]}). Either the resource does not exist or GITHUB_TOKEN lacks access.",
                suggested_fix="Verify owner/repo, PR number or branch name, and confirm GITHUB_TOKEN has access to the repository.",
            ),
            status_code=404,
        )

    return ReviewPipelineException(
        make_error(
            "INTERNAL_REVIEW_ERROR",
            stage,
            summary="GitHub API request failed.",
            root_cause=f"GitHub returned HTTP {status}: {message[:200]}",
            suggested_fix="Verify repository permissions and try again.",
            retryable=status >= 500,
        ),
        status_code=502 if status >= 500 else status,
    )
