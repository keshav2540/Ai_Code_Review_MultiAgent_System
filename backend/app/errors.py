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

    def __init__(
        self,
        error: ReviewError,
        status_code: int = 500,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(error.summary)
        self.error = error
        self.status_code = status_code
        self.headers = headers or {}


ERROR_CATALOG: dict[str, dict] = {
    "GITHUB_AUTH_OR_SCOPE_ERROR": {
        "severity": "error",
        "summary": "GitHub authentication or permission check failed.",
        "root_cause": "GITHUB_TOKEN is missing, expired, or lacks repository Pull Request/Contents permissions.",
        "suggested_fix": "Check your GitHub Token in Settings, confirm it is not expired, and grant Pull requests (read/write) and Contents (read) scopes.",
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
    "REVIEW_EVENT_DOWNGRADED": {
        "severity": "warning",
        "summary": "Review posted as COMMENT (GitHub blocks REQUEST_CHANGES on your own PR).",
        "root_cause": "GitHub does not allow REQUEST_CHANGES on a pull request opened by the same token owner. The review was posted successfully as a COMMENT instead.",
        "suggested_fix": "No action needed — your review is live on GitHub. Use a separate bot/reviewer GitHub token if you want REQUEST_CHANGES.",
        "retryable": False,
    },
    "API_UNAUTHORIZED": {
        "severity": "error",
        "summary": "Authentication required.",
        "root_cause": "You are not logged in or your session has expired.",
        "suggested_fix": "Sign in to Code Review Studio and try again.",
        "retryable": False,
    },
    "INVALID_CREDENTIALS": {
        "severity": "error",
        "summary": "Invalid credentials.",
        "root_cause": "The user ID or password did not match.",
        "suggested_fix": "Check your user ID and password and try again.",
        "retryable": True,
    },
    "MISSING_USER_SECRET": {
        "severity": "error",
        "summary": "Required key is missing in Settings.",
        "root_cause": "Your account has not saved a required API key/token yet.",
        "suggested_fix": "Open Settings and save your required keys before running a review.",
        "retryable": False,
    },
    "SECRET_VALIDATION_ERROR": {
        "severity": "error",
        "summary": "Invalid key format or empty value.",
        "root_cause": "The submitted secret value was empty or did not match the expected format.",
        "suggested_fix": "Enter a valid non-empty key matching the required prefix and save again.",
        "retryable": False,
    },
    "SECRET_DECRYPTION_FAILED": {
        "severity": "error",
        "summary": "Unable to decrypt saved secret.",
        "root_cause": "Stored ciphertext could not be decrypted with the current server encryption key.",
        "suggested_fix": "Re-save the key in Settings or contact the administrator to verify ENCRYPTION_KEY.",
        "retryable": False,
    },
    "API_RATE_LIMIT": {
        "severity": "error",
        "summary": "Too many review requests sent in a short window.",
        "root_cause": "Backend per-minute rate limit for manual review triggers was exceeded.",
        "suggested_fix": "Wait up to 60 seconds before triggering another manual review.",
        "retryable": True,
    },
    "CSRF_ORIGIN_REJECTED": {
        "severity": "error",
        "summary": "Cross-site request blocked.",
        "root_cause": "The request Origin or Referer header did not match CORS_ALLOWED_ORIGINS.",
        "suggested_fix": "Send requests from an allowed frontend origin listed in CORS_ALLOWED_ORIGINS.",
        "retryable": False,
    },
    "INTERNAL_REVIEW_ERROR": {
        "severity": "error",
        "summary": "An unexpected internal error occurred while running the review pipeline.",
        "root_cause": "An unhandled exception occurred in the backend workflow.",
        "suggested_fix": "Check the FastAPI server logs for sanitized diagnostics and retry the request.",
        "retryable": True,
    },
}


def truncate_word_boundary(text: str, max_len: int = 400) -> str:
    """Truncate text cleanly at a word boundary with '...' — never cuts mid-word."""
    clean = (text or "").strip()
    if len(clean) <= max_len:
        return clean
    cutoff = clean.rfind(" ", 0, max_len)
    if cutoff <= 0:
        # Single long token with no spaces — return full token instead of cutting mid-word
        next_space = clean.find(" ")
        return clean if next_space == -1 else clean[:next_space] + "..."
    return clean[:cutoff].rstrip(" ,;:-") + "..."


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


class MissingUserKeyError(ReviewPipelineException):
    """Raised when an operation requires a user-level API key/token that is not active for this request."""

    def __init__(self, key_name: str, label: str | None = None, stage: str = "secrets") -> None:
        display = label or key_name
        super().__init__(
            make_error(
                "MISSING_USER_SECRET",
                stage=stage,
                summary=f"Please add your {display} in Settings",
                root_cause=f"Required setting {key_name} is not saved for your account.",
                suggested_fix=f"Open Settings, save your {display} ({key_name}), and retry.",
                retryable=False,
            ),
            status_code=400,
        )


def extract_retry_after_seconds(exc: Exception) -> float | None:
    """Extract Retry-After delay (seconds) from HTTP headers or Groq TPM message."""
    resp = getattr(exc, "response", None)
    headers = getattr(resp, "headers", None) if resp is not None else None
    if headers:
        raw = headers.get("retry-after") or headers.get("Retry-After")
        if raw is not None:
            try:
                return max(0.0, min(60.0, float(str(raw).strip())))
            except ValueError:
                pass
    text = str(exc)
    import re

    m = re.search(r"try again in\s+([0-9]+(?:\.[0-9]+)?)\s*(ms|s)", text, re.IGNORECASE)
    if m:
        val = float(m.group(1))
        if m.group(2).lower() == "ms":
            val /= 1000.0
        return max(0.0, min(60.0, val))
    return None


def is_http_413(exc: Exception) -> bool:
    """Return True when an exception indicates HTTP 413 / request too large (must split, not just wait)."""
    status = getattr(exc, "status_code", None)
    if status == 413:
        return True
    text = str(exc).lower()
    return "413" in text or "request too large" in text or "payload too large" in text


def is_groq_rate_limit_or_timeout(exc: Exception) -> bool:
    """Return True when an exception indicates an LLM rate limit (429/413 TPM), timeout, or connection error."""
    name = type(exc).__name__.lower()
    text = str(exc).lower()
    status = getattr(exc, "status_code", None)
    if status in (413, 429):
        return True
    return (
        "ratelimit" in name
        or "timeout" in name
        or "connection" in name
        or "connecterror" in name
        or "429" in text
        or "413" in text
        or "rate limit" in text
        or "tokens per minute" in text
        or "request too large" in text
        or "timed out" in text
        or "connection error" in text
        or "connection reset" in text
    )


def _extract_github_error_details(data: object) -> str:
    """Extract GitHub REST API error detail entries from exc.data['errors']."""
    if not isinstance(data, dict):
        return ""
    raw_errors = data.get("errors")
    if not isinstance(raw_errors, list) or not raw_errors:
        return ""
    parts: list[str] = []
    for item in raw_errors[:5]:
        if isinstance(item, str) and item.strip():
            parts.append(item.strip())
        elif isinstance(item, dict):
            msg = item.get("message")
            field = item.get("field")
            code = item.get("code")
            if isinstance(msg, str) and msg.strip():
                parts.append(msg.strip())
            elif field or code:
                parts.append(f"{field or 'field'}: {code or 'invalid'}")
    return "; ".join(parts)


def classify_github_exception(
    exc: GithubException, stage: str
) -> ReviewPipelineException:
    """Map a PyGithub GithubException into a sanitized ReviewPipelineException."""
    status = getattr(exc, "status", 500) or 500
    data = getattr(exc, "data", None)
    message = data.get("message", "") if isinstance(data, dict) else str(exc)
    details = _extract_github_error_details(data)
    full_message = f"{message} ({details})" if details else message
    lowered = full_message.lower()

    if status == 429 or (
        status == 403 and ("rate limit" in lowered or "secondary rate" in lowered)
    ):
        return ReviewPipelineException(
            make_error(
                "GITHUB_RATE_LIMIT",
                stage,
                root_cause=f"GitHub responded with HTTP {status}: {full_message[:260]}",
            ),
            status_code=429,
        )

    if status in (401, 403):
        return ReviewPipelineException(
            make_error(
                "GITHUB_AUTH_OR_SCOPE_ERROR",
                stage,
                root_cause=f"GitHub responded with HTTP {status}: {full_message[:260]}",
            ),
            status_code=status,
        )

    if status == 404:
        return ReviewPipelineException(
            make_error(
                "GITHUB_AUTH_OR_SCOPE_ERROR",
                stage,
                summary="GitHub repository, pull request, or branch was not found.",
                root_cause=f"GitHub returned HTTP 404 ({full_message[:200]}). Either the resource does not exist or GITHUB_TOKEN lacks access.",
                suggested_fix="Verify owner/repo, PR number or branch name, and confirm GITHUB_TOKEN has access to the repository.",
            ),
            status_code=404,
        )

    if status == 422:
        if "own pull request" in lowered or "request changes" in lowered:
            fix = (
                "GitHub blocks REQUEST_CHANGES on your own pull request. "
                "Use a separate bot/reviewer GitHub token, or run with dry_run=true."
            )
        elif any(tok in lowered for tok in ("line", "position", "path", "diff", "commit")):
            fix = (
                "One or more inline comment lines/paths no longer matched the PR diff. "
                "Re-run the review to refresh the diff or switch to dry_run=true."
            )
        else:
            fix = (
                "GitHub rejected the review payload (check whether the PR is closed/locked "
                "or whether the token owner is the PR author). Try running with dry_run=true."
            )
        return ReviewPipelineException(
            make_error(
                "INTERNAL_REVIEW_ERROR",
                stage,
                summary="GitHub rejected the pull request review (HTTP 422).",
                root_cause=f"GitHub returned HTTP 422: {full_message[:300]}",
                suggested_fix=fix,
                retryable=False,
            ),
            status_code=422,
        )

    return ReviewPipelineException(
        make_error(
            "INTERNAL_REVIEW_ERROR",
            stage,
            summary="GitHub API request failed.",
            root_cause=f"GitHub returned HTTP {status}: {full_message[:260]}",
            suggested_fix="Verify repository permissions and try again.",
            retryable=status >= 500,
        ),
        status_code=502 if status >= 500 else status,
    )
