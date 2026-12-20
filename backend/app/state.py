"""Shared LangGraph workflow state and strict Pydantic validation schemas."""

from typing import Annotated, Literal, TypedDict
import operator
from pydantic import BaseModel, Field, field_validator

Severity = Literal["critical", "high", "medium", "low"]
ALLOWED_SEVERITIES: tuple[str, ...] = ("critical", "high", "medium", "low")

Category = Literal["security", "bug", "performance", "style", "tests", "error-handling"]
ALLOWED_CATEGORIES: tuple[str, ...] = (
    "security",
    "bug",
    "performance",
    "style",
    "tests",
    "error-handling",
)

AGENT_DEFAULT_CATEGORY: dict[str, str] = {
    "security": "security",
    "bug_logic": "bug",
    "performance": "performance",
    "style": "style",
    "tests": "tests",
    "recheck": "bug",
    "coverage_pass": "bug",
}


class Issue(BaseModel):
    """Single code review issue returned by a specialist agent."""

    file: str = Field(description="Relative file path from the PR diff.")
    line: int = Field(description="1-based line number from the numbered source text.")
    severity: Severity = Field(description="Issue severity: critical, high, medium, or low.")
    category: Category | None = Field(
        default=None,
        description="Category: security, bug, performance, style, tests, or error-handling.",
    )
    message: str = Field(description="Concise explanation of the real root cause.")
    suggestion: str = Field(description="Concrete, actionable fix.")
    code_fix: str = Field(
        default="",
        description="Optional minimal before/after code snippet for the fix.",
    )


class IssueList(BaseModel):
    """Structured list of issues produced by an agent."""

    issues: list[Issue] = Field(default_factory=list)


class VerifiedFix(BaseModel):
    """Single fix verification result returned by the Fix Verifier agent."""

    index: int = Field(description="0-based index of the finding being verified.")
    valid: bool = Field(description="True if the suggested fix solves the issue without conflicts.")
    rewritten_suggestion: str = Field(default="", description="Corrected fix text if invalid.")
    rewritten_code_fix: str = Field(default="", description="Corrected before/after code snippet.")
    fix_needs_review: bool = Field(default=False, description="True if human review is required.")
    reason: str = Field(default="", description="Brief rationale when rewritten or flagged.")


class VerifiedFixList(BaseModel):
    """Batch of fix verification decisions."""

    fixes: list[VerifiedFix] = Field(default_factory=list)


class ValidatedFinding(BaseModel):
    """Strict post-LLM finding schema enforced before aggregation and GitHub posting."""

    agent: str
    file: str
    line: int
    severity: Severity
    category: Category = "bug"
    message: str
    suggestion: str
    code_fix: str = ""
    line_unverified: bool = False
    fix_needs_review: bool = False
    merged_agents: list[str] = Field(default_factory=list)

    @field_validator("agent", "file", "message", "suggestion")
    @classmethod
    def _must_be_non_empty_str(cls, value: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Field must be a non-empty string")
        return value.strip()

    @field_validator("category", mode="before")
    @classmethod
    def _normalize_category(cls, value: object) -> str:
        if isinstance(value, str):
            norm = value.strip().lower().replace("_", "-")
            if norm in ALLOWED_CATEGORIES:
                return norm
        return "bug"

    @field_validator("line", mode="before")
    @classmethod
    def _must_be_positive_int(cls, value: object) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError("line must be a positive integer >= 1")
        return value


class ReviewState(TypedDict, total=False):
    """Shared state passed across all nodes in the LangGraph review workflow."""

    mode: Literal["pr_review", "full_code"]
    repo: str
    pr_number: int
    branch: str
    target_path: str
    ignore_globs: list[str]
    max_files: int | None
    selected_files: list[str]
    pr_title: str
    pr_body: str
    repo_context: str
    diff_files: list[dict]
    findings: Annotated[list[dict], operator.add]
    final_findings: list[dict]
    unmapped_findings: list[dict]
    errors: Annotated[list[dict], operator.add]
    coverage: dict
    summary: str
    decision: Literal["COMMENT", "REQUEST_CHANGES"]
    post_to_github: bool
    enabled_agents: list[str]
    include_reviewbot_yml: bool
    include_contributing_md: bool
    token_budget: int
    token_estimate: int
    batch_count: int
    trimmed_files: list[str]
    files_scanned: int
    files_skipped: int
    inline_comment_count: int
    summary_only_count: int
    _run_key_id: str
