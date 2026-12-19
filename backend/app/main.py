"""FastAPI backend exposing manual PR review, Full Code Review, token-aware file preview, and SSE streaming."""

from collections import defaultdict, deque
from collections.abc import Iterator
from datetime import datetime, timezone
import hmac
import json
import logging
from threading import Lock
import time
from typing import Literal
import uuid
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator

from app.config import get_settings
from app.errors import ReviewPipelineException, make_error
from app.github_client import list_repo_directories, list_repo_pull_requests, list_reviewable_files
from app.graph import AGENTS, full_review_app, review_app

logger = logging.getLogger(__name__)

app = FastAPI(title="Multi-Agent AI Code Reviewer", version="0.4.0")

# Configure CORS from environment allowlist
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(get_settings().cors_allowed_origins),
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "X-API-Key", "Authorization"],
)

# In-memory store for recent review results (swap for SQLite/PostgreSQL in production)
REVIEW_STORE: dict[str, dict] = {}
_RATE_BUCKETS: dict[str, deque[float]] = defaultdict(deque)
_RATE_LOCK = Lock()

DEFAULT_IGNORE_GLOBS = [
    "node_modules/**",
    ".venv/**",
    "dist/**",
    "build/**",
    "*.lock",
    "*.min.*",
]


class _BaseReviewOptions(BaseModel):
    """Shared options and validators for manual PR and Full Code review triggers."""

    repo: str = Field(pattern=r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
    dry_run: bool = True
    include_reviewbot_yml: bool = True
    include_contributing_md: bool = True
    token_budget: int | None = Field(default=None, gt=250, le=50000)
    enabled_agents: list[str] | None = None
    selected_files: list[str] | None = None

    @field_validator("enabled_agents")
    @classmethod
    def _validate_agents(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        invalid = [name for name in value if name not in AGENTS]
        if invalid:
            raise ValueError(f"Unsupported agent name(s): {', '.join(invalid)}")
        return value

    @field_validator("selected_files")
    @classmethod
    def _validate_selected_files(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        cleaned: list[str] = []
        for path in value:
            clean = path.strip().strip("/")
            if not clean or ".." in clean.split("/") or clean.startswith("~"):
                raise ValueError(f"Invalid file path in selected_files: {path}")
            cleaned.append(clean)
        return cleaned


class ManualReviewRequest(_BaseReviewOptions):
    """Payload for triggering a PR review manually (defaults to dry_run=True)."""

    pr_number: int = Field(gt=0)


class FullReviewRequest(_BaseReviewOptions):
    """Payload for triggering a scoped Full Code Review (never posts to GitHub)."""

    branch: str = Field(default="", max_length=120)
    target_path: str = Field(default="", max_length=250)
    ignore_globs: list[str] = Field(default_factory=lambda: list(DEFAULT_IGNORE_GLOBS), max_length=30)
    max_files: int | None = Field(default=None, gt=0)

    @field_validator("branch")
    @classmethod
    def _validate_branch(cls, value: str) -> str:
        clean = value.strip()
        if not clean:
            return ""
        if ".." in clean or any(ch.isspace() for ch in clean):
            raise ValueError("Invalid branch name")
        return clean

    @field_validator("target_path")
    @classmethod
    def _validate_target_path(cls, value: str) -> str:
        clean = value.strip().strip("/")
        if ".." in clean.split("/") or clean.startswith("~"):
            raise ValueError("Path traversal is not allowed in target_path")
        return clean


class FilePreviewRequest(BaseModel):
    """Payload for loading the token-aware file selection list before a manual review."""

    repo: str = Field(pattern=r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
    mode: Literal["pr_review", "full_code"] = "pr_review"
    pr_number: int | None = Field(default=None, gt=0)
    branch: str = Field(default="", max_length=120)
    target_path: str = Field(default="", max_length=250)
    ignore_globs: list[str] = Field(default_factory=lambda: list(DEFAULT_IGNORE_GLOBS), max_length=30)
    token_budget: int | None = Field(default=None, gt=250, le=50000)

    @field_validator("branch")
    @classmethod
    def _validate_branch(cls, value: str) -> str:
        clean = value.strip()
        if not clean:
            return ""
        if ".." in clean or any(ch.isspace() for ch in clean):
            raise ValueError("Invalid branch name")
        return clean

    @field_validator("target_path")
    @classmethod
    def _validate_target_path(cls, value: str) -> str:
        clean = value.strip().strip("/")
        if ".." in clean.split("/") or clean.startswith("~"):
            raise ValueError("Path traversal is not allowed in target_path")
        return clean


@app.exception_handler(ReviewPipelineException)
async def handle_pipeline_exception(_request: Request, exc: ReviewPipelineException) -> JSONResponse:
    """Return structured ReviewError JSON without exposing stack traces."""
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.error.model_dump()},
    )


@app.exception_handler(Exception)
async def handle_unexpected_exception(_request: Request, exc: Exception) -> JSONResponse:
    """Catch-all handler converting unhandled errors into sanitized ReviewError payloads."""
    logger.exception("Unhandled server error: %s", type(exc).__name__)
    err = make_error(
        "INTERNAL_REVIEW_ERROR",
        stage="server",
        root_cause=f"Unexpected {type(exc).__name__} in backend handler.",
    )
    return JSONResponse(status_code=500, content={"error": err.model_dump()})


def require_api_key(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    authorization: str | None = Header(default=None),
) -> None:
    """Enforce optional REVIEW_API_KEY on manual and dashboard endpoints."""
    configured = get_settings().review_api_key
    if not configured:
        return

    token = x_api_key
    if not token and authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()

    if not token or not hmac.compare_digest(configured, token):
        raise ReviewPipelineException(
            make_error("API_UNAUTHORIZED", stage="auth"),
            status_code=401,
        )


def enforce_rate_limit(request: Request) -> None:
    """Enforce a per-client sliding-window rate limit on manual review requests."""
    limit = get_settings().rate_limit_per_minute
    if limit <= 0:
        return

    client_ip = request.client.host if request.client else "unknown"
    now = time.monotonic()
    cutoff = now - 60.0

    with _RATE_LOCK:
        bucket = _RATE_BUCKETS[client_ip]
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        if len(bucket) >= limit:
            raise ReviewPipelineException(
                make_error("API_RATE_LIMIT", stage="rate_limit"),
                status_code=429,
            )
        bucket.append(now)


def _init_progress(mode: str, enabled_agents: list[str] | None, post_to_github: bool) -> tuple[dict, dict]:
    """Initialize step and per-agent status trackers for UI progress bars."""
    pipeline_steps = {
        "fastapi": "completed",
        "fetch": "running",
        "agents": "pending",
        "aggregate": "pending",
        "summarize": "pending",
        "post_review": "skipped" if (mode == "full_code" or not post_to_github) else "pending",
    }
    agent_statuses = {
        name: ("pending" if (enabled_agents is None or name in enabled_agents) else "skipped")
        for name in AGENTS
    }
    return pipeline_steps, agent_statuses


def _advance_progress(
    pipeline_steps: dict,
    agent_statuses: dict,
    node_name: str,
    node_output: dict,
    post_to_github: bool,
) -> None:
    """Update pipeline step and per-agent statuses when a LangGraph node completes."""
    if node_name in ("fetch_diff", "fetch_repo_files"):
        pipeline_steps["fetch"] = "completed"
        pipeline_steps["agents"] = "running"
    elif node_name in AGENTS:
        if agent_statuses.get(node_name) != "skipped":
            agent_statuses[node_name] = "warning" if node_output.get("errors") else "completed"
        if all(st != "pending" for st in agent_statuses.values()):
            pipeline_steps["agents"] = "completed"
            pipeline_steps["aggregate"] = "running"
    elif node_name == "coverage_recheck":
        pipeline_steps["agents"] = "completed"
        pipeline_steps["aggregate"] = "running"
    elif node_name == "aggregate":
        pipeline_steps["agents"] = "completed"
        pipeline_steps["aggregate"] = "completed"
        pipeline_steps["summarize"] = "running"
    elif node_name == "fix_verifier":
        pipeline_steps["aggregate"] = "completed"
        pipeline_steps["summarize"] = "running"
    elif node_name == "summarize":
        pipeline_steps["summarize"] = "completed"
        if pipeline_steps["post_review"] == "pending":
            pipeline_steps["post_review"] = "running"
    elif node_name == "post_review":
        pipeline_steps["post_review"] = "completed" if post_to_github else "skipped"


def _build_review_record(
    *,
    mode: str,
    initial_state: dict,
    final_state: dict,
    pipeline_steps: dict,
    agent_statuses: dict,
    post_to_github: bool,
) -> dict:
    """Build and persist a normalized review record for PR and Full Code runs."""
    review_id = str(uuid.uuid4())
    record = {
        "id": review_id,
        "mode": mode,
        "repo": initial_state["repo"],
        "pr_number": initial_state.get("pr_number"),
        "branch": initial_state.get("branch"),
        "target_path": initial_state.get("target_path", ""),
        "pr_title": final_state.get("pr_title", ""),
        "decision": final_state.get("decision", "COMMENT"),
        "summary": final_state.get("summary", ""),
        "findings": final_state.get("final_findings", []),
        "coverage": final_state.get("coverage"),
        "errors": final_state.get("errors", []),
        "token_estimate": final_state.get("token_estimate", 0),
        "token_budget": final_state.get("token_budget", get_settings().max_pr_token_budget),
        "batch_count": final_state.get("batch_count", 1),
        "trimmed_files": final_state.get("trimmed_files", []),
        "files_scanned": final_state.get("files_scanned", len(final_state.get("diff_files", []))),
        "files_skipped": final_state.get("files_skipped", 0),
        "inline_comment_count": final_state.get("inline_comment_count", 0),
        "summary_only_count": final_state.get("summary_only_count", 0),
        "pipeline_steps": pipeline_steps,
        "agent_statuses": agent_statuses,
        "posted_to_github": post_to_github,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    REVIEW_STORE[review_id] = record
    return record


def _build_pr_state(
    repo: str,
    pr_number: int,
    post_to_github: bool,
    *,
    include_reviewbot_yml: bool = True,
    include_contributing_md: bool = True,
    token_budget: int | None = None,
    enabled_agents: list[str] | None = None,
    selected_files: list[str] | None = None,
) -> dict:
    state: dict = {
        "mode": "pr_review",
        "repo": repo,
        "pr_number": pr_number,
        "findings": [],
        "errors": [],
        "post_to_github": post_to_github,
        "include_reviewbot_yml": include_reviewbot_yml,
        "include_contributing_md": include_contributing_md,
    }
    if token_budget is not None:
        state["token_budget"] = token_budget
    if enabled_agents is not None:
        state["enabled_agents"] = enabled_agents
    if selected_files is not None:
        state["selected_files"] = selected_files
    return state


def _build_full_review_state(payload: FullReviewRequest) -> dict:
    state: dict = {
        "mode": "full_code",
        "repo": payload.repo,
        "branch": payload.branch,
        "target_path": payload.target_path,
        "ignore_globs": payload.ignore_globs,
        "max_files": payload.max_files,
        "findings": [],
        "errors": [],
        "post_to_github": False,
        "include_reviewbot_yml": payload.include_reviewbot_yml,
        "include_contributing_md": payload.include_contributing_md,
    }
    if payload.token_budget is not None:
        state["token_budget"] = payload.token_budget
    if payload.enabled_agents is not None:
        state["enabled_agents"] = payload.enabled_agents
    if payload.selected_files is not None:
        state["selected_files"] = payload.selected_files
    return state


def _run_graph_sync(graph_app, mode: str, initial_state: dict) -> dict:
    """Execute a compiled LangGraph app synchronously while capturing step/agent metadata."""
    post_to_github = bool(initial_state.get("post_to_github", False))
    pipeline_steps, agent_statuses = _init_progress(
        mode,
        initial_state.get("enabled_agents"),
        post_to_github,
    )
    final_state = dict(initial_state)

    for stream_kind, chunk in graph_app.stream(initial_state, stream_mode=["updates", "values"]):
        if stream_kind == "updates" and isinstance(chunk, dict):
            for node_name, node_output in chunk.items():
                _advance_progress(
                    pipeline_steps,
                    agent_statuses,
                    node_name,
                    node_output or {},
                    post_to_github,
                )
        elif stream_kind == "values" and isinstance(chunk, dict):
            final_state = chunk

    return _build_review_record(
        mode=mode,
        initial_state=initial_state,
        final_state=final_state,
        pipeline_steps=pipeline_steps,
        agent_statuses=agent_statuses,
        post_to_github=post_to_github,
    )


def _format_sse(event_name: str, data: dict) -> str:
    return f"event: {event_name}\ndata: {json.dumps(data)}\n\n"


def _stream_graph_sse(graph_app, mode: str, initial_state: dict) -> Iterator[str]:
    """Yield safe Server-Sent Events for live pipeline steps, final result, or sanitized error."""
    post_to_github = bool(initial_state.get("post_to_github", False))
    pipeline_steps, agent_statuses = _init_progress(
        mode,
        initial_state.get("enabled_agents"),
        post_to_github,
    )
    final_state = dict(initial_state)

    yield _format_sse(
        "step",
        {
            "step": "fastapi",
            "pipeline_steps": pipeline_steps,
            "agent_statuses": agent_statuses,
            "token_estimate": 0,
        },
    )

    try:
        for stream_kind, chunk in graph_app.stream(initial_state, stream_mode=["updates", "values"]):
            if stream_kind == "values" and isinstance(chunk, dict):
                final_state = chunk
            elif stream_kind == "updates" and isinstance(chunk, dict):
                for node_name, node_output in chunk.items():
                    _advance_progress(
                        pipeline_steps,
                        agent_statuses,
                        node_name,
                        node_output or {},
                        post_to_github,
                    )
                    yield _format_sse(
                        "step",
                        {
                            "step": node_name,
                            "pipeline_steps": dict(pipeline_steps),
                            "agent_statuses": dict(agent_statuses),
                            "token_estimate": final_state.get("token_estimate", 0),
                        },
                    )

        record = _build_review_record(
            mode=mode,
            initial_state=initial_state,
            final_state=final_state,
            pipeline_steps=pipeline_steps,
            agent_statuses=agent_statuses,
            post_to_github=post_to_github,
        )
        yield _format_sse("result", record)
    except ReviewPipelineException as exc:
        yield _format_sse("error", {"error": exc.error.model_dump()})
    except Exception as exc:
        logger.exception("Streaming review error (%s)", type(exc).__name__)
        err = make_error(
            "INTERNAL_REVIEW_ERROR",
            stage="stream",
            root_cause=f"Unexpected {type(exc).__name__} during streamed review.",
        )
        yield _format_sse("error", {"error": err.model_dump()})


def execute_review(
    repo: str,
    pr_number: int,
    post_to_github: bool = False,
    *,
    include_reviewbot_yml: bool = True,
    include_contributing_md: bool = True,
    token_budget: int | None = None,
    enabled_agents: list[str] | None = None,
    selected_files: list[str] | None = None,
) -> dict:
    """Invoke the PR Review LangGraph workflow synchronously and store the result."""
    initial_state = _build_pr_state(
        repo=repo,
        pr_number=pr_number,
        post_to_github=post_to_github,
        include_reviewbot_yml=include_reviewbot_yml,
        include_contributing_md=include_contributing_md,
        token_budget=token_budget,
        enabled_agents=enabled_agents,
        selected_files=selected_files,
    )
    return _run_graph_sync(review_app, "pr_review", initial_state)


def execute_full_review(payload: FullReviewRequest) -> dict:
    """Invoke the Full Code Review workflow synchronously (never posts to GitHub)."""
    initial_state = _build_full_review_state(payload)
    return _run_graph_sync(full_review_app, "full_code", initial_state)


@app.get("/health")
def health() -> dict[str, str]:
    """Uptime check endpoint."""
    return {"status": "ok"}


class PathSuggestRequest(BaseModel):
    """Payload for fetching directory path suggestions for Full Code Review."""

    repo: str = Field(pattern=r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
    branch: str = Field(default="", max_length=120)

    @field_validator("branch")
    @classmethod
    def _validate_branch(cls, value: str) -> str:
        clean = value.strip()
        if not clean:
            return ""
        if ".." in clean or any(ch.isspace() for ch in clean):
            raise ValueError("Invalid branch name")
        return clean


class PrSuggestRequest(BaseModel):
    """Payload for fetching pull request number suggestions for PR Review."""

    repo: str = Field(pattern=r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")


@app.post(
    "/prs/suggest",
    dependencies=[Depends(require_api_key), Depends(enforce_rate_limit)],
)
def suggest_prs(payload: PrSuggestRequest) -> dict:
    """List recent repository pull requests for PR number suggestions."""
    return list_repo_pull_requests(repo_name=payload.repo)


@app.post(
    "/paths/suggest",
    dependencies=[Depends(require_api_key), Depends(enforce_rate_limit)],
)
def suggest_paths(payload: PathSuggestRequest) -> dict:
    """List repository directory paths for Target Path suggestions."""
    return list_repo_directories(repo_name=payload.repo, branch=payload.branch)


@app.post(
    "/files/preview",
    dependencies=[Depends(require_api_key), Depends(enforce_rate_limit)],
)
def preview_files(payload: FilePreviewRequest) -> dict:
    """List reviewable PR or repo files with per-file estimated tokens and budget fit."""
    return list_reviewable_files(
        repo_name=payload.repo,
        mode=payload.mode,
        pr_number=payload.pr_number,
        branch=payload.branch,
        target_path=payload.target_path,
        ignore_globs=payload.ignore_globs,
        token_budget=payload.token_budget,
    )


@app.post(
    "/review",
    dependencies=[Depends(require_api_key), Depends(enforce_rate_limit)],
)
def trigger_manual_review(payload: ManualReviewRequest) -> dict:
    """Manually trigger a PR review (defaults to dry_run=True to prevent accidental GitHub posts)."""
    return execute_review(
        repo=payload.repo,
        pr_number=payload.pr_number,
        post_to_github=not payload.dry_run,
        include_reviewbot_yml=payload.include_reviewbot_yml,
        include_contributing_md=payload.include_contributing_md,
        token_budget=payload.token_budget,
        enabled_agents=payload.enabled_agents,
        selected_files=payload.selected_files,
    )


@app.post(
    "/review/stream",
    dependencies=[Depends(require_api_key), Depends(enforce_rate_limit)],
)
def stream_manual_review(payload: ManualReviewRequest) -> StreamingResponse:
    """Stream live step updates and final PR review result over Server-Sent Events."""
    initial_state = _build_pr_state(
        repo=payload.repo,
        pr_number=payload.pr_number,
        post_to_github=not payload.dry_run,
        include_reviewbot_yml=payload.include_reviewbot_yml,
        include_contributing_md=payload.include_contributing_md,
        token_budget=payload.token_budget,
        enabled_agents=payload.enabled_agents,
        selected_files=payload.selected_files,
    )
    return StreamingResponse(
        _stream_graph_sse(review_app, "pr_review", initial_state),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post(
    "/full-review",
    dependencies=[Depends(require_api_key), Depends(enforce_rate_limit)],
)
def trigger_full_review(payload: FullReviewRequest) -> dict:
    """Run a scoped Full Code Review on a branch/path without posting to GitHub."""
    return execute_full_review(payload)


@app.post(
    "/full-review/stream",
    dependencies=[Depends(require_api_key), Depends(enforce_rate_limit)],
)
def stream_full_review(payload: FullReviewRequest) -> StreamingResponse:
    """Stream live step updates and final Full Code Review result over Server-Sent Events."""
    initial_state = _build_full_review_state(payload)
    return StreamingResponse(
        _stream_graph_sse(full_review_app, "full_code", initial_state),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/reviews/{review_id}", dependencies=[Depends(require_api_key)])
def get_review(review_id: str) -> dict:
    """Fetch a stored review by ID."""
    record = REVIEW_STORE.get(review_id)
    if not record:
        raise HTTPException(status_code=404, detail="Review not found")
    return record


@app.get("/reviews", dependencies=[Depends(require_api_key)])
def list_reviews(repo: str | None = Query(default=None)) -> list[dict]:
    """List recent reviews, optionally filtered by repository full_name."""
    records = list(REVIEW_STORE.values())
    if repo:
        records = [r for r in records if r["repo"] == repo]
    return sorted(records, key=lambda r: r["created_at"], reverse=True)
