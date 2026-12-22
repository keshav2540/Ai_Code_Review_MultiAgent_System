"""FastAPI backend exposing manual PR review, Full Code Review, token-aware file preview, and SSE streaming."""

from collections.abc import Iterator
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import logging
from threading import BoundedSemaphore, Lock
import time
from typing import Literal
from urllib.parse import urlsplit
import uuid
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator

from app.auth import SESSION_COOKIE_NAME, get_current_user, router as auth_router
from app.config import get_settings, validate_startup_config
from app.db import assert_plain_str, close_db, get_reviews_collection, init_db
from app.errors import ReviewPipelineException, make_error
from app.github_client import (
    list_repo_directories,
    list_repo_pull_requests,
    list_reviewable_files,
)
from app.graph import AGENTS, full_review_app, review_app
from app.log_filter import install_secret_redaction_filter, redact_secrets_deep
from app.rate_limit import check_rate_limit
from app.request_keys import clear_run_keys, load_user_review_keys, register_run_keys, use_user_keys
from app.settings_routes import router as settings_router

install_secret_redaction_filter()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Fail fast if required MongoDB/JWT/encryption config is missing; manage shared client."""
    validate_startup_config()
    init_db()
    try:
        yield
    finally:
        close_db()


app = FastAPI(title="Code Review Studio API", version="0.5.0", lifespan=lifespan)

# Configure strict CORS allowlist with credentials enabled for httpOnly session cookies
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(get_settings().cors_allowed_origins),
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type"],
)


def _allowed_origins_set() -> set[str]:
    return {o.strip().rstrip("/").lower() for o in get_settings().cors_allowed_origins if o.strip()}


def _csrf_reject(root_cause: str) -> JSONResponse:
    return JSONResponse(
        status_code=403,
        content={
            "error": make_error(
                "CSRF_ORIGIN_REJECTED",
                stage="csrf",
                root_cause=root_cause,
            ).model_dump()
        },
    )


@app.middleware("http")
async def csrf_origin_check(request: Request, call_next):
    """Validate Origin/Referer against CORS_ALLOWED_ORIGINS on cookie-authenticated mutations."""
    if request.method in ("POST", "PUT", "DELETE") and SESSION_COOKIE_NAME in request.cookies:
        allowed = _allowed_origins_set()
        origin = request.headers.get("origin")
        if origin is not None:
            normalized = origin.strip().rstrip("/").lower()
            if normalized == "null" or normalized not in allowed:
                logger.warning("CSRF check rejected Origin=%r on %s %s", origin, request.method, request.url.path)
                return _csrf_reject("Origin header did not match allowed origins.")
        else:
            referer = request.headers.get("referer")
            if referer is not None:
                parsed = urlsplit(referer.strip())
                ref_origin = (
                    f"{parsed.scheme}://{parsed.netloc}".lower()
                    if parsed.scheme and parsed.netloc
                    else ""
                )
                if not ref_origin or ref_origin not in allowed:
                    logger.warning(
                        "CSRF check rejected Referer=%r on %s %s",
                        referer,
                        request.method,
                        request.url.path,
                    )
                    return _csrf_reject("Referer header did not match allowed origins.")
    return await call_next(request)

app.include_router(auth_router)
app.include_router(settings_router)

# Global cap on concurrent reviews (default 5) to protect worker threads and memory.
_REVIEW_SEMAPHORE_LOCK = Lock()
_REVIEW_SEMAPHORE: BoundedSemaphore | None = None
_REVIEW_SEMAPHORE_CAPACITY = 0


def _get_review_semaphore() -> BoundedSemaphore:
    global _REVIEW_SEMAPHORE, _REVIEW_SEMAPHORE_CAPACITY
    capacity = get_settings().max_concurrent_reviews
    with _REVIEW_SEMAPHORE_LOCK:
        if _REVIEW_SEMAPHORE is None or _REVIEW_SEMAPHORE_CAPACITY != capacity:
            _REVIEW_SEMAPHORE = BoundedSemaphore(capacity)
            _REVIEW_SEMAPHORE_CAPACITY = capacity
        return _REVIEW_SEMAPHORE


def _acquire_review_slot() -> BoundedSemaphore:
    sem = _get_review_semaphore()
    if not sem.acquire(blocking=False):
        raise ReviewPipelineException(
            make_error(
                "API_RATE_LIMIT",
                stage="concurrency",
                summary="Server is busy running the maximum number of concurrent reviews.",
                root_cause=f"All {get_settings().max_concurrent_reviews} review slots are currently in use.",
                suggested_fix="Wait 15 seconds and retry your review.",
            ),
            status_code=429,
            headers={"Retry-After": "15"},
        )
    return sem


DEFAULT_IGNORE_GLOBS = [
    "public/output.css",
    "node_modules/**",
    ".venv/**",
    "dist/**",
    "build/**",
    "*.lock",
    "*.min.js",
    "*.min.css",
    "*.min.*",
    "*.map",
    "*.png",
    "*.jpg",
    "*.jpeg",
    "*.gif",
    "*.webp",
    "*.svg",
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
    ignore_globs: list[str] = Field(
        default_factory=lambda: list(DEFAULT_IGNORE_GLOBS), max_length=30
    )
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
    ignore_globs: list[str] = Field(
        default_factory=lambda: list(DEFAULT_IGNORE_GLOBS), max_length=30
    )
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
async def handle_pipeline_exception(
    _request: Request, exc: ReviewPipelineException
) -> JSONResponse:
    """Return structured ReviewError JSON without exposing stack traces."""
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": exc.error.model_dump()},
        headers=exc.headers or None,
    )


@app.exception_handler(Exception)
async def handle_unexpected_exception(
    _request: Request, exc: Exception
) -> JSONResponse:
    """Catch-all handler converting unhandled errors into sanitized ReviewError payloads."""
    logger.exception("Unhandled server error: %s", type(exc).__name__)
    err = make_error(
        "INTERNAL_REVIEW_ERROR",
        stage="server",
        root_cause=f"Unexpected {type(exc).__name__} in backend handler.",
    )
    return JSONResponse(status_code=500, content={"error": err.model_dump()})


def enforce_rate_limit(user_id: str = Depends(get_current_user)) -> None:
    """Enforce a per-user MongoDB-backed sliding/fixed-window rate limit."""
    check_rate_limit(
        scope="api",
        identity=user_id,
        limit=get_settings().rate_limit_per_minute,
        stage="rate_limit",
    )


def _peek_execution_info(owner_user_id: str | None) -> tuple[str, int, int]:
    """Return (execution_mode, active_keys, max_concurrency) without decrypting any secrets."""
    from app.config import get_seed_groq_api_keys, resolve_max_concurrency
    from app.db import get_groq_key_pool_collection

    count = 0
    if owner_user_id:
        try:
            count = get_groq_key_pool_collection().count_documents(
                {"user_id": owner_user_id, "enabled": True, "status": {"$ne": "invalid"}}
            )
        except Exception:
            count = 0
    seed_count = len(get_seed_groq_api_keys())
    effective_keys = max(1, count + seed_count)
    max_conc = resolve_max_concurrency(effective_keys)
    exec_mode = "parallel" if (count + seed_count >= 2 and max_conc > 1) else "sequential"
    return exec_mode, effective_keys, max_conc


def _init_progress(
    mode: str,
    enabled_agents: list[str] | None,
    post_to_github: bool,
    owner_user_id: str | None = None,
) -> tuple[dict, dict]:
    """Initialize step and per-agent status trackers for UI progress bars."""
    exec_mode, active_keys, max_conc = _peek_execution_info(owner_user_id)
    pipeline_steps = {
        "fastapi": "completed",
        "fetch": "running",
        "agents": "pending",
        "execution_mode": exec_mode,
        "active_keys": active_keys,
        "max_concurrency": max_conc,
        "aggregate": "pending",
        "summarize": "pending",
        "post_review": "skipped"
        if (mode == "full_code" or not post_to_github)
        else "pending",
    }
    agent_statuses = {
        name: (
            "pending"
            if (enabled_agents is None or name in enabled_agents)
            else "skipped"
        )
        for name in AGENTS
    }
    return pipeline_steps, agent_statuses


def compute_agents_step_status(agent_statuses: dict[str, str]) -> str:
    """Aggregate specialist agent statuses into completed | partial | failed | skipped."""
    active = [st for st in agent_statuses.values() if st != "skipped"]
    if not active:
        return "skipped"
    failed_or_warn = [st for st in active if st in ("failed", "warning")]
    if not failed_or_warn:
        return "completed"
    if len(failed_or_warn) == len(active):
        return "failed"
    return "partial"


def format_agents_progress(agent_statuses: dict[str, str]) -> str:
    """Return human-readable progress string such as 'agent 3/5 running' or '5/5 completed'."""
    active = [st for st in agent_statuses.values() if st != "skipped"]
    total = len(active)
    if total == 0:
        return "0/0 skipped"
    done = sum(1 for st in active if st in ("completed", "warning", "failed"))
    if done >= total:
        return f"{total}/{total} {compute_agents_step_status(agent_statuses)}"
    return f"agent {done + 1}/{total} running"


_STEP_TIMING_KEY: dict[str, str] = {
    "fetch_diff": "fetch",
    "fetch_repo_files": "fetch",
    "deterministic_checks": "deterministic_checks",
    "specialist_groups": "agents",
    "coverage_recheck": "recheck",
    "aggregate": "aggregate",
    "fix_verifier": "fix_verifier",
    "summarize": "summarize",
    "post_review": "post_review",
}


def _record_step_duration(pipeline_steps: dict, node_name: str, duration_ms: float) -> None:
    key = _STEP_TIMING_KEY.get(node_name)
    if not key:
        return
    durations = pipeline_steps.setdefault("step_durations_ms", {})
    durations[key] = round(float(durations.get(key, 0.0)) + max(0.0, duration_ms), 1)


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
        pipeline_steps["agents_progress"] = format_agents_progress(agent_statuses)
    elif node_name == "specialist_groups":
        group_statuses = node_output.get("group_agent_statuses") or {}
        for name, st in group_statuses.items():
            if agent_statuses.get(name) != "skipped":
                agent_statuses[name] = st
        m = node_output.get("metrics") or {}
        if m.get("execution_mode"):
            pipeline_steps["execution_mode"] = m["execution_mode"]
        if isinstance(m.get("active_keys"), int):
            pipeline_steps["active_keys"] = m["active_keys"]
        if isinstance(m.get("max_concurrency"), int):
            pipeline_steps["max_concurrency"] = m["max_concurrency"]
        pipeline_steps["agents"] = compute_agents_step_status(agent_statuses)
        pipeline_steps["agents_progress"] = format_agents_progress(agent_statuses)
        pipeline_steps["aggregate"] = "running"
    elif node_name in AGENTS:
        if agent_statuses.get(node_name) != "skipped":
            node_errors = node_output.get("errors") or []
            has_failure = any(
                e.get("severity") == "error"
                or e.get("code") in ("INTERNAL_REVIEW_ERROR", "GROQ_RATE_LIMIT_OR_TIMEOUT")
                for e in node_errors
                if isinstance(e, dict)
            )
            if has_failure and not (node_output.get("findings") or []):
                agent_statuses[node_name] = "failed"
            elif node_errors:
                agent_statuses[node_name] = "warning"
            else:
                agent_statuses[node_name] = "completed"
        pipeline_steps["agents_progress"] = format_agents_progress(agent_statuses)
        if all(st != "pending" for st in agent_statuses.values()):
            pipeline_steps["agents"] = compute_agents_step_status(agent_statuses)
            pipeline_steps["aggregate"] = "running"
    elif node_name == "coverage_recheck":
        pipeline_steps["agents"] = compute_agents_step_status(agent_statuses)
        pipeline_steps["agents_progress"] = format_agents_progress(agent_statuses)
        pipeline_steps["aggregate"] = "running"
    elif node_name == "aggregate":
        pipeline_steps["agents"] = compute_agents_step_status(agent_statuses)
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
    owner_user_id: str | None = None,
    total_duration_ms: float | None = None,
) -> dict:
    """Build and persist a normalized review record for PR and Full Code runs."""
    review_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc)
    metrics = dict(final_state.get("metrics") or {})
    if total_duration_ms is not None:
        metrics["total_duration_ms"] = round(total_duration_ms, 1)
    if isinstance(pipeline_steps.get("step_durations_ms"), dict):
        metrics["step_durations_ms"] = dict(pipeline_steps["step_durations_ms"])
    record = redact_secrets_deep(
        {
            "id": review_id,
            "owner_user_id": owner_user_id,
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
            "token_budget": final_state.get(
                "token_budget", get_settings().max_pr_token_budget
            ),
            "batch_count": final_state.get("batch_count", 1),
            "trimmed_files": final_state.get("trimmed_files", []),
            "files_scanned": final_state.get(
                "files_scanned", len(final_state.get("diff_files", []))
            ),
            "files_skipped": final_state.get("files_skipped", 0),
            "inline_comment_count": final_state.get("inline_comment_count", 0),
            "summary_only_count": final_state.get("summary_only_count", 0),
            "pipeline_steps": pipeline_steps,
            "agent_statuses": agent_statuses,
            "metrics": metrics,
            "posted_to_github": post_to_github,
            "created_at": now.isoformat(),
        }
    )
    if owner_user_id:
        get_reviews_collection().insert_one(
            {
                "review_id": review_id,
                "owner_user_id": assert_plain_str(owner_user_id, "owner_user_id"),
                "created_at": now,
                "data": record,
            }
        )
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


def _run_graph_sync(
    graph_app,
    mode: str,
    initial_state: dict,
    *,
    user_keys: dict[str, str] | None = None,
    owner_user_id: str | None = None,
    slot_semaphore: BoundedSemaphore | None = None,
) -> dict:
    """Execute a compiled LangGraph app synchronously with per-request decrypted keys."""
    post_to_github = bool(initial_state.get("post_to_github", False))
    pipeline_steps, agent_statuses = _init_progress(
        mode,
        initial_state.get("enabled_agents"),
        post_to_github,
        owner_user_id=owner_user_id,
    )
    final_state = dict(initial_state)

    run_id = register_run_keys(user_keys) if user_keys is not None else None
    run_state = dict(initial_state)
    if run_id:
        run_state["_run_key_id"] = run_id
    if owner_user_id:
        run_state["_cache_scope"] = owner_user_id

    def _exec() -> None:
        nonlocal final_state
        last_ts = time.perf_counter()
        for stream_kind, chunk in graph_app.stream(
            run_state, stream_mode=["updates", "values"]
        ):
            if stream_kind == "updates" and isinstance(chunk, dict):
                now_ts = time.perf_counter()
                elapsed_ms = (now_ts - last_ts) * 1000.0
                last_ts = now_ts
                for node_name, node_output in chunk.items():
                    _record_step_duration(pipeline_steps, node_name, elapsed_ms)
                    _advance_progress(
                        pipeline_steps,
                        agent_statuses,
                        node_name,
                        node_output or {},
                        post_to_github,
                    )
            elif stream_kind == "values" and isinstance(chunk, dict):
                final_state = chunk

    run_started = time.perf_counter()
    try:
        if user_keys is not None:
            with use_user_keys(user_keys):
                _exec()
        else:
            _exec()
    finally:
        clear_run_keys(run_id)
        if slot_semaphore is not None:
            slot_semaphore.release()

    total_ms = round((time.perf_counter() - run_started) * 1000.0, 1)
    logger.info(
        "Review completed mode=%s repo=%s total_duration_ms=%.1f findings=%d errors=%d",
        mode,
        initial_state.get("repo"),
        total_ms,
        len(final_state.get("final_findings") or []),
        len(final_state.get("errors") or []),
    )
    return _build_review_record(
        mode=mode,
        initial_state=initial_state,
        final_state=final_state,
        pipeline_steps=pipeline_steps,
        agent_statuses=agent_statuses,
        post_to_github=post_to_github,
        owner_user_id=owner_user_id,
        total_duration_ms=total_ms,
    )


def _format_sse(event_name: str, data: dict) -> str:
    return f"event: {event_name}\ndata: {json.dumps(data)}\n\n"


def _stream_graph_sse(
    graph_app,
    mode: str,
    initial_state: dict,
    *,
    user_keys: dict[str, str] | None = None,
    owner_user_id: str | None = None,
    slot_semaphore: BoundedSemaphore | None = None,
) -> Iterator[str]:
    """Yield safe Server-Sent Events for live pipeline steps, final result, or sanitized error."""
    post_to_github = bool(initial_state.get("post_to_github", False))
    pipeline_steps, agent_statuses = _init_progress(
        mode,
        initial_state.get("enabled_agents"),
        post_to_github,
        owner_user_id=owner_user_id,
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

    run_id = register_run_keys(user_keys) if user_keys is not None else None
    run_state = dict(initial_state)
    if run_id:
        run_state["_run_key_id"] = run_id
    if owner_user_id:
        run_state["_cache_scope"] = owner_user_id

    try:

        def _iter_events() -> Iterator[str]:
            nonlocal final_state
            last_ts = time.perf_counter()
            for stream_kind, chunk in graph_app.stream(
                run_state, stream_mode=["updates", "values"]
            ):
                if stream_kind == "values" and isinstance(chunk, dict):
                    final_state = chunk
                elif stream_kind == "updates" and isinstance(chunk, dict):
                    now_ts = time.perf_counter()
                    elapsed_ms = (now_ts - last_ts) * 1000.0
                    last_ts = now_ts
                    for node_name, node_output in chunk.items():
                        _record_step_duration(pipeline_steps, node_name, elapsed_ms)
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

        stream_started = time.perf_counter()
        if user_keys is not None:
            with use_user_keys(user_keys):
                yield from _iter_events()
        else:
            yield from _iter_events()

        stream_ms = round((time.perf_counter() - stream_started) * 1000.0, 1)
        logger.info(
            "Streamed review completed mode=%s repo=%s total_duration_ms=%.1f findings=%d errors=%d",
            mode,
            initial_state.get("repo"),
            stream_ms,
            len(final_state.get("final_findings") or []),
            len(final_state.get("errors") or []),
        )
        record = _build_review_record(
            mode=mode,
            initial_state=initial_state,
            final_state=final_state,
            pipeline_steps=pipeline_steps,
            agent_statuses=agent_statuses,
            post_to_github=post_to_github,
            owner_user_id=owner_user_id,
            total_duration_ms=stream_ms,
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
    finally:
        clear_run_keys(run_id)
        if slot_semaphore is not None:
            slot_semaphore.release()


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
    user_keys: dict[str, str] | None = None,
    owner_user_id: str | None = None,
    slot_semaphore: BoundedSemaphore | None = None,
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
    return _run_graph_sync(
        review_app,
        "pr_review",
        initial_state,
        user_keys=user_keys,
        owner_user_id=owner_user_id,
        slot_semaphore=slot_semaphore,
    )


def execute_full_review(
    payload: FullReviewRequest,
    *,
    user_keys: dict[str, str] | None = None,
    owner_user_id: str | None = None,
    slot_semaphore: BoundedSemaphore | None = None,
) -> dict:
    """Invoke the Full Code Review workflow synchronously (never posts to GitHub)."""
    initial_state = _build_full_review_state(payload)
    return _run_graph_sync(
        full_review_app,
        "full_code",
        initial_state,
        user_keys=user_keys,
        owner_user_id=owner_user_id,
        slot_semaphore=slot_semaphore,
    )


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
    dependencies=[Depends(enforce_rate_limit)],
)
def suggest_prs(
    payload: PrSuggestRequest,
    user_id: str = Depends(get_current_user),
) -> dict:
    """List recent repository pull requests using the logged-in user's GitHub token."""
    user_keys = load_user_review_keys(user_id, require_groq=False, require_github=True)
    with use_user_keys(user_keys):
        return list_repo_pull_requests(repo_name=payload.repo)


@app.post(
    "/paths/suggest",
    dependencies=[Depends(enforce_rate_limit)],
)
def suggest_paths(
    payload: PathSuggestRequest,
    user_id: str = Depends(get_current_user),
) -> dict:
    """List repository directory paths using the logged-in user's GitHub token."""
    user_keys = load_user_review_keys(user_id, require_groq=False, require_github=True)
    with use_user_keys(user_keys):
        return list_repo_directories(repo_name=payload.repo, branch=payload.branch)


@app.post(
    "/files/preview",
    dependencies=[Depends(enforce_rate_limit)],
)
def preview_files(
    payload: FilePreviewRequest,
    user_id: str = Depends(get_current_user),
) -> dict:
    """List reviewable PR or repo files using the logged-in user's GitHub token."""
    user_keys = load_user_review_keys(user_id, require_groq=False, require_github=True)
    with use_user_keys(user_keys):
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
    dependencies=[Depends(enforce_rate_limit)],
)
def trigger_manual_review(
    payload: ManualReviewRequest,
    user_id: str = Depends(get_current_user),
) -> dict:
    """Manually trigger a PR review using the logged-in user's encrypted keys."""
    user_keys = load_user_review_keys(user_id, require_groq=True, require_github=True)
    sem = _acquire_review_slot()
    try:
        return execute_review(
            repo=payload.repo,
            pr_number=payload.pr_number,
            post_to_github=not payload.dry_run,
            include_reviewbot_yml=payload.include_reviewbot_yml,
            include_contributing_md=payload.include_contributing_md,
            token_budget=payload.token_budget,
            enabled_agents=payload.enabled_agents,
            selected_files=payload.selected_files,
            user_keys=user_keys,
            owner_user_id=user_id,
        )
    finally:
        sem.release()


@app.post(
    "/review/stream",
    dependencies=[Depends(enforce_rate_limit)],
)
def stream_manual_review(
    payload: ManualReviewRequest,
    user_id: str = Depends(get_current_user),
) -> StreamingResponse:
    """Stream live step updates and final PR review result using the logged-in user's keys."""
    user_keys = load_user_review_keys(user_id, require_groq=True, require_github=True)
    sem = _acquire_review_slot()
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
        _stream_graph_sse(
            review_app,
            "pr_review",
            initial_state,
            user_keys=user_keys,
            owner_user_id=user_id,
            slot_semaphore=sem,
        ),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post(
    "/full-review",
    dependencies=[Depends(enforce_rate_limit)],
)
def trigger_full_review(
    payload: FullReviewRequest,
    user_id: str = Depends(get_current_user),
) -> dict:
    """Run a scoped Full Code Review using the logged-in user's keys (never posts to GitHub)."""
    user_keys = load_user_review_keys(user_id, require_groq=True, require_github=True)
    sem = _acquire_review_slot()
    try:
        return execute_full_review(
            payload, user_keys=user_keys, owner_user_id=user_id
        )
    finally:
        sem.release()


@app.post(
    "/full-review/stream",
    dependencies=[Depends(enforce_rate_limit)],
)
def stream_full_review(
    payload: FullReviewRequest,
    user_id: str = Depends(get_current_user),
) -> StreamingResponse:
    """Stream live step updates and final Full Code Review result using the logged-in user's keys."""
    user_keys = load_user_review_keys(user_id, require_groq=True, require_github=True)
    sem = _acquire_review_slot()
    initial_state = _build_full_review_state(payload)
    return StreamingResponse(
        _stream_graph_sse(
            full_review_app,
            "full_code",
            initial_state,
            user_keys=user_keys,
            owner_user_id=user_id,
            slot_semaphore=sem,
        ),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/reviews/{review_id}")
def get_review(
    review_id: str,
    user_id: str = Depends(get_current_user),
) -> dict:
    """Fetch a stored review belonging strictly to the logged-in user."""
    try:
        clean_id = assert_plain_str(review_id, "review_id")
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Review not found") from exc
    doc = get_reviews_collection().find_one(
        {"review_id": clean_id, "owner_user_id": user_id},
        {"_id": 0, "data": 1},
    )
    if not doc or not doc.get("data"):
        raise HTTPException(status_code=404, detail="Review not found")
    return doc["data"]


@app.get("/reviews")
def list_reviews(
    repo: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    user_id: str = Depends(get_current_user),
) -> list[dict]:
    """List recent reviews belonging strictly to the logged-in user (newest first, capped)."""
    query: dict = {"owner_user_id": user_id}
    if repo is not None and repo.strip():
        try:
            query["data.repo"] = assert_plain_str(repo, "repo")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Invalid repo filter") from exc
    cursor = (
        get_reviews_collection()
        .find(query, {"_id": 0, "data": 1})
        .sort([("created_at", -1), ("_id", -1)])
        .limit(limit)
    )
    return [doc["data"] for doc in cursor if doc.get("data")]


@app.delete("/reviews")
def clear_reviews(user_id: str = Depends(get_current_user)) -> dict:
    """Clear stored review history belonging strictly to the logged-in user."""
    res = get_reviews_collection().delete_many({"owner_user_id": user_id})
    return {"cleared": res.deleted_count}
