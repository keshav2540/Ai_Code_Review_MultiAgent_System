"""GitHub REST API client for PR diffs, token-aware file selection, full-repo reads, and posting reviews."""

import fnmatch
import logging
from pathlib import PurePosixPath
import re
from github import Auth, Github, GithubException
from urllib3.util.retry import Retry

from app.agents.base import build_token_batches, estimate_tokens
from app.config import get_settings
from app.errors import ReviewPipelineException, classify_github_exception, make_error
from app.request_keys import bind_run_keys, require_request_key
from app.state import ReviewState

logger = logging.getLogger(__name__)

SKIP_FILENAMES = {
    "package-lock.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "poetry.lock",
    "Cargo.lock",
    "uv.lock",
    "Pipfile.lock",
    "composer.lock",
    "Gemfile.lock",
}
SKIP_SUFFIXES = (
    ".min.js",
    ".min.css",
    ".map",
    ".svg",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".pdf",
    ".lock",
    ".ico",
    ".woff",
    ".woff2",
)
HUNK_HEADER_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")


def should_skip_file(filename: str, status: str | None = None, patch: str | None = None) -> bool:
    """Return True for binary, deleted, lock, or minified files that should not be reviewed."""
    if status == "removed" or not patch:
        return True
    name = PurePosixPath(filename).name
    if name in SKIP_FILENAMES:
        return True
    return filename.lower().endswith(SKIP_SUFFIXES)


def _skip_reason(filename: str, status: str | None = None, patch: str | None = None) -> str | None:
    """Return a human-readable skip reason for a file, or None if reviewable."""
    if status == "removed":
        return "deleted"
    if patch is None:
        return "no_patch_or_binary"
    if not patch:
        return "empty_patch"
    name = PurePosixPath(filename).name
    if name in SKIP_FILENAMES:
        return "lockfile"
    if filename.lower().endswith(SKIP_SUFFIXES):
        return "binary_or_minified"
    return None


def matches_ignore_glob(path: str, ignore_globs: list[str]) -> bool:
    """Return True if path matches any user-configured ignore glob pattern."""
    posix_path = PurePosixPath(path)
    for pattern in ignore_globs:
        clean = pattern.strip()
        if not clean:
            continue
        if fnmatch.fnmatch(path, clean) or fnmatch.fnmatch(posix_path.name, clean):
            return True
        try:
            if posix_path.match(clean):
                return True
        except ValueError:
            continue
    return False


def extract_valid_right_lines(patch: str) -> set[int]:
    """Parse unified diff hunks and return valid RIGHT-side 1-based line numbers."""
    valid_lines: set[int] = set()
    new_line: int | None = None

    for raw_line in patch.splitlines():
        match = HUNK_HEADER_RE.match(raw_line)
        if match:
            new_line = int(match.group(1))
            continue

        if new_line is None:
            continue

        if raw_line.startswith("+") and not raw_line.startswith("+++"):
            valid_lines.add(new_line)
            new_line += 1
        elif raw_line.startswith("-") and not raw_line.startswith("---"):
            continue
        elif raw_line.startswith("\\"):
            continue
        else:
            valid_lines.add(new_line)
            new_line += 1

    return valid_lines


def _build_github_retry() -> Retry:
    """Retry/backoff configuration for transient GitHub 5xx and primary/secondary rate limits."""
    return Retry(
        total=3,
        backoff_factor=1.0,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET", "HEAD"}),
        respect_retry_after_header=True,
    )


def _get_github_client() -> Github:
    """Create a PyGithub client strictly from the logged-in user's decrypted token (fails closed)."""
    token = require_request_key("GITHUB_TOKEN", stage="github")
    settings = get_settings()
    return Github(
        auth=Auth.Token(token),
        timeout=settings.github_timeout_seconds,
        retry=_build_github_retry(),
    )


def _load_repo_context(repo, ref_sha: str, state: ReviewState, max_context_chars: int) -> str:
    """Load and cap optional .reviewbot.yml and CONTRIBUTING.md from the target ref."""
    context_candidates: list[str] = []
    if state.get("include_reviewbot_yml", True):
        context_candidates.append(".reviewbot.yml")
    if state.get("include_contributing_md", True):
        context_candidates.append("CONTRIBUTING.md")

    repo_context = ""
    remaining_ctx_chars = max_context_chars
    for candidate in context_candidates:
        if remaining_ctx_chars <= 0:
            break
        try:
            content_file = repo.get_contents(candidate, ref=ref_sha)
            if not isinstance(content_file, list):
                decoded = content_file.decoded_content.decode("utf-8", errors="ignore")
                header = f"--- {candidate} ---\n"
                content_budget = max(0, remaining_ctx_chars - len(header) - (1 if repo_context else 0))
                if content_budget == 0:
                    break
                snippet = f"{header}{decoded[:content_budget]}"
                repo_context = f"{repo_context}\n{snippet}".strip()
                remaining_ctx_chars = max_context_chars - len(repo_context)
        except GithubException as exc:
            if getattr(exc, "status", None) == 404:
                continue
            raise classify_github_exception(exc, "fetch_diff") from exc

    return repo_context


def _format_file_as_pseudo_diff(content: str) -> str:
    """Format file contents as an added unified-diff hunk so agents report exact 1-based lines."""
    lines = content.splitlines()
    if not lines:
        return ""
    body = "\n".join(f"+{line}" for line in lines)
    return f"@@ -0,0 +1,{len(lines)} @@\n{body}"


def _resolve_branch_and_tree(repo, repo_name: str, requested_branch: str, stage: str):
    """Resolve branch (auto-detecting default_branch if blank) and fetch its recursive git tree."""
    branch = requested_branch.strip() or getattr(repo, "default_branch", None) or "main"
    try:
        branch_obj = repo.get_branch(branch)
        branch_sha = branch_obj.commit.sha
        tree = repo.get_git_tree(branch_sha, recursive=True)
        return branch, branch_sha, tree
    except GithubException as exc:
        if getattr(exc, "status", None) == 404:
            default_branch = getattr(repo, "default_branch", None)
            hint = (
                f" Default branch for {repo_name} is '{default_branch}' — leave Branch blank to auto-detect or enter '{default_branch}'."
                if default_branch and default_branch != branch
                else ""
            )
            raise ReviewPipelineException(
                make_error(
                    "GITHUB_AUTH_OR_SCOPE_ERROR",
                    stage,
                    summary=f"Branch '{branch}' was not found in {repo_name}.",
                    root_cause=f"GitHub returned HTTP 404 for branch '{branch}'.",
                    suggested_fix=f"Verify the branch name and GITHUB_TOKEN permissions.{hint}",
                ),
                status_code=404,
            ) from exc
        raise classify_github_exception(exc, stage) from exc


SKIP_DIR_NAMES = {"node_modules", ".venv", "venv", "__pycache__", "dist", "build", ".git"}


def _collect_directory_paths(tree, max_dirs: int = 100) -> list[str]:
    """Collect sorted unique directory paths from a git tree, skipping noise directories."""
    dirs: set[str] = set()
    for item in tree.tree:
        if getattr(item, "type", None) != "tree":
            continue
        path = item.path.strip("/")
        parts = path.split("/")
        if any(part in SKIP_DIR_NAMES for part in parts):
            continue
        dirs.add(path)
        if len(dirs) >= max_dirs:
            break
    return sorted(dirs)


def _collect_branches(repo, max_branches: int = 100) -> tuple[str | None, list[str]]:
    """Return (default_branch, sorted_branch_names) capped at max_branches."""
    default_branch = getattr(repo, "default_branch", None)
    names: list[str] = []
    try:
        for branch_obj in repo.get_branches():
            names.append(branch_obj.name)
            if len(names) >= max_branches:
                break
    except GithubException as exc:
        logger.warning("Could not list branches for repo: %s", getattr(exc, "status", "unknown"))
    if default_branch and default_branch not in names:
        names.append(default_branch)
    names.sort(key=lambda n: (n != default_branch, n.lower()))
    return default_branch, names


def _collect_pull_requests(repo, max_prs: int = 30) -> list[dict]:
    """Return recent pull requests (open first, then newest) capped at max_prs."""
    pulls: list[dict] = []
    try:
        for pr in repo.get_pulls(state="all", sort="updated", direction="desc"):
            head = getattr(pr, "head", None)
            pulls.append(
                {
                    "number": pr.number,
                    "title": (getattr(pr, "title", "") or "").strip()[:80],
                    "state": getattr(pr, "state", "open") or "open",
                    "head_ref": getattr(head, "ref", "") if head else "",
                }
            )
            if len(pulls) >= max_prs:
                break
    except GithubException as exc:
        logger.warning("Could not list pull requests for repo: %s", getattr(exc, "status", "unknown"))
    pulls.sort(key=lambda p: (p["state"] != "open", -p["number"]))
    return pulls


def _get_pull_with_hint(repo, repo_name: str, pr_number: int, stage: str):
    """Fetch a PR by number, returning available PR numbers in the 404 diagnostic if missing."""
    try:
        return repo.get_pull(pr_number)
    except GithubException as exc:
        if getattr(exc, "status", None) == 404:
            available = _collect_pull_requests(repo, max_prs=10)
            if available:
                preview = ", ".join(
                    f"#{p['number']} ({p['title']})" if p["title"] else f"#{p['number']}"
                    for p in available[:6]
                )
                extra = f" (+{len(available) - 6} more)" if len(available) > 6 else ""
                summary = f"Pull request #{pr_number} was not found in {repo_name}."
                root_cause = f"GitHub returned HTTP 404 for PR #{pr_number}."
                suggested_fix = (
                    f"Available PRs in {repo_name}: {preview}{extra}. "
                    "Click Suggest next to Pull Request Number to pick one."
                )
            else:
                summary = f"Pull request #{pr_number} was not found in {repo_name} (0 pull requests found)."
                root_cause = f"GitHub returned HTTP 404 for PR #{pr_number}, and no open or closed PRs exist."
                suggested_fix = (
                    "Create a pull request on GitHub or switch to Full Code Review mode to review a branch directly."
                )
            raise ReviewPipelineException(
                make_error(
                    "GITHUB_AUTH_OR_SCOPE_ERROR",
                    stage,
                    summary=summary,
                    root_cause=root_cause,
                    suggested_fix=suggested_fix,
                ),
                status_code=404,
            ) from exc
        raise classify_github_exception(exc, stage) from exc


def list_repo_pull_requests(*, repo_name: str, max_prs: int = 30) -> dict:
    """List recent pull requests in a repository for PR number suggestions."""
    gh = _get_github_client()
    try:
        repo = gh.get_repo(repo_name)
    except GithubException as exc:
        raise classify_github_exception(exc, "prs_suggest") from exc

    return {
        "repo": repo_name,
        "pulls": _collect_pull_requests(repo, max_prs=max_prs),
    }


def list_repo_directories(*, repo_name: str, branch: str = "") -> dict:
    """List repository branches and directory paths for autocomplete in Full Code Review."""
    gh = _get_github_client()
    try:
        repo = gh.get_repo(repo_name)
    except GithubException as exc:
        raise classify_github_exception(exc, "paths_suggest") from exc

    default_branch, branches = _collect_branches(repo)
    requested = branch.strip()
    requested_not_found: str | None = None

    try:
        resolved_branch, _branch_sha, tree = _resolve_branch_and_tree(
            repo, repo_name, requested, "paths_suggest"
        )
    except ReviewPipelineException as exc:
        if exc.status_code == 404 and requested and default_branch and requested != default_branch:
            requested_not_found = requested
            resolved_branch, _branch_sha, tree = _resolve_branch_and_tree(
                repo, repo_name, default_branch, "paths_suggest"
            )
        else:
            raise

    return {
        "repo": repo_name,
        "branch": resolved_branch,
        "default_branch": default_branch,
        "branches": branches,
        "requested_branch_not_found": requested_not_found,
        "paths": _collect_directory_paths(tree),
    }


def list_reviewable_files(
    *,
    repo_name: str,
    mode: str,
    pr_number: int | None = None,
    branch: str = "",
    target_path: str = "",
    ignore_globs: list[str] | None = None,
    token_budget: int | None = None,
) -> dict:
    """List candidate PR or repo files with per-file estimated tokens and token-budget fit."""
    settings = get_settings()
    budget = token_budget or settings.max_pr_token_budget
    # Reserve up to 20% for optional repo context (matching apply_token_budget)
    file_budget = max(200, budget - (budget // 5))
    gh = _get_github_client()

    try:
        repo = gh.get_repo(repo_name)
    except GithubException as exc:
        raise classify_github_exception(exc, "files_preview") from exc

    files_out: list[dict] = []
    used_tokens = 0
    total_reviewable_tokens = 0
    resolved_branch: str | None = None
    directory_paths: list[str] = []
    truncated = False

    if mode == "pr_review":
        if not pr_number or pr_number < 1:
            raise ReviewPipelineException(
                make_error(
                    "INTERNAL_REVIEW_ERROR",
                    "files_preview",
                    summary="A valid PR number is required to list PR files.",
                    root_cause="pr_number was missing or <= 0.",
                    suggested_fix="Enter a positive PR number and try again.",
                    retryable=False,
                ),
                status_code=400,
            )
        pr = _get_pull_with_hint(repo, repo_name, pr_number, "files_preview")
        try:
            pr_files = list(pr.get_files())
        except GithubException as exc:
            raise classify_github_exception(exc, "files_preview") from exc

        for pr_file in pr_files:
            reason = _skip_reason(pr_file.filename, pr_file.status, pr_file.patch)
            patch = pr_file.patch or ""
            est_tokens = 0 if reason else estimate_tokens(f"FILE: {pr_file.filename}\n{patch}")
            within_budget = False
            if not reason:
                total_reviewable_tokens += est_tokens
                if used_tokens + est_tokens <= file_budget:
                    within_budget = True
                    used_tokens += est_tokens

            files_out.append(
                {
                    "path": pr_file.filename,
                    "status": pr_file.status or "modified",
                    "size_bytes": len(patch.encode("utf-8")),
                    "estimated_tokens": est_tokens,
                    "skipped": reason is not None,
                    "skip_reason": reason,
                    "within_budget": within_budget,
                }
            )
    else:
        resolved_branch, _branch_sha, tree = _resolve_branch_and_tree(
            repo, repo_name, branch, "files_preview"
        )
        directory_paths = _collect_directory_paths(tree)
        clean_target = target_path.strip("/")
        globs = ignore_globs or []

        for item in tree.tree:
            if getattr(item, "type", None) != "blob":
                continue
            path = item.path
            if clean_target and path != clean_target and not path.startswith(f"{clean_target}/"):
                continue

            size = getattr(item, "size", 0) or 0
            reason = _skip_reason(path, status="modified", patch="stub")
            if not reason and matches_ignore_glob(path, globs):
                reason = "ignored_glob"

            est_tokens = 0 if reason else max(1, (size + 3) // 4)
            within_budget = False
            if not reason:
                total_reviewable_tokens += est_tokens
                if used_tokens + est_tokens <= file_budget:
                    within_budget = True
                    used_tokens += est_tokens

            files_out.append(
                {
                    "path": path,
                    "status": "full",
                    "size_bytes": size,
                    "estimated_tokens": est_tokens,
                    "skipped": reason is not None,
                    "skip_reason": reason,
                    "within_budget": within_budget,
                }
            )

    logger.info(
        "Listed %d files for %s (mode=%s, reviewable_tokens=%d, budget=%d, truncated=%s)",
        len(files_out),
        repo_name,
        mode,
        total_reviewable_tokens,
        budget,
        truncated,
    )

    return {
        "repo": repo_name,
        "mode": mode,
        "branch": resolved_branch,
        "pr_number": pr_number if mode == "pr_review" else None,
        "total_files": len(files_out),
        "reviewable_files": sum(1 for f in files_out if not f["skipped"]),
        "total_estimated_tokens": total_reviewable_tokens,
        "token_budget": budget,
        "effective_file_budget": file_budget,
        "truncated": truncated,
        "directory_paths": directory_paths,
        "files": files_out,
    }


def fetch_diff(state: ReviewState) -> dict:
    """Fetch PR metadata, filtered/selected diff patches, repo context, and apply token budget."""
    with bind_run_keys(state):
        return _fetch_diff_inner(state)


def _fetch_diff_inner(state: ReviewState) -> dict:
    settings = get_settings()
    gh = _get_github_client()
    errors: list[dict] = []

    selected_list = state.get("selected_files")
    selected_set = set(selected_list) if selected_list is not None else None

    try:
        repo = gh.get_repo(state["repo"])
    except GithubException as exc:
        raise classify_github_exception(exc, "fetch_diff") from exc

    pr = _get_pull_with_hint(repo, state["repo"], state["pr_number"], "fetch_diff")
    try:
        pr_files = list(pr.get_files())
    except GithubException as exc:
        raise classify_github_exception(exc, "fetch_diff") from exc

    diff_files: list[dict] = []
    missing_patch_files: list[str] = []

    for pr_file in pr_files:
        if selected_set is not None and pr_file.filename not in selected_set:
            continue

        if pr_file.patch is None and pr_file.status != "removed":
            missing_patch_files.append(pr_file.filename)
            continue

        if should_skip_file(pr_file.filename, pr_file.status, pr_file.patch):
            continue

        patch = pr_file.patch or ""
        diff_files.append(
            {
                "filename": pr_file.filename,
                "status": pr_file.status,
                "patch": patch,
                "valid_lines": sorted(extract_valid_right_lines(patch)),
            }
        )

    if missing_patch_files:
        preview = ", ".join(missing_patch_files[:5])
        extra = f" (+{len(missing_patch_files) - 5} more)" if len(missing_patch_files) > 5 else ""
        errors.append(
            make_error(
                "MISSING_PATCH_OR_RENAMED_FILE",
                "fetch_diff",
                root_cause=f"Skipped {len(missing_patch_files)} file(s) with file.patch=None: {preview}{extra}.",
            ).model_dump()
        )

    repo_context = _load_repo_context(repo, pr.head.sha, state, settings.max_context_chars)

    budget = state.get("token_budget") or settings.max_pr_token_budget
    batches, budgeted_context, token_estimate, batch_warnings = build_token_batches(
        diff_files, budget, repo_context
    )
    errors.extend(batch_warnings)

    result: dict = {
        "pr_title": pr.title or "",
        "pr_body": (pr.body or "")[:1500],
        "repo_context": budgeted_context,
        "diff_files": diff_files,
        "token_estimate": token_estimate,
        "token_budget": budget,
        "batch_count": len(batches),
        "trimmed_files": [],
        "files_scanned": len(diff_files),
        "files_skipped": len(missing_patch_files),
    }
    if errors:
        result["errors"] = errors
    return result


def fetch_repo_files(state: ReviewState) -> dict:
    """Fetch ALL selected/scoped repository files and plan token-sized batches (never skips selected files)."""
    with bind_run_keys(state):
        return _fetch_repo_files_inner(state)


def _fetch_repo_files_inner(state: ReviewState) -> dict:
    settings = get_settings()
    gh = _get_github_client()
    errors: list[dict] = []

    requested_branch = (state.get("branch") or "").strip()
    target_path = (state.get("target_path") or "").strip("/")
    ignore_globs = state.get("ignore_globs") or []
    selected_list = state.get("selected_files")
    selected_set = set(selected_list) if selected_list is not None else None
    budget = state.get("token_budget") or settings.max_pr_token_budget

    try:
        repo = gh.get_repo(state["repo"])
    except GithubException as exc:
        raise classify_github_exception(exc, "fetch_repo_files") from exc

    branch, branch_sha, tree = _resolve_branch_and_tree(
        repo, state["repo"], requested_branch, "fetch_repo_files"
    )

    selected_blobs: list = []
    skipped_count = 0

    for item in tree.tree:
        if getattr(item, "type", None) != "blob":
            continue
        path = item.path
        if selected_set is not None:
            if path not in selected_set:
                continue
        else:
            if target_path and path != target_path and not path.startswith(f"{target_path}/"):
                continue
            if should_skip_file(path, status="modified", patch="stub"):
                skipped_count += 1
                continue
            if matches_ignore_glob(path, ignore_globs):
                skipped_count += 1
                continue
        selected_blobs.append(item)

    diff_files: list[dict] = []
    for blob in selected_blobs:
        try:
            content_file = repo.get_contents(blob.path, ref=branch_sha)
            if isinstance(content_file, list):
                continue
            decoded = content_file.decoded_content.decode("utf-8", errors="ignore")
        except GithubException as exc:
            if getattr(exc, "status", None) == 404:
                skipped_count += 1
                continue
            raise classify_github_exception(exc, "fetch_repo_files") from exc

        pseudo_patch = _format_file_as_pseudo_diff(decoded)
        if not pseudo_patch:
            skipped_count += 1
            continue

        diff_files.append(
            {
                "filename": blob.path,
                "status": "full",
                "patch": pseudo_patch,
                "valid_lines": sorted(extract_valid_right_lines(pseudo_patch)),
            }
        )

    repo_context = _load_repo_context(repo, branch_sha, state, settings.max_context_chars)

    batches, budgeted_context, token_estimate, batch_warnings = build_token_batches(
        diff_files, budget, repo_context
    )
    errors.extend(batch_warnings)

    scope_label = target_path or "(repo root)"
    result: dict = {
        "pr_title": f"Full Code Review — {branch} ({scope_label})",
        "pr_body": "",
        "repo_context": budgeted_context,
        "diff_files": diff_files,
        "token_estimate": token_estimate,
        "token_budget": budget,
        "batch_count": len(batches),
        "trimmed_files": [],
        "files_scanned": len(diff_files),
        "files_skipped": skipped_count,
    }
    if errors:
        result["errors"] = errors
    return result


def post_review(state: ReviewState) -> dict:
    """Map findings to RIGHT-side diff comments (max 25) and optionally post to GitHub."""
    with bind_run_keys(state):
        return _post_review_inner(state)


def _post_review_inner(state: ReviewState) -> dict:
    settings = get_settings()
    valid_lines_by_file = {
        f["filename"]: set(f.get("valid_lines", []))
        for f in state.get("diff_files", [])
    }

    findings = state.get("final_findings", [])
    inline_comments: list[dict] = []
    inline_findings: list[dict] = []
    summary_only: list[dict] = []
    unmapped_count = 0
    overflow_count = 0

    for finding in findings:
        file_path = finding["file"]
        line_num = finding["line"]
        is_valid_line = line_num in valid_lines_by_file.get(file_path, set())

        if not is_valid_line:
            unmapped_count += 1
            summary_only.append(finding)
        elif len(inline_comments) < settings.max_inline_comments:
            inline_findings.append(finding)
            inline_comments.append(
                {
                    "path": file_path,
                    "line": line_num,
                    "side": "RIGHT",
                    "body": (
                        f"**[{finding['severity'].upper()}] {finding['agent']}**\n"
                        f"{finding['message']}\n\n"
                        f"**Suggestion:** {finding['suggestion']}"
                    ),
                }
            )
        else:
            overflow_count += 1
            summary_only.append(finding)

    errors: list[dict] = []
    if unmapped_count:
        errors.append(
            make_error(
                "INLINE_LINE_UNMAPPED",
                "post_review",
                root_cause=f"{unmapped_count} finding(s) referenced lines outside diff hunks and moved to the summary body.",
            ).model_dump()
        )
    if overflow_count:
        errors.append(
            make_error(
                "COMMENT_CAP_OVERFLOW",
                "post_review",
                root_cause=f"{overflow_count} finding(s) exceeded the {settings.max_inline_comments}-comment cap and moved to the summary body.",
            ).model_dump()
        )

    def _build_body(base_summary: str, extra_findings: list[dict], note: str = "") -> str:
        text = base_summary
        if note:
            text = f"{text}\n\n{note}"
        if extra_findings:
            extra_lines = "\n".join(
                f"- **[{f['severity'].upper()}] `{f['file']}:{f['line']}` ({f['agent']})** — {f['message']} *Suggestion: {f['suggestion']}*"
                for f in extra_findings
            )
            text = f"{text}\n\n### Additional Findings\n{extra_lines}"
        return text

    if state.get("post_to_github", True):
        gh = _get_github_client()
        base_summary = state.get("summary", "Automated multi-agent review complete.")
        event = state.get("decision", "COMMENT")
        downgraded_note = ""
        try:
            pr = gh.get_repo(state["repo"]).get_pull(state["pr_number"])
        except GithubException as exc:
            raise classify_github_exception(exc, "post_review") from exc

        # Retry safely on recoverable GitHub 422 cases (at most 2 fallbacks, never infinite):
        # 1) REQUEST_CHANGES on your own PR -> downgrade to COMMENT
        # 2) Rejected inline comment line/path -> move all inline findings to summary body
        for _attempt in range(3):
            body = _build_body(base_summary, summary_only, downgraded_note)
            try:
                pr.create_review(
                    body=body,
                    event=event,
                    comments=inline_comments,
                )
                break
            except GithubException as exc:
                if getattr(exc, "status", None) != 422:
                    raise classify_github_exception(exc, "post_review") from exc
                data = getattr(exc, "data", None)
                detail = str(data if isinstance(data, dict) else exc).lower()
                if event == "REQUEST_CHANGES" and (
                    "own pull request" in detail or "request changes" in detail
                ):
                    logger.warning("GitHub rejected REQUEST_CHANGES on own PR; retrying as COMMENT.")
                    event = "COMMENT"
                    downgraded_note = (
                        "*(Posted as `COMMENT` because GitHub does not allow "
                        "`REQUEST_CHANGES` on your own pull request.)*"
                    )
                    errors.append(
                        make_error(
                            "REVIEW_EVENT_DOWNGRADED",
                            "post_review",
                        ).model_dump()
                    )
                    continue
                if inline_comments:
                    logger.warning(
                        "GitHub rejected %d inline comment(s) with HTTP 422; falling back to summary-only review.",
                        len(inline_comments),
                    )
                    moved_count = len(inline_comments)
                    summary_only = inline_findings + summary_only
                    inline_findings = []
                    inline_comments = []
                    errors.append(
                        make_error(
                            "INLINE_LINE_UNMAPPED",
                            "post_review",
                            root_cause=(
                                f"GitHub rejected {moved_count} inline comment(s) (HTTP 422); "
                                "all findings were posted in the review summary body instead."
                            ),
                        ).model_dump()
                    )
                    continue
                raise classify_github_exception(exc, "post_review") from exc

    result: dict = {
        "unmapped_findings": summary_only,
        "inline_comment_count": len(inline_comments),
        "summary_only_count": len(summary_only),
    }
    if errors:
        result["errors"] = errors
    return result
