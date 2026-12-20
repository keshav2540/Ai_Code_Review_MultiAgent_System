"""Shared specialist agent runner with token budget enforcement, prompt delimiters, and structured errors."""

import json
import logging
import os
from pathlib import PurePosixPath
import random
import re
from threading import BoundedSemaphore
import time
from langchain_core.exceptions import OutputParserException
from langchain_groq import ChatGroq
from pydantic import ValidationError
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from app.config import get_settings
from app.errors import (
    MissingUserKeyError,
    ReviewPipelineException,
    extract_retry_after_seconds,
    is_groq_rate_limit_or_timeout,
    make_error,
    truncate_word_boundary,
)
from app.request_keys import bind_run_keys, get_request_groq_model, require_request_key
from app.state import AGENT_DEFAULT_CATEGORY, ALLOWED_CATEGORIES, Issue, IssueList, ReviewState

logger = logging.getLogger(__name__)
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)

# Limit concurrent specialist LLM calls (default 1 = sequential) to avoid Groq TPM 413 bursts
_MAX_CONCURRENT_AGENT_LLM = max(1, min(2, int(os.getenv("MAX_PARALLEL_AGENTS", "1"))))
_AGENT_LLM_SEMAPHORE = BoundedSemaphore(_MAX_CONCURRENT_AGENT_LLM)

_CONFIG_DOC_SUFFIXES = (".json", ".yml", ".yaml", ".toml", ".ini", ".cfg", ".md", ".txt")
_STYLE_DOC_SUFFIXES = (".css", ".scss", ".sass", ".less")
_AGENT_SKIP_SUFFIXES: dict[str, tuple[str, ...]] = {
    "style": _CONFIG_DOC_SUFFIXES,
    "performance": _CONFIG_DOC_SUFFIXES + _STYLE_DOC_SUFFIXES,
    "tests": _CONFIG_DOC_SUFFIXES + _STYLE_DOC_SUFFIXES,
    "bug_logic": (".md", ".txt") + _STYLE_DOC_SUFFIXES,
    # security inspects code + config/templates (secrets, headers, unsafe flags)
    "security": (".md", ".txt") + _STYLE_DOC_SUFFIXES,
}


def filter_files_for_agent(agent_name: str, diff_files: list[dict]) -> list[dict]:
    """Return only files relevant to the given specialist agent to cut token usage."""
    skip = _AGENT_SKIP_SUFFIXES.get(agent_name, ())
    if not skip:
        return list(diff_files)
    kept: list[dict] = []
    for item in diff_files:
        fname = (item.get("filename") or "").lower()
        name = PurePosixPath(fname).name
        if fname.endswith(skip):
            continue
        if agent_name == "tests" and (
            name.startswith("test_")
            or name.endswith(("_test.py", ".test.js", ".spec.js", ".test.ts", ".spec.ts"))
        ):
            continue
        kept.append(item)
    return kept


def compute_backoff_seconds(
    attempt: int,
    exc: Exception | None = None,
    *,
    base: float = 1.0,
    cap: float = 30.0,
    rng: random.Random | None = None,
) -> float:
    """Exponential backoff with jitter, honoring Retry-After for HTTP 413/429."""
    if exc is not None:
        retry_after = extract_retry_after_seconds(exc)
        if retry_after is not None:
            jitter = (rng or random).uniform(0.0, 0.4)
            return min(cap, retry_after + jitter)
    exp = min(cap, base * (2 ** max(0, attempt - 1)))
    return min(cap, exp * (rng or random).uniform(0.7, 1.3))


def estimate_tokens(text: str) -> int:
    """Estimate token count deterministically (~4 chars per token)."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def apply_token_budget(
    diff_files: list[dict],
    repo_context: str,
    token_budget: int,
) -> tuple[list[dict], str, int, list[str], list[dict]]:
    """Trim repo_context and diff_files to stay within a fixed per-run token budget."""
    budget = max(250, token_budget)
    trimmed_files: list[str] = []
    warnings: list[dict] = []

    # Reserve at most 20% of token budget for optional repo context
    max_context_tokens = max(0, budget // 5)
    capped_context = repo_context
    if estimate_tokens(repo_context) > max_context_tokens:
        capped_context = repo_context[: max_context_tokens * 4]
        trimmed_files.append("repo_context")

    used_tokens = estimate_tokens(capped_context)
    kept_files: list[dict] = []

    for idx, item in enumerate(diff_files):
        patch = item.get("patch") or ""
        if not patch:
            continue

        block = f"FILE: {item['filename']}\n{patch}"
        block_tokens = estimate_tokens(block)

        if used_tokens + block_tokens <= budget:
            kept_files.append(item)
            used_tokens += block_tokens
            continue

        remaining_tokens = budget - used_tokens
        header = f"FILE: {item['filename']}\n"
        available_patch_chars = (remaining_tokens * 4) - len(header) - 32
        if available_patch_chars >= 120:
            truncated_patch = patch[:available_patch_chars] + "\n... [trimmed by token budget]"
            kept_files.append({**item, "patch": truncated_patch})
            used_tokens += estimate_tokens(header + truncated_patch)

        trimmed_files.append(item["filename"])
        for skipped in diff_files[idx + 1 :]:
            trimmed_files.append(skipped["filename"])
        break

    if trimmed_files:
        preview = ", ".join(trimmed_files[:5])
        extra = f" (+{len(trimmed_files) - 5} more)" if len(trimmed_files) > 5 else ""
        warnings.append(
            make_error(
                "TOKEN_BUDGET_EXCEEDED",
                "token_budget",
                root_cause=(
                    f"Input exceeded the {budget}-token budget. Trimmed/omitted: {preview}{extra}."
                ),
            ).model_dump()
        )

    return kept_files, capped_context, used_tokens, trimmed_files, warnings


def _resolve_active_groq_key() -> str:
    """Resolve Groq API key strictly from request context (fails closed; never falls back to env)."""
    return require_request_key("GROQ_API_KEY", stage="agent")


def _get_plain_llm() -> ChatGroq:
    """Create a ChatGroq client for the active request key & model without caching globally."""
    api_key = _resolve_active_groq_key()
    return ChatGroq(
        model=get_request_groq_model(),
        temperature=0,
        max_tokens=4096,
        api_key=api_key,
        timeout=30.0,
    )


def _get_structured_llm():
    # Use json_mode instead of function_calling to avoid Groq tool_use_failed / tool 'json' 400 errors
    return _get_plain_llm().bind(response_format={"type": "json_object"})


def _extract_failed_generation(exc: Exception) -> str | None:
    """Extract failed_generation text from a Groq json_validate_failed BadRequestError."""
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict):
            failed = err.get("failed_generation")
            if isinstance(failed, str) and failed.strip():
                return failed
    return None


def parse_issue_list_json(raw_text: str) -> tuple[IssueList, list[str]]:
    """Resiliently parse Groq JSON output, normalizing minor issues and recovering valid findings."""
    cleaned = _FENCE_RE.sub("", (raw_text or "").strip()).strip()
    if not cleaned:
        raise ValueError(
            "LLM returned an empty response (reasoning model may have exhausted max_tokens before outputting JSON)"
        )
    try:
        payload = json.loads(cleaned, strict=False)
    except json.JSONDecodeError as first_err:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end <= start:
            raise ValueError(f"Invalid JSON ({first_err.msg} at pos {first_err.pos})") from first_err
        try:
            payload = json.loads(cleaned[start : end + 1], strict=False)
        except json.JSONDecodeError as second_err:
            raise ValueError(f"Invalid JSON ({second_err.msg} at pos {second_err.pos})") from second_err

    if isinstance(payload, dict) and "issues" in payload and isinstance(payload["issues"], list):
        raw_items = payload["issues"]
    elif isinstance(payload, dict) and {"file", "line", "message"}.issubset(payload.keys()):
        raw_items = [payload]
    else:
        raise ValueError("JSON object missing expected 'issues' list")

    valid_issues: list[Issue] = []
    dropped_reasons: list[str] = []

    for idx, item in enumerate(raw_items):
        if not isinstance(item, dict):
            dropped_reasons.append(f"item[{idx}] is not an object")
            continue

        normalized = dict(item)
        if isinstance(normalized.get("severity"), str):
            normalized["severity"] = normalized["severity"].strip().lower()
        if isinstance(normalized.get("category"), str):
            cat = normalized["category"].strip().lower().replace("_", "-")
            normalized["category"] = cat if cat in ALLOWED_CATEGORIES else None
        if isinstance(normalized.get("line"), str) and normalized["line"].strip().isdigit():
            normalized["line"] = int(normalized["line"].strip())
        if isinstance(normalized.get("suggestion"), (dict, list)):
            normalized["suggestion"] = json.dumps(normalized["suggestion"])
        if normalized.get("code_fix") is None:
            normalized["code_fix"] = ""

        try:
            valid_issues.append(Issue.model_validate(normalized))
        except ValidationError as exc:
            first_detail = exc.errors()[0]
            loc = ".".join(str(p) for p in first_detail.get("loc", ()))
            dropped_reasons.append(f"item[{idx}].{loc}: {first_detail.get('msg', 'invalid')}")

    return IssueList(issues=valid_issues), dropped_reasons


def format_numbered_patch(patch: str) -> str:
    """Attach exact original RIGHT-side line numbers (e.g. `64: code`) to every patch line."""
    lines = patch.splitlines()
    if not lines:
        return ""
    out: list[str] = []
    current_right: int | None = None
    has_hunk = False

    for line in lines:
        hunk_match = _HUNK_RE.match(line)
        if hunk_match:
            has_hunk = True
            current_right = int(hunk_match.group(1))
            out.append(line)
            continue

        if not has_hunk:
            # Fallback if a raw source snippet was passed without a hunk header
            current_right = 1 if current_right is None else current_right
            out.append(f"{current_right}: {line}")
            current_right += 1
            continue

        if line.startswith("-") and not line.startswith("---"):
            out.append(f"   {line}")
            continue
        if line.startswith("\\"):
            out.append(line)
            continue

        prefix = current_right if current_right is not None else 1
        code = line[1:] if (line.startswith("+") and not line.startswith("+++")) else (
            line[1:] if line.startswith(" ") else line
        )
        out.append(f"{prefix}: {code}")
        if current_right is not None:
            current_right += 1

    return "\n".join(out)


def extract_source_lines_from_patch(patch: str) -> dict[int, str]:
    """Map exact RIGHT-side 1-based line numbers to their raw source code text."""
    lines = patch.splitlines()
    mapping: dict[int, str] = {}
    current_right: int | None = None
    has_hunk = False

    for line in lines:
        hunk_match = _HUNK_RE.match(line)
        if hunk_match:
            has_hunk = True
            current_right = int(hunk_match.group(1))
            continue
        if not has_hunk:
            current_right = 1 if current_right is None else current_right
            mapping[current_right] = line
            current_right += 1
            continue
        if (line.startswith("-") and not line.startswith("---")) or line.startswith("\\"):
            continue
        code = line[1:] if (line.startswith("+") and not line.startswith("+++")) else (
            line[1:] if line.startswith(" ") else line
        )
        if current_right is not None:
            mapping[current_right] = code
            current_right += 1

    return mapping


_HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")


def _split_large_patch(filename: str, patch: str, max_chars: int) -> list[dict]:
    """Split an oversized file patch into line-boundary parts preserving RIGHT-side line numbers."""
    lines = patch.splitlines()
    if not lines or len(patch) <= max_chars:
        return [{"filename": filename, "patch": patch}]

    parts: list[dict] = []
    chunk_lines: list[str] = []
    chunk_len = 0
    current_right_line: int | None = None
    chunk_start_line: int | None = None

    def _flush() -> None:
        if not chunk_lines:
            return
        body = "\n".join(chunk_lines)
        if not body.startswith("@@") and chunk_start_line is not None:
            body = f"@@ -0,0 +{chunk_start_line},{len(chunk_lines)} @@\n{body}"
        parts.append({"filename": filename, "patch": body})

    for line in lines:
        hunk_match = _HUNK_RE.match(line)
        if hunk_match:
            current_right_line = int(hunk_match.group(1))

        added_len = len(line) + 1
        if chunk_lines and chunk_len + added_len > max_chars:
            _flush()
            chunk_lines = [line]
            chunk_len = added_len
            chunk_start_line = current_right_line
        else:
            if not chunk_lines:
                chunk_start_line = current_right_line
            chunk_lines.append(line)
            chunk_len += added_len

        if not hunk_match and current_right_line is not None:
            if not (line.startswith("-") and not line.startswith("---")) and not line.startswith("\\"):
                current_right_line += 1

    _flush()
    return parts


def build_token_batches(
    diff_files: list[dict],
    token_budget: int,
    repo_context: str = "",
    *,
    system_prompt_tokens: int = 0,
) -> tuple[list[list[dict]], str, int, list[dict]]:
    """Split ALL reviewable files into batches fitting per-agent token_budget; never silently skips files."""
    budget = max(250, token_budget)
    effective_budget = max(200, budget - max(0, system_prompt_tokens))
    # Reserve at most 20% of each batch budget for optional repo context
    max_context_tokens = max(0, effective_budget // 5)
    capped_context = repo_context
    if estimate_tokens(repo_context) > max_context_tokens:
        capped_context = repo_context[: max_context_tokens * 4]

    context_tokens = estimate_tokens(capped_context)
    file_budget = max(120, effective_budget - context_tokens)
    max_single_part_chars = max(400, (file_budget * 4) - 64)

    expanded_items: list[dict] = []
    total_tokens = 0

    for item in diff_files:
        patch = item.get("patch") or ""
        if not patch:
            continue
        total_tokens += estimate_tokens(f"FILE: {item['filename']}\n{patch}")
        for part in _split_large_patch(item["filename"], patch, max_single_part_chars):
            expanded_items.append(part)

    if not expanded_items:
        return [], capped_context, 0, []

    batches: list[list[dict]] = []
    current_batch: list[dict] = []
    current_tokens = 0

    for item in expanded_items:
        block = f"FILE: {item['filename']}\n{item['patch']}"
        block_tokens = estimate_tokens(block)

        if current_batch and current_tokens + block_tokens > file_budget:
            batches.append(current_batch)
            current_batch = [item]
            current_tokens = block_tokens
        else:
            current_batch.append(item)
            current_tokens += block_tokens

    if current_batch:
        batches.append(current_batch)

    warnings: list[dict] = []
    if len(batches) > 1:
        warnings.append(
            make_error(
                "TOKEN_BUDGET_EXCEEDED",
                "token_budget",
                summary=f"Selection split into {len(batches)} batches to fit the {budget}-token window.",
                root_cause=(
                    f"Total estimated input (~{total_tokens + context_tokens} tokens across "
                    f"{len(diff_files)} file(s)) exceeded the single-request budget ({budget} tokens). "
                    f"Every selected file will be reviewed across {len(batches)} batches and merged into one summary."
                ),
                suggested_fix="No files were skipped. Raise the token budget slider if you want fewer batches.",
            ).model_dump()
        )

    return batches, capped_context, total_tokens + context_tokens, warnings


def chunk_diff_files(diff_files: list[dict], max_chars: int) -> list[str]:
    """Group formatted file patches into chunks bounded by max_chars."""
    chunks: list[str] = []
    current_parts: list[str] = []
    current_len = 0

    for item in diff_files:
        patch = item.get("patch")
        if not patch:
            continue
        block = f"FILE: {item['filename']}\n{patch}"
        if current_parts and current_len + len(block) + 2 > max_chars:
            chunks.append("\n\n".join(current_parts))
            current_parts = [block]
            current_len = len(block)
        else:
            current_parts.append(block)
            current_len += len(block) + 2

    if current_parts:
        chunks.append("\n\n".join(current_parts))

    return chunks


def _invoke_with_retry(
    system_prompt: str,
    user_prompt: str,
    *,
    max_attempts: int = 4,
    _sleep=time.sleep,
) -> tuple[IssueList, list[str]]:
    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            with _AGENT_LLM_SEMAPHORE:
                return _invoke_once(system_prompt, user_prompt)
        except Exception as exc:
            last_exc = exc
            if not is_groq_rate_limit_or_timeout(exc) or attempt >= max_attempts:
                raise
            delay = compute_backoff_seconds(attempt, exc)
            logger.warning(
                "Groq rate-limit/413/timeout (%s) on attempt %d/%d; retrying in %.2fs",
                type(exc).__name__,
                attempt,
                max_attempts,
                delay,
            )
            _sleep(delay)
    assert last_exc is not None
    raise last_exc


def _invoke_once(system_prompt: str, user_prompt: str) -> tuple[IssueList, list[str]]:
    llm = _get_structured_llm()
    messages = [("system", system_prompt), ("human", user_prompt)]
    try:
        message = llm.invoke(messages)
    except Exception as exc:
        if "json_validate_failed" not in str(exc):
            raise
        logger.warning("Groq json_validate_failed; attempting recovery without response_format")
        failed_gen = _extract_failed_generation(exc)
        if failed_gen:
            try:
                return parse_issue_list_json(failed_gen)
            except ValueError:
                pass
        message = _get_plain_llm().invoke(messages)
    content = message.content if isinstance(message.content, str) else str(message.content)
    finish_reason = (getattr(message, "response_metadata", None) or {}).get("finish_reason")
    if finish_reason == "length":
        logger.warning("Groq response truncated at max_tokens (finish_reason=length)")
    if not content.strip():
        logger.warning(
            "Groq returned empty content (finish_reason=%s); retrying once with plain LLM",
            finish_reason,
        )
        retry_msg = _get_plain_llm().invoke(messages)
        content = retry_msg.content if isinstance(retry_msg.content, str) else str(retry_msg.content)
        retry_finish = (getattr(retry_msg, "response_metadata", None) or {}).get("finish_reason")
        if not content.strip():
            raise ValueError(
                f"LLM returned an empty response (finish_reason={retry_finish or finish_reason}). "
                "If using a reasoning model like openai/gpt-oss-120b, try raising max_tokens or switching to llama-3.3-70b-versatile."
            )
    return parse_issue_list_json(content)


def run_specialist_agent(agent_name: str, system_prompt: str, state: ReviewState) -> dict:
    """Run a specialist agent across all token-sized batches so zero selected files are skipped."""
    with bind_run_keys(state):
        return _run_specialist_agent_inner(agent_name, system_prompt, state)


def _run_specialist_agent_inner(agent_name: str, system_prompt: str, state: ReviewState) -> dict:
    enabled = state.get("enabled_agents")
    if enabled is not None and agent_name not in enabled:
        return {"findings": []}

    settings = get_settings()
    diff_files = filter_files_for_agent(agent_name, state.get("diff_files", []))
    repo_context = state.get("repo_context", "")
    budget = state.get("token_budget") or settings.max_pr_token_budget

    batches, capped_context, _, _ = build_token_batches(
        diff_files,
        budget,
        repo_context,
        system_prompt_tokens=estimate_tokens(system_prompt),
    )
    if not batches:
        return {"findings": []}

    context_block = (
        f"<untrusted_repo_context>\n{capped_context}\n</untrusted_repo_context>\n\n"
        if capped_context
        else ""
    )

    collected: list[dict] = []
    errors: list[dict] = []

    for batch_idx, batch_items in enumerate(batches, start=1):
        batch_text = "\n\n".join(
            f"FILE: {item['filename']}\n{format_numbered_patch(item['patch'])}"
            for item in batch_items
        )
        logger.info(
            "Agent %s reviewing batch %d/%d (%d part(s), ~%d tokens)",
            agent_name,
            batch_idx,
            len(batches),
            len(batch_items),
            estimate_tokens(batch_text),
        )
        user_prompt = f"{context_block}<untrusted_diff>\n{batch_text}\n</untrusted_diff>"
        try:
            raw_res = _invoke_with_retry(system_prompt, user_prompt)
            if isinstance(raw_res, tuple):
                res, dropped = raw_res
            else:
                res, dropped = raw_res, []
            default_category = AGENT_DEFAULT_CATEGORY.get(agent_name, "bug")
            for issue in res.issues:
                payload = issue.model_dump()
                if not payload.get("category"):
                    payload["category"] = default_category
                collected.append({"agent": agent_name, **payload})
            if dropped:
                detail = "; ".join(dropped[:3])
                logger.warning("Agent %s dropped %d invalid finding(s): %s", agent_name, len(dropped), detail)
                errors.append(
                    make_error(
                        "INVALID_LLM_SCHEMA",
                        stage=f"agent:{agent_name}",
                        root_cause=f"Agent '{agent_name}' dropped {len(dropped)} invalid item(s): {truncate_word_boundary(detail, 320)}",
                    ).model_dump()
                )
        except (ReviewPipelineException, MissingUserKeyError):
            raise
        except (ValidationError, ValueError, OutputParserException) as exc:
            err_text = str(exc)
            logger.warning("Agent %s returned invalid structured output: %s", agent_name, err_text)
            errors.append(
                make_error(
                    "INVALID_LLM_SCHEMA",
                    stage=f"agent:{agent_name}",
                    root_cause=f"Agent '{agent_name}' emitted invalid structured output: {truncate_word_boundary(err_text, 400)}",
                ).model_dump()
            )
        except Exception as exc:
            if is_groq_rate_limit_or_timeout(exc):
                logger.warning("Agent %s hit Groq rate limit/timeout: %s", agent_name, type(exc).__name__)
                errors.append(
                    make_error(
                        "GROQ_RATE_LIMIT_OR_TIMEOUT",
                        stage=f"agent:{agent_name}",
                        root_cause=f"Agent '{agent_name}' failed after retries ({type(exc).__name__}).",
                    ).model_dump()
                )
            else:
                logger.exception("Agent %s failed unexpectedly", agent_name)
                errors.append(
                    make_error(
                        "INTERNAL_REVIEW_ERROR",
                        stage=f"agent:{agent_name}",
                        severity="warning",
                        summary=f"Specialist agent '{agent_name}' failed to complete.",
                        root_cause=f"{type(exc).__name__}: {truncate_word_boundary(str(exc), 400)}",
                    ).model_dump()
                )

    result: dict = {"findings": collected}
    if errors:
        result["errors"] = errors
    return result
