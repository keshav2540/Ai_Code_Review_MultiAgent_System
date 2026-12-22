"""Shared specialist agent runner with token budget enforcement, prompt delimiters, and structured errors."""

from contextlib import contextmanager
from contextvars import ContextVar
import json
import logging
import math
import os
from pathlib import PurePosixPath
import random
import re
from threading import BoundedSemaphore
import time
from langchain_core.exceptions import OutputParserException
from langchain_groq import ChatGroq
from pydantic import ValidationError

from app.config import get_model_for_agent, get_settings
from app.errors import (
    MissingUserKeyError,
    ReviewPipelineException,
    extract_retry_after_seconds,
    is_groq_rate_limit_or_timeout,
    is_http_413,
    make_error,
    truncate_word_boundary,
)
from app.request_keys import bind_run_keys, get_request_groq_model, require_request_key
from app.state import (
    AGENT_ALLOWED_CATEGORIES,
    AGENT_DEFAULT_CATEGORY,
    ALLOWED_CATEGORIES,
    Issue,
    IssueList,
    ReviewState,
)
from app.token_limiter import extract_usage_tokens, get_file_review_cache, get_token_limiter

logger = logging.getLogger(__name__)
_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)
_FENCED_BLOCK_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_LINE_INT_RE = re.compile(r"\d+")
_STRICT_JSON_ARRAY_HINT = (
    "\nReturn ONLY a JSON array of objects with keys: "
    '[{"file": "<path>", "line": 1, "severity": "critical|high|medium|low", '
    '"message": "<issue>", "suggestion": "<fix>"}]. No prose, no markdown fences.'
)
_MAX_RETRY_OUTPUT_TOKENS = 8000

# Limit concurrent specialist LLM calls (default 1 = sequential) to avoid Groq TPM 413 bursts
_MAX_CONCURRENT_AGENT_LLM = max(1, min(2, int(os.getenv("MAX_PARALLEL_AGENTS", "1"))))
_AGENT_LLM_SEMAPHORE = BoundedSemaphore(_MAX_CONCURRENT_AGENT_LLM)

_CONFIG_DOC_SUFFIXES = (".json", ".yml", ".yaml", ".toml", ".ini", ".cfg", ".md", ".txt")
_STYLE_DOC_SUFFIXES = (".css", ".scss", ".sass", ".less")
_JS_CODE_SUFFIXES = (".js", ".mjs", ".cjs", ".jsx", ".ts", ".tsx")
_CORE_CODE_SUFFIXES = _JS_CODE_SUFFIXES + (".py", ".go", ".java", ".rb", ".php")
_CONFIG_FILE_SUFFIXES = (".json", ".yml", ".yaml", ".toml", ".ini", ".cfg")
_TEMPLATE_SUFFIXES = (".ejs", ".html", ".htm")
_AGENT_SKIP_SUFFIXES: dict[str, tuple[str, ...]] = {
    "style": _CONFIG_DOC_SUFFIXES,
    "performance": _CONFIG_DOC_SUFFIXES + _STYLE_DOC_SUFFIXES,
    "tests": _CONFIG_DOC_SUFFIXES + _STYLE_DOC_SUFFIXES,
    "bug_logic": (".md", ".txt") + _STYLE_DOC_SUFFIXES,
    # security inspects code + config/templates (secrets, headers, unsafe flags)
    "security": (".md", ".txt") + _STYLE_DOC_SUFFIXES,
}


_DATA_CONFIG_HINTS = ("config", "setting", "auth", "secret", "key", "env", "policy", "permission", "cred", "role")
_CONTROLLER_OR_MODEL_HINTS = ("/controllers/", "/models/", "controller.", "model.")
_DB_OR_UTIL_HINTS = ("/utils/", "/db/", "database", "schema", "migration")
_FORM_TEMPLATE_HINTS = ("edit", "form", "login", "register", "signup", "auth", "admin", "add-", "favourite")


def _is_data_json(path_lower: str) -> bool:
    parts = PurePosixPath(path_lower).parts
    return path_lower.endswith(".json") and ("data" in parts[:-1])


def _is_controller_or_model(path_lower: str) -> bool:
    wrapped = f"/{path_lower.lstrip('/')}"
    name = PurePosixPath(path_lower).name
    return any(tok in wrapped for tok in _CONTROLLER_OR_MODEL_HINTS) or (
        "controller" in name or "model" in name
    )


def _is_db_or_schema_file(path_lower: str) -> bool:
    if path_lower.endswith(".sql"):
        return True
    wrapped = f"/{path_lower.lstrip('/')}"
    return any(tok in wrapped for tok in _DB_OR_UTIL_HINTS)


def _is_form_or_edit_template(path_lower: str, patch: str) -> bool:
    if not path_lower.endswith(_TEMPLATE_SUFFIXES):
        return False
    if any(tok in path_lower for tok in _FORM_TEMPLATE_HINTS):
        return True
    return "<form" in (patch or "").lower()


def _looks_like_security_config_json(path_lower: str, patch: str) -> bool:
    haystack = f"{path_lower}\n{(patch or '')[:500]}".lower()
    return any(tok in haystack for tok in _DATA_CONFIG_HINTS)


def _sample_data_json_item(item: dict, max_chars: int = 1200) -> dict:
    """Return a copy of a data/*.json item truncated to a compact sample for LLM context."""
    patch = item.get("patch") or ""
    if len(patch) <= max_chars:
        return item
    truncated = patch[:max_chars].rstrip() + "\n+... [sample truncated]"
    return {**item, "patch": truncated}


def filter_files_for_agent(agent_name: str, diff_files: list[dict]) -> list[dict]:
    """Per-agent file routing (Task 7) — stops sending all files to all agents.

    - security: JS/code + forms/edit templates + config
    - bug_logic: JS/code + EJS/templates + config + data/*.json samples
    - performance & tests: controllers and models only (fallback to code files if none exist)
    - style: EJS + JS (and code files)
    - data_flow: controllers, models, DB schema/utils, and data/*.json samples
    """
    if not diff_files:
        return []

    if agent_name in ("performance", "tests"):
        has_mvc = any(
            _is_controller_or_model((it.get("filename") or "").replace("\\", "/").lower())
            and (it.get("filename") or "").lower().endswith(_CORE_CODE_SUFFIXES)
            for it in diff_files
        )
        kept: list[dict] = []
        for item in diff_files:
            fname = (item.get("filename") or "").replace("\\", "/").lower()
            name = PurePosixPath(fname).name
            if not fname.endswith(_CORE_CODE_SUFFIXES):
                continue
            if agent_name == "tests" and (
                name.startswith("test_")
                or name.endswith(("_test.py", ".test.js", ".spec.js", ".test.ts", ".spec.ts"))
            ):
                continue
            if has_mvc and not _is_controller_or_model(fname):
                continue
            kept.append(item)
        return kept

    if agent_name == "data_flow":
        kept = []
        for item in diff_files:
            fname = (item.get("filename") or "").replace("\\", "/").lower()
            if _is_data_json(fname):
                kept.append(_sample_data_json_item(item))
                continue
            if _is_controller_or_model(fname) or _is_db_or_schema_file(fname):
                kept.append(item)
                continue
            if fname.endswith(_TEMPLATE_SUFFIXES) and any(
                tok in fname for tok in ("favourite", "detail", "edit", "list")
            ):
                kept.append(item)
        return kept

    if agent_name == "security":
        kept = []
        for item in diff_files:
            fname = (item.get("filename") or "").replace("\\", "/").lower()
            patch = item.get("patch") or ""
            if _is_data_json(fname):
                if _looks_like_security_config_json(fname, patch):
                    kept.append(_sample_data_json_item(item))
                continue
            if fname.endswith(_CORE_CODE_SUFFIXES) or fname.endswith(_CONFIG_FILE_SUFFIXES) or fname.endswith(".env.example"):
                kept.append(item)
                continue
            if _is_form_or_edit_template(fname, patch):
                kept.append(item)
        return kept

    if agent_name == "bug_logic":
        kept = []
        for item in diff_files:
            fname = (item.get("filename") or "").replace("\\", "/").lower()
            if _is_data_json(fname):
                kept.append(_sample_data_json_item(item))
                continue
            if fname.endswith(_CORE_CODE_SUFFIXES) or fname.endswith(_TEMPLATE_SUFFIXES) or fname.endswith(_CONFIG_FILE_SUFFIXES):
                kept.append(item)
        return kept

    if agent_name == "style":
        kept = []
        for item in diff_files:
            fname = (item.get("filename") or "").replace("\\", "/").lower()
            if fname.endswith(_CORE_CODE_SUFFIXES) or fname.endswith(_TEMPLATE_SUFFIXES):
                kept.append(item)
        return kept

    skip = _AGENT_SKIP_SUFFIXES.get(agent_name, ())
    kept = []
    for item in diff_files:
        fname = (item.get("filename") or "").replace("\\", "/").lower()
        if _is_data_json(fname):
            continue
        if skip and fname.endswith(skip):
            continue
        kept.append(item)
    return kept


def strip_comments_and_blank_lines(numbered_patch: str, filename: str = "") -> str:
    """Strip comment-only lines and collapse blank lines while preserving exact line numbers."""
    if not numbered_patch:
        return ""
    lower = (filename or "").lower()
    is_py_or_cfg = lower.endswith((".py", ".yml", ".yaml", ".toml", ".ini", ".env", ".sh"))
    is_ejs_or_html = lower.endswith((".ejs", ".html", ".htm", ".xml"))
    in_block_comment = False
    out: list[str] = []
    prev_blank = False

    for line in numbered_patch.splitlines():
        if line.startswith("@@"):
            out.append(line)
            prev_blank = False
            continue
        # Handle numbered lines: "<lineno>: <code>"
        sep = line.find(": ")
        if sep != -1 and line[:sep].strip().isdigit():
            prefix = line[: sep + 2]
            code = line[sep + 2 :]
        elif line.endswith(":") and line[:-1].strip().isdigit():
            prefix = line
            code = ""
        else:
            prefix = ""
            code = line

        stripped = code.strip()
        if not stripped:
            if not prev_blank:
                out.append(f"{prefix}".rstrip())
                prev_blank = True
            continue

        if in_block_comment:
            if "*/" in stripped:
                in_block_comment = False
            continue

        if stripped.startswith("/*"):
            if "*/" not in stripped:
                in_block_comment = True
            continue
        if not is_py_or_cfg and stripped.startswith("//"):
            continue
        if is_py_or_cfg and stripped.startswith("#") and not stripped.startswith("#!"):
            continue
        if is_ejs_or_html and (
            (stripped.startswith("<!--") and stripped.endswith("-->"))
            or (stripped.startswith("<%#") and stripped.endswith("%>"))
        ):
            continue

        out.append(line)
        prev_blank = False

    return "\n".join(out)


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


_TIKTOKEN_ENC = None
_TIKTOKEN_CHECKED = False


def _get_tiktoken_encoder():
    global _TIKTOKEN_ENC, _TIKTOKEN_CHECKED
    if not _TIKTOKEN_CHECKED:
        _TIKTOKEN_CHECKED = True
        try:
            import tiktoken  # type: ignore[import-not-found]

            _TIKTOKEN_ENC = tiktoken.get_encoding("cl100k_base")
        except Exception:
            _TIKTOKEN_ENC = None
    return _TIKTOKEN_ENC


def estimate_tokens(text: str, *, include_output_tokens: int = 0) -> int:
    """Estimate tokens using tiktoken if available else len//4, with a +20% safety margin."""
    if not text:
        return max(0, int(include_output_tokens))
    enc = _get_tiktoken_encoder()
    if enc is not None:
        base = len(enc.encode(text))
    else:
        base = max(1, len(text) // 4)
    return math.ceil(base * 1.2) + max(0, int(include_output_tokens))


def _resolve_active_groq_key() -> str:
    """Resolve Groq API key strictly from request context (fails closed; never falls back to env)."""
    return require_request_key("GROQ_API_KEY", stage="agent")


# Optional per-call model override & router context (keeps _invoke_with_retry 2-arg signature intact for tests)
_ACTIVE_CALL_MODEL: ContextVar[str | None] = ContextVar("active_call_model", default=None)
_ACTIVE_ROUTER_CTX: ContextVar[dict | None] = ContextVar("active_router_ctx", default=None)


@contextmanager
def use_call_model(model: str | None):
    """Bind a per-agent/per-group Groq model for the duration of one call."""
    token = _ACTIVE_CALL_MODEL.set(model)
    try:
        yield
    finally:
        try:
            _ACTIVE_CALL_MODEL.reset(token)
        except ValueError:
            _ACTIVE_CALL_MODEL.set(None)


@contextmanager
def use_router_context(
    *,
    agent_name: str,
    key_pool,
    start_key_index: int | None = None,
    owner_user_id: str | None = None,
    override_model: str | None = None,
):
    """Bind KeyPool + round-robin start key for LLMRouter inside one agent execution."""
    token = _ACTIVE_ROUTER_CTX.set(
        {
            "agent_name": agent_name,
            "key_pool": key_pool,
            "start_key_index": start_key_index,
            "owner_user_id": owner_user_id,
            "override_model": override_model,
        }
    )
    try:
        yield
    finally:
        try:
            _ACTIVE_ROUTER_CTX.reset(token)
        except ValueError:
            _ACTIVE_ROUTER_CTX.set(None)


def _active_model() -> str:
    return _ACTIVE_CALL_MODEL.get() or get_request_groq_model()


def _get_plain_llm() -> ChatGroq:
    """Create a ChatGroq client for the active request key & model without caching globally."""
    settings = get_settings()
    api_key = _resolve_active_groq_key()
    return ChatGroq(
        model=_active_model(),
        temperature=0,
        max_tokens=settings.max_output_tokens,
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


def _extract_json_payload(raw_text: str):
    """Strip code fences and extract the first valid JSON object or array from raw LLM text."""
    text = (raw_text or "").strip()
    if not text:
        raise ValueError(
            "LLM returned an empty response (reasoning model may have exhausted max_tokens before outputting JSON)"
        )

    candidates: list[str] = []
    fenced = _FENCED_BLOCK_RE.findall(text)
    if fenced:
        candidates.extend(block.strip() for block in fenced if block.strip())
    stripped = _FENCE_RE.sub("", text).strip()
    if stripped:
        candidates.append(stripped)

    first_err: json.JSONDecodeError | None = None
    for cand in candidates:
        try:
            return json.loads(cand, strict=False)
        except json.JSONDecodeError as exc:
            first_err = first_err or exc

        # Try extracting JSON array or object span inside surrounding prose
        obj_start = cand.find("{")
        arr_start = cand.find("[")
        spans: list[tuple[int, int]] = []
        if arr_start != -1 and (obj_start == -1 or arr_start < obj_start):
            arr_end = cand.rfind("]")
            if arr_end > arr_start:
                spans.append((arr_start, arr_end))
        if obj_start != -1:
            obj_end = cand.rfind("}")
            if obj_end > obj_start:
                spans.append((obj_start, obj_end))
        if arr_start != -1 and obj_start != -1 and arr_start > obj_start:
            arr_end = cand.rfind("]")
            if arr_end > arr_start:
                spans.append((arr_start, arr_end))
        for start, end in spans:
            try:
                return json.loads(cand[start : end + 1], strict=False)
            except json.JSONDecodeError as exc:
                first_err = first_err or exc

    if first_err is not None:
        raise ValueError(f"Invalid JSON ({first_err.msg} at pos {first_err.pos})") from first_err
    raise ValueError("Invalid JSON: no JSON object or array found")


def _flatten_raw_items(items: list) -> list:
    """Recursively flatten nested lists and parse JSON-encoded string items."""
    out: list = []
    for entry in items:
        if isinstance(entry, list):
            out.extend(_flatten_raw_items(entry))
        elif isinstance(entry, str):
            text = entry.strip()
            if text.startswith("{") or text.startswith("["):
                try:
                    parsed = json.loads(text, strict=False)
                except json.JSONDecodeError:
                    out.append(entry)
                    continue
                if isinstance(parsed, list):
                    out.extend(_flatten_raw_items(parsed))
                else:
                    out.append(parsed)
            else:
                out.append(entry)
        else:
            out.append(entry)
    return out


def _coerce_line_int(value: object) -> object:
    """Coerce line numbers like '3', 'L3', '3-5', or 3.0 to int."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        cleaned = value.strip()
        if cleaned.isdigit():
            return int(cleaned)
        if re.match(r"^[Ll#:]?\s*\d+(?:\s*[-–:]\s*\d+)?$", cleaned):
            m = _LINE_INT_RE.search(cleaned)
            if m:
                return int(m.group(0))
    return value


def _normalize_severity_value(value: object) -> object:
    if isinstance(value, str):
        return value.strip().lower()
    return value


def parse_issue_list_json(raw_text: str) -> tuple[IssueList, list[str]]:
    """Tolerantly parse Groq JSON output: fences, arrays, {findings|issues}, JSON-in-string, nested lists."""
    payload = _extract_json_payload(raw_text)

    if isinstance(payload, list):
        raw_items = payload
    elif isinstance(payload, dict) and isinstance(payload.get("issues"), list):
        raw_items = payload["issues"]
    elif isinstance(payload, dict) and isinstance(payload.get("findings"), list):
        raw_items = payload["findings"]
    elif isinstance(payload, dict) and {"file", "line", "message"}.issubset(payload.keys()):
        raw_items = [payload]
    elif isinstance(payload, dict):
        # Fallback: accept first list value if it looks like a list of finding objects/strings
        list_vals = [v for v in payload.values() if isinstance(v, list)]
        if len(list_vals) == 1:
            raw_items = list_vals[0]
        else:
            raise ValueError("JSON object missing expected 'issues' or 'findings' list")
    else:
        raise ValueError("JSON output is neither an array nor an object")

    raw_items = _flatten_raw_items(raw_items)
    valid_issues: list[Issue] = []
    dropped_reasons: list[str] = []

    for idx, item in enumerate(raw_items):
        if not isinstance(item, dict):
            reason = f"item[{idx}] is not an object (got {type(item).__name__})"
            dropped_reasons.append(reason)
            logger.warning("Dropping malformed LLM finding: %s", reason)
            continue

        normalized = dict(item)
        # Required keys check: file, line, severity, message
        if "message" not in normalized and isinstance(normalized.get("description"), str):
            normalized["message"] = normalized["description"]
        if "message" not in normalized and isinstance(normalized.get("title"), str):
            normalized["message"] = normalized["title"]
        missing = [k for k in ("file", "line", "severity", "message") if k not in normalized or normalized.get(k) in (None, "")]
        if missing:
            reason = f"item[{idx}] missing required key(s): {', '.join(missing)}"
            dropped_reasons.append(reason)
            logger.warning("Dropping malformed LLM finding: %s", reason)
            continue

        normalized["severity"] = _normalize_severity_value(normalized.get("severity"))
        if isinstance(normalized.get("category"), str):
            cat = normalized["category"].strip().lower().replace("_", "-")
            normalized["category"] = cat if cat in ALLOWED_CATEGORIES else None
        elif normalized.get("category") is not None:
            normalized["category"] = None

        normalized["line"] = _coerce_line_int(normalized.get("line"))
        if isinstance(normalized["line"], bool) or not isinstance(normalized["line"], int) or normalized["line"] < 1:
            reason = f"item[{idx}].line: invalid line number {normalized.get('line')!r}"
            dropped_reasons.append(reason)
            logger.warning("Dropping malformed LLM finding: %s", reason)
            continue

        if "suggestion" not in normalized or normalized.get("suggestion") is None:
            normalized["suggestion"] = normalized.get("recommendation") or ""
        elif isinstance(normalized.get("suggestion"), (dict, list)):
            normalized["suggestion"] = json.dumps(normalized["suggestion"])
        if normalized.get("code_fix") is None:
            normalized["code_fix"] = ""
        for opt_key in ("title", "description", "evidence", "impact", "recommendation"):
            if normalized.get(opt_key) is None:
                normalized[opt_key] = ""
            elif not isinstance(normalized.get(opt_key), str):
                normalized[opt_key] = str(normalized[opt_key])

        try:
            valid_issues.append(Issue.model_validate(normalized))
        except ValidationError as exc:
            first_detail = exc.errors()[0]
            loc = ".".join(str(p) for p in first_detail.get("loc", ()))
            reason = f"item[{idx}].{loc}: {first_detail.get('msg', 'invalid')}"
            dropped_reasons.append(reason)
            logger.warning("Dropping malformed LLM finding: %s", reason)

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


def _split_file_by_functions_or_blocks(filename: str, patch: str, max_chars: int) -> list[dict]:
    """Chunk an oversized single file by function/block boundaries (fallback to line split)."""
    if not patch or len(patch) <= max_chars:
        return [{"filename": filename, "patch": patch}]
    try:
        from app.agents.quality import extract_functions

        line_map = extract_source_lines_from_patch(patch)
        funcs = extract_functions(filename, line_map)
    except Exception:
        funcs = []
    if not funcs:
        return _split_large_patch(filename, patch, max_chars)

    # Group consecutive functions into chunks respecting max_chars; split huge single functions safely
    parts: list[dict] = []
    covered_lines: set[int] = set()
    block_lines: list[str] = []
    block_start: int | None = None
    block_len = 0

    def _flush() -> None:
        nonlocal block_lines, block_start, block_len
        if not block_lines:
            return
        start = block_start or 1
        header = f"@@ -0,0 +{start},{len(block_lines)} @@\n"
        body = header + "\n".join(f"+{ln}" for ln in block_lines)
        if len(body) > max_chars:
            parts.extend(_split_large_patch(filename, body, max_chars))
        else:
            parts.append({"filename": filename, "patch": body})
        block_lines = []
        block_start = None
        block_len = 0

    for fn in funcs:
        start, end = fn["start_line"], fn["end_line"]
        fn_code = [line_map[n] for n in range(start, end + 1) if n in line_map]
        if not fn_code:
            continue
        covered_lines.update(range(start, end + 1))
        fn_len = sum(len(x) + 2 for x in fn_code)
        if block_lines and block_len + fn_len > max_chars:
            _flush()
        if block_start is None:
            block_start = start
        block_lines.extend(fn_code)
        block_len += fn_len
    _flush()

    # Include any top-level lines outside extracted functions so nothing is silently dropped
    leftover = sorted(n for n in line_map if n not in covered_lines)
    if leftover:
        top_body = "\n".join(f"+{line_map[n]}" for n in leftover)
        top_patch = f"@@ -0,0 +{leftover[0]},{len(leftover)} @@\n{top_body}"
        parts.extend(_split_large_patch(filename, top_patch, max_chars))

    return parts or _split_large_patch(filename, patch, max_chars)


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
        capped_context = repo_context[: max_context_tokens * 3]

    context_tokens = estimate_tokens(capped_context)
    file_budget = max(120, effective_budget - context_tokens)
    # Approximate char ceiling accounting for the +20% token margin
    max_single_part_chars = max(320, int(file_budget * 3.2) - 64)

    expanded_items: list[dict] = []
    total_tokens = 0

    for item in diff_files:
        patch = item.get("patch") or ""
        if not patch:
            continue
        total_tokens += estimate_tokens(f"FILE: {item['filename']}\n{patch}")
        for part in _split_file_by_functions_or_blocks(item["filename"], patch, max_single_part_chars):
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


def _invoke_with_retry(
    system_prompt: str,
    user_prompt: str,
    *,
    max_attempts: int = 4,
    _sleep=time.sleep,
) -> tuple[IssueList, list[str]]:
    """Route through shared LLMRouter when KeyPool context is active; else retry 429/timeout. Never sleeps on 413."""
    router_ctx = _ACTIVE_ROUTER_CTX.get()
    if router_ctx is not None and router_ctx.get("key_pool") is not None:
        return _invoke_via_router(system_prompt, user_prompt, router_ctx)

    last_exc: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            with _AGENT_LLM_SEMAPHORE:
                return _invoke_once(system_prompt, user_prompt)
        except Exception as exc:
            last_exc = exc
            # HTTP 413 must NOT blind-wait: bubble up immediately so caller splits the batch
            if is_http_413(exc):
                raise
            if not is_groq_rate_limit_or_timeout(exc) or attempt >= max_attempts:
                raise
            delay = compute_backoff_seconds(attempt, exc)
            logger.warning(
                "Groq 429/timeout (%s) on attempt %d/%d; retrying in %.2fs",
                type(exc).__name__,
                attempt,
                max_attempts,
                delay,
            )
            _sleep(delay)
    assert last_exc is not None
    raise last_exc


def _build_retry_llm(model: str, api_key: str, max_tokens: int, *, low_reasoning: bool = False):
    """Build ChatGroq with larger max_tokens (cap 8000) and optional low reasoning_effort."""
    capped = min(_MAX_RETRY_OUTPUT_TOKENS, max(256, int(max_tokens)))
    kwargs: dict = {
        "model": model,
        "temperature": 0,
        "max_tokens": capped,
        "api_key": api_key,
        "timeout": 45.0,
    }
    if low_reasoning:
        kwargs["reasoning_effort"] = "low"
    try:
        return ChatGroq(**kwargs)
    except TypeError:
        kwargs.pop("reasoning_effort", None)
        return ChatGroq(**kwargs)


def _invoke_with_empty_or_schema_retry(
    *,
    model: str,
    api_key: str,
    max_out: int,
    messages: list[tuple[str, str]],
    initial_msg,
    is_empty: bool,
):
    """Retry once on empty response (doubled max_tokens cap 8000 + low reasoning effort) or invalid JSON."""
    retry_tokens = min(_MAX_RETRY_OUTPUT_TOKENS, max_out * 2) if is_empty else min(_MAX_RETRY_OUTPUT_TOKENS, max(max_out, 4096))
    system_text, human_text = messages[0][1], messages[1][1]
    retry_messages = [
        ("system", system_text + _STRICT_JSON_ARRAY_HINT),
        ("human", human_text),
    ]
    retry_llm = _build_retry_llm(model, api_key, retry_tokens, low_reasoning=is_empty)
    try:
        return retry_llm.invoke(retry_messages)
    except Exception as exc:
        if is_empty and "reasoning_effort" in str(exc).lower():
            logger.info("Model %s rejected reasoning_effort; retrying without it (max_tokens=%d)", model, retry_tokens)
            fallback_llm = _build_retry_llm(model, api_key, retry_tokens, low_reasoning=False)
            return fallback_llm.invoke(retry_messages)
        raise


def _invoke_via_router(
    system_prompt: str,
    user_prompt: str,
    router_ctx: dict,
) -> tuple[IssueList, list[str]]:
    from app.key_pool import mark_pool_key_status
    from app.llm_router import get_shared_llm_router

    settings = get_settings()
    # Reserve expected output tokens (capped at 1500 for reservation; actual usage adjusts window after call)
    estimated = estimate_tokens(
        f"{system_prompt}\n{user_prompt}",
        include_output_tokens=min(settings.max_output_tokens, 1500),
    )
    messages = [("system", system_prompt), ("human", user_prompt)]
    owner_user_id = router_ctx.get("owner_user_id")

    def _do_call(key_entry, model: str):
        max_out = settings.max_output_tokens
        plain = ChatGroq(
            model=model,
            temperature=0,
            max_tokens=max_out,
            api_key=key_entry.plaintext,
            timeout=30.0,
        )
        structured = plain.bind(response_format={"type": "json_object"})
        try:
            res_msg = structured.invoke(messages)
        except Exception as exc:
            if "json_validate_failed" not in str(exc):
                raise
            logger.warning("Groq json_validate_failed; attempting recovery without response_format")
            failed_gen = _extract_failed_generation(exc)
            if failed_gen:
                try:
                    parsed_fg, dropped_fg = parse_issue_list_json(failed_gen)
                    if parsed_fg.issues or not dropped_fg:
                        return failed_gen
                except ValueError:
                    pass
            res_msg = plain.invoke(messages)

        raw = res_msg.content if isinstance(res_msg.content, str) else str(res_msg.content)
        finish_reason = (getattr(res_msg, "response_metadata", None) or {}).get("finish_reason")
        if finish_reason == "length":
            logger.warning("Groq response truncated at max_tokens=%d (finish_reason=length)", max_out)

        is_empty = not raw.strip()
        needs_retry = is_empty
        if not is_empty:
            try:
                parsed, dropped = parse_issue_list_json(raw)
                if not parsed.issues and dropped:
                    logger.warning(
                        "Router all-invalid schema recovery for model=%s (%d dropped); retrying with strict JSON array instruction",
                        model,
                        len(dropped),
                    )
                    needs_retry = True
                else:
                    return res_msg
            except ValueError as parse_err:
                logger.warning(
                    "Router JSON recovery for model=%s (%s); retrying once with strict JSON array instruction",
                    model,
                    parse_err,
                )
                needs_retry = True
        else:
            logger.warning(
                "Router empty response for model=%s (finish_reason=%s); retrying with max_tokens=%d and low reasoning effort",
                model,
                finish_reason,
                min(_MAX_RETRY_OUTPUT_TOKENS, max_out * 2),
            )

        if needs_retry:
            return _invoke_with_empty_or_schema_retry(
                model=model,
                api_key=key_entry.plaintext,
                max_out=max_out,
                messages=messages,
                initial_msg=res_msg,
                is_empty=is_empty,
            )
        return res_msg

    def _mark_invalid(key_entry) -> None:
        if owner_user_id and key_entry.source == "db":
            mark_pool_key_status(owner_user_id, key_entry.id, "invalid")

    resp, _used_key, _used_model = get_shared_llm_router().call_with_fallback(
        agent_name=router_ctx["agent_name"],
        key_pool=router_ctx["key_pool"],
        estimated_tokens=estimated,
        invoke_fn=_do_call,
        start_key_index=router_ctx.get("start_key_index"),
        override_model=router_ctx.get("override_model"),
        max_total_wait=5.0 if router_ctx["agent_name"] in ("recheck", "coverage_pass") else None,
        on_invalid_key=_mark_invalid,
    )
    if isinstance(resp, str):
        return parse_issue_list_json(resp)
    content = resp.content if isinstance(resp.content, str) else str(resp.content)
    return parse_issue_list_json(content)


def _invoke_once(system_prompt: str, user_prompt: str) -> tuple[IssueList, list[str]]:
    settings = get_settings()
    model = _active_model()
    # Reserve expected output tokens (capped at 1500 for reservation; actual usage adjusts window after call)
    estimated = estimate_tokens(
        f"{system_prompt}\n{user_prompt}",
        include_output_tokens=min(settings.max_output_tokens, 1500),
    )
    limiter = get_token_limiter(model)
    reserved_ts = limiter.acquire_sync(estimated)
    llm = _get_structured_llm()
    messages = [("system", system_prompt), ("human", user_prompt)]
    started = time.perf_counter()
    try:
        message = llm.invoke(messages)
    except Exception as exc:
        if is_http_413(exc):
            limiter.record_actual(reserved_ts, estimated, 0)
            raise
        if "json_validate_failed" not in str(exc):
            if not is_groq_rate_limit_or_timeout(exc):
                limiter.record_actual(reserved_ts, estimated, 0)
            raise
        logger.warning("Groq json_validate_failed; attempting recovery without response_format")
        failed_gen = _extract_failed_generation(exc)
        if failed_gen:
            try:
                return parse_issue_list_json(failed_gen)
            except ValueError:
                pass
        reserved_ts = limiter.acquire_sync(estimated)
        message = _get_plain_llm().invoke(messages)
    duration_ms = (time.perf_counter() - started) * 1000.0
    actual = extract_usage_tokens(message)
    if actual is not None:
        limiter.record_actual(reserved_ts, estimated, actual)
    logger.info(
        "LLM call finished model=%s duration_ms=%.0f estimated_tokens=%d actual_tokens=%s",
        model,
        duration_ms,
        estimated,
        actual if actual is not None else "n/a",
    )
    content = message.content if isinstance(message.content, str) else str(message.content)
    finish_reason = (getattr(message, "response_metadata", None) or {}).get("finish_reason")
    if finish_reason == "length":
        logger.warning("Groq response truncated at max_tokens (finish_reason=length)")
    if not content.strip():
        doubled = min(_MAX_RETRY_OUTPUT_TOKENS, settings.max_output_tokens * 2)
        logger.warning(
            "Groq returned empty content (finish_reason=%s); retrying once with max_tokens=%d and low reasoning effort",
            finish_reason,
            doubled,
        )
        retry_ts = limiter.acquire_sync(estimated)
        retry_msg = _invoke_with_empty_or_schema_retry(
            model=model,
            api_key=_resolve_active_groq_key(),
            max_out=settings.max_output_tokens,
            messages=messages,
            initial_msg=message,
            is_empty=True,
        )
        retry_actual = extract_usage_tokens(retry_msg)
        if retry_actual is not None:
            limiter.record_actual(retry_ts, estimated, retry_actual)
        content = retry_msg.content if isinstance(retry_msg.content, str) else str(retry_msg.content)
        retry_finish = (getattr(retry_msg, "response_metadata", None) or {}).get("finish_reason")
        if not content.strip():
            raise ValueError(
                f"LLM returned an empty response (finish_reason={retry_finish or finish_reason}). "
                "If using a reasoning model like openai/gpt-oss-120b, try raising max_tokens or switching to llama-3.3-70b-versatile."
            )
    try:
        parsed, dropped = parse_issue_list_json(content)
        if not parsed.issues and dropped:
            logger.warning(
                "All LLM findings were invalid (%d dropped); retrying once with strict JSON array instruction",
                len(dropped),
            )
            retry_ts = limiter.acquire_sync(estimated)
            retry_msg = _invoke_with_empty_or_schema_retry(
                model=model,
                api_key=_resolve_active_groq_key(),
                max_out=settings.max_output_tokens,
                messages=messages,
                initial_msg=message,
                is_empty=False,
            )
            retry_actual = extract_usage_tokens(retry_msg)
            if retry_actual is not None:
                limiter.record_actual(retry_ts, estimated, retry_actual)
            retry_content = retry_msg.content if isinstance(retry_msg.content, str) else str(retry_msg.content)
            return parse_issue_list_json(retry_content)
        return parsed, dropped
    except ValueError:
        logger.warning("Malformed LLM JSON output; retrying once with strict JSON array instruction")
        retry_ts = limiter.acquire_sync(estimated)
        retry_msg = _invoke_with_empty_or_schema_retry(
            model=model,
            api_key=_resolve_active_groq_key(),
            max_out=settings.max_output_tokens,
            messages=messages,
            initial_msg=message,
            is_empty=False,
        )
        retry_actual = extract_usage_tokens(retry_msg)
        if retry_actual is not None:
            limiter.record_actual(retry_ts, estimated, retry_actual)
        retry_content = retry_msg.content if isinstance(retry_msg.content, str) else str(retry_msg.content)
        return parse_issue_list_json(retry_content)


def _split_batch_for_413(batch_items: list[dict]) -> list[list[dict]]:
    """Split a batch into two smaller sub-batches on HTTP 413 (handles single oversized file too)."""
    if len(batch_items) > 1:
        mid = len(batch_items) // 2
        return [batch_items[:mid], batch_items[mid:]]
    item = batch_items[0]
    patch = item.get("patch") or ""
    if len(patch) <= 400:
        return []
    sub_parts = _split_large_patch(item["filename"], patch, max(200, len(patch) // 2))
    if len(sub_parts) <= 1:
        return []
    return [[p] for p in sub_parts]


def _run_batch_with_413_split(
    agent_name: str,
    system_prompt: str,
    context_block: str,
    batch_items: list[dict],
    *,
    depth: int = 0,
    max_depth: int = 4,
    enforce_category: bool = True,
) -> tuple[list[dict], list[dict]]:
    """Run one batch sequentially; on HTTP 413 split into smaller batches and retry recursively."""
    batch_text = "\n\n".join(
        f"FILE: {item['filename']}\n"
        f"{strip_comments_and_blank_lines(format_numbered_patch(item['patch']), item['filename'])}"
        for item in batch_items
    )
    user_prompt = f"{context_block}<untrusted_diff>\n{batch_text}\n</untrusted_diff>"
    collected: list[dict] = []
    errors: list[dict] = []

    try:
        raw_res = _invoke_with_retry(system_prompt, user_prompt)
        res, dropped = raw_res if isinstance(raw_res, tuple) else (raw_res, [])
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
        return collected, errors
    except (ReviewPipelineException, MissingUserKeyError):
        raise
    except Exception as exc:
        if is_http_413(exc) and depth < max_depth:
            halves = _split_batch_for_413(batch_items)
            if halves:
                logger.warning(
                    "Agent %s hit HTTP 413 on batch (%d part(s)); splitting into %d smaller batch(es) (depth=%d)",
                    agent_name,
                    len(batch_items),
                    len(halves),
                    depth + 1,
                )
                for sub in halves:
                    sub_found, sub_errs = _run_batch_with_413_split(
                        agent_name,
                        system_prompt,
                        context_block,
                        sub,
                        depth=depth + 1,
                        max_depth=max_depth,
                        enforce_category=enforce_category,
                    )
                    collected.extend(sub_found)
                    errors.extend(sub_errs)
                return collected, errors
        raise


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
    # Per-agent prompt budget capped by MAX_PROMPT_TOKENS
    configured_budget = state.get("token_budget") or settings.max_pr_token_budget
    budget = min(configured_budget, settings.max_prompt_tokens) if state.get("token_budget") is None else configured_budget

    cache_scope = state.get("_cache_scope") or ""
    active_model = get_model_for_agent(agent_name, get_request_groq_model())
    cache = get_file_review_cache()
    collected: list[dict] = []
    errors: list[dict] = []
    uncached_files: list[dict] = []

    if cache_scope:
        for item in diff_files:
            cached = cache.get(cache_scope, agent_name, active_model, item.get("patch") or "")
            if cached is not None:
                logger.info("Cache hit for %s/%s (%s)", agent_name, item.get("filename"), active_model)
                collected.extend(cached)
            else:
                uncached_files.append(item)
    else:
        uncached_files = diff_files

    batches, capped_context, _, _ = build_token_batches(
        uncached_files,
        budget,
        repo_context,
        system_prompt_tokens=estimate_tokens(system_prompt),
    )
    if not batches:
        return {"findings": collected}

    context_block = (
        f"<untrusted_repo_context>\n{capped_context}\n</untrusted_repo_context>\n\n"
        if capped_context
        else ""
    )

    agent_new_findings: list[dict] = []
    for batch_idx, batch_items in enumerate(batches, start=1):
        logger.info(
            "Agent %s reviewing batch %d/%d (%d part(s))",
            agent_name,
            batch_idx,
            len(batches),
            len(batch_items),
        )
        try:
            b_found, b_errs = _run_batch_with_413_split(
                agent_name,
                system_prompt,
                context_block,
                batch_items,
            )
            agent_new_findings.extend(b_found)
            errors.extend(b_errs)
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
                logger.warning("Agent %s hit Groq rate limit/413/timeout: %s", agent_name, type(exc).__name__)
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

    collected.extend(agent_new_findings)
    if cache_scope and not errors:
        by_file: dict[str, list[dict]] = {}
        for fd in agent_new_findings:
            by_file.setdefault(fd.get("file", ""), []).append(fd)
        for item in uncached_files:
            cache.set(
                cache_scope,
                agent_name,
                active_model,
                item.get("patch") or "",
                by_file.get(item.get("filename", ""), []),
            )

    result: dict = {"findings": collected}
    if errors:
        result["errors"] = errors
    return result
