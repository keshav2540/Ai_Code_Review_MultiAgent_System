"""Aggregator and summarizer nodes with strict schema validation and deterministic fallback."""

from collections import Counter
import logging
from langchain_groq import ChatGroq
from pydantic import ValidationError
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from app.agents.quality import (
    consolidate_test_findings,
    deduplicate_and_merge,
    normalize_category,
    resolve_original_agent,
    validate_and_align_lines,
)
from app.config import get_settings
from app.errors import is_groq_rate_limit_or_timeout, make_error, truncate_word_boundary
from app.prompts import SUMMARY_PROMPT
from app.request_keys import bind_run_keys, get_request_groq_model, require_request_key
from app.state import ReviewState, ValidatedFinding

logger = logging.getLogger(__name__)

SEVERITY_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3}


def aggregate(state: ReviewState) -> dict:
    """Validate schema, enforce categories, align lines (±5), semantically dedup/merge, and consolidate tests."""
    validated_findings: list[dict] = []
    schema_errors: list[dict] = []

    recheck_failed = any(
        isinstance(e, dict) and e.get("stage") == "agent:recheck"
        for e in (state.get("errors") or [])
    )

    for raw in state.get("findings", []):
        try:
            validated = ValidatedFinding.model_validate(raw)
            item = validated.model_dump()
            item["category"] = normalize_category(item)
            if recheck_failed or item.get("agent") == "recheck":
                item["agent"] = resolve_original_agent(item.get("agent", ""), item["category"])
            validated_findings.append(item)
        except ValidationError as exc:
            agent_name = raw.get("agent", "unknown") if isinstance(raw, dict) else "unknown"
            logger.warning("Dropping invalid finding from agent '%s': %s", agent_name, exc)
            schema_errors.append(
                make_error(
                    "INVALID_LLM_SCHEMA",
                    stage="aggregate",
                    root_cause=f"Dropped invalid finding from '{agent_name}': {truncate_word_boundary(str(exc), 320)}",
                ).model_dump()
            )

    diff_files = state.get("diff_files", [])
    aligned = validate_and_align_lines(validated_findings, diff_files) if diff_files else validated_findings
    merged = deduplicate_and_merge(aligned)
    final_findings = consolidate_test_findings(merged)

    decision = (
        "REQUEST_CHANGES"
        if any(f["severity"] in ("critical", "high") and f.get("category") != "tests" for f in final_findings)
        else "COMMENT"
    )

    result: dict = {"final_findings": final_findings, "decision": decision}
    if schema_errors:
        result["errors"] = schema_errors
    return result


def summarize(state: ReviewState) -> dict:
    """Generate a concise Markdown summary with severity + category counts and deterministic fallback."""
    with bind_run_keys(state):
        return _summarize_inner(state)


@retry(
    retry=retry_if_exception(is_groq_rate_limit_or_timeout),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=6),
    reraise=True,
)
def _invoke_summary_llm(api_key: str, model: str, decision: str, pr_title: str, findings_preview: str) -> str:
    llm = ChatGroq(
        model=model,
        temperature=0,
        max_tokens=2048,
        api_key=api_key,
        timeout=20.0,
    )
    response = llm.invoke(
        [
            ("system", SUMMARY_PROMPT),
            (
                "human",
                f"<untrusted_pr_metadata>\nPR Title: {pr_title}\n"
                f"Decision: {decision}\n</untrusted_pr_metadata>\n\n"
                f"<untrusted_findings>\n{findings_preview}\n</untrusted_findings>",
            ),
        ]
    )
    return response.content if isinstance(response.content, str) else str(response.content)


def _summarize_inner(state: ReviewState) -> dict:
    findings = state.get("final_findings", [])
    decision = state.get("decision", "COMMENT")

    if not findings:
        run_errors = state.get("errors", [])
        failure_codes = {
            "MISSING_USER_SECRET",
            "SECRET_DECRYPTION_FAILED",
            "GROQ_RATE_LIMIT_OR_TIMEOUT",
            "INVALID_LLM_SCHEMA",
            "INTERNAL_REVIEW_ERROR",
            "GITHUB_AUTH_OR_SCOPE_ERROR",
            "GITHUB_RATE_LIMIT",
        }
        blocking = [
            e
            for e in run_errors
            if e.get("severity") == "error" or e.get("code") in failure_codes
        ]
        if blocking:
            lines = "\n".join(
                f"- **`{e.get('code', 'ERROR')}`** (`{e.get('stage', 'review')}`): {e.get('summary', 'Review step failed.')}"
                for e in blocking[:10]
            )
            return {
                "summary": (
                    "## AI Multi-Agent Code Review\n\n"
                    f"**Status:** `INCOMPLETE` — Review encountered **{len(blocking)} error(s)/warning(s)** and could not verify this code cleanly.\n\n"
                    f"{lines}\n\n"
                    "Open **Errors** in the top bar for root cause and fix steps."
                )
            }
        return {
            "summary": (
                "## AI Multi-Agent Code Review\n\n"
                "**Decision:** `COMMENT` — No security, bug, error-handling, performance, style, or test coverage issues detected."
            )
        }

    counts = Counter(f["severity"] for f in findings)
    cat_counts = Counter(f.get("category", "bug") for f in findings)
    badge_line = " | ".join(
        f"**{sev.capitalize()}:** {counts[sev]}"
        for sev in ("critical", "high", "medium", "low")
        if counts[sev]
    )
    cat_line = " | ".join(
        f"`{cat}`: {cat_counts[cat]}"
        for cat in ("security", "bug", "error-handling", "performance", "style", "tests")
        if cat_counts[cat]
    )
    batch_count = state.get("batch_count") or 1
    if batch_count > 1:
        badge_line = f"{badge_line} | **Batches:** {batch_count}"

    coverage = state.get("coverage") or {}
    cov_line = ""
    if coverage:
        func_cov = (
            "n/a"
            if coverage.get("status") == "n/a"
            else f"{coverage.get('reviewed_functions', 0)}/{coverage.get('total_functions', 0)}"
        )
        cov_line = (
            f"\n**Coverage:** {coverage.get('files_reviewed', 0)} file(s) | "
            f"{func_cov} function(s) reviewed"
        )

    errors: list[dict] = []
    active_groq_key = require_request_key("GROQ_API_KEY", stage="summarize")
    active_model = get_request_groq_model()
    try:
        findings_preview = "\n".join(
            f"- [{f['severity'].upper()}] [{f.get('category', 'bug')}] {f['file']}:{f['line']} ({f['agent']}): {f['message']}"
            for f in findings[:30]
        )
        overview = _invoke_summary_llm(
            active_groq_key,
            active_model,
            decision,
            state.get("pr_title", ""),
            findings_preview,
        )
        return {
            "summary": (
                f"## AI Multi-Agent Code Review\n\n"
                f"**Decision:** `{decision}` | {badge_line}\n"
                f"**Categories:** {cat_line}{cov_line}\n\n"
                f"{overview}"
            )
        }
    except Exception as exc:
        logger.warning("Summarize LLM failed (%s); using deterministic fallback.", type(exc).__name__)
        if is_groq_rate_limit_or_timeout(exc):
            errors.append(
                make_error(
                    "GROQ_RATE_LIMIT_OR_TIMEOUT",
                    stage="summarize",
                    summary="Groq LLM summary timed out or hit rate limits; deterministic summary used.",
                    root_cause=f"Summarize call failed with {type(exc).__name__}; deterministic fallback generated the review summary.",
                ).model_dump()
            )
        else:
            errors.append(
                make_error(
                    "GROQ_RATE_LIMIT_OR_TIMEOUT",
                    stage="summarize",
                    summary="LLM summary unavailable; deterministic summary fallback used.",
                    root_cause=f"Summarize call failed ({type(exc).__name__}); deterministic fallback generated the review summary.",
                ).model_dump()
            )

    top_items = "\n".join(
        f"- **[{f['severity'].upper()}] [{f.get('category', 'bug')}] `{f['file']}:{f['line']}`**: {f['message']}"
        for f in findings[:15]
    )
    result: dict = {
        "summary": (
            f"## AI Multi-Agent Code Review\n\n"
            f"**Decision:** `{decision}` | {badge_line}\n"
            f"**Categories:** {cat_line}{cov_line}\n\n"
            f"{top_items}"
        )
    }
    if errors:
        result["errors"] = errors
    return result
