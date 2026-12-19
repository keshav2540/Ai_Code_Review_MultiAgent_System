"""Aggregator and summarizer nodes with strict schema validation and deterministic fallback."""

from collections import Counter
import logging
from langchain_groq import ChatGroq
from pydantic import ValidationError

from app.agents.quality import (
    consolidate_test_findings,
    deduplicate_and_merge,
    normalize_category,
    validate_and_align_lines,
)
from app.config import get_settings
from app.errors import is_groq_rate_limit_or_timeout, make_error
from app.prompts import SUMMARY_PROMPT
from app.state import ReviewState, ValidatedFinding

logger = logging.getLogger(__name__)

SEVERITY_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3}


def aggregate(state: ReviewState) -> dict:
    """Validate schema, enforce categories, align lines (±5), semantically dedup/merge, and consolidate tests."""
    validated_findings: list[dict] = []
    schema_errors: list[dict] = []

    for raw in state.get("findings", []):
        try:
            validated = ValidatedFinding.model_validate(raw)
            item = validated.model_dump()
            item["category"] = normalize_category(item)
            validated_findings.append(item)
        except ValidationError as exc:
            agent_name = raw.get("agent", "unknown") if isinstance(raw, dict) else "unknown"
            logger.warning("Dropping invalid finding from agent '%s': %s", agent_name, exc)
            schema_errors.append(
                make_error(
                    "INVALID_LLM_SCHEMA",
                    stage="aggregate",
                    root_cause=f"Dropped invalid finding from '{agent_name}': {str(exc)[:180]}",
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
    findings = state.get("final_findings", [])
    decision = state.get("decision", "COMMENT")

    if not findings:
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
        cov_line = (
            f"\n**Coverage:** {coverage.get('files_reviewed', 0)} file(s) | "
            f"{coverage.get('reviewed_functions', 0)}/{coverage.get('total_functions', 0)} function(s) reviewed"
        )

    errors: list[dict] = []
    settings = get_settings()
    if settings.groq_api_key:
        try:
            llm = ChatGroq(
                model=settings.groq_model,
                temperature=0,
                api_key=settings.groq_api_key,
                timeout=20.0,
            )
            findings_preview = "\n".join(
                f"- [{f['severity'].upper()}] [{f.get('category', 'bug')}] {f['file']}:{f['line']} ({f['agent']}): {f['message']}"
                for f in findings[:30]
            )
            response = llm.invoke(
                [
                    ("system", SUMMARY_PROMPT),
                    (
                        "human",
                        f"<untrusted_pr_metadata>\nPR Title: {state.get('pr_title', '')}\n"
                        f"Decision: {decision}\n</untrusted_pr_metadata>\n\n"
                        f"<untrusted_findings>\n{findings_preview}\n</untrusted_findings>",
                    ),
                ]
            )
            overview = response.content if isinstance(response.content, str) else str(response.content)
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
