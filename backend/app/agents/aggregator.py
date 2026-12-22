"""Aggregator and summarizer nodes with strict schema validation and deterministic fallback."""

from collections import Counter
import logging
import re
from langchain_groq import ChatGroq
from pydantic import ValidationError
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from app.agents.quality import (
    calibrate_severity,
    consolidate_test_findings,
    dedupe_suggestion_lines,
    deduplicate_and_merge,
    enrich_evidence_and_impact,
    normalize_category,
    resolve_original_agent,
    validate_and_align_lines,
    verify_included_templates,
)
from app.config import get_settings
from app.errors import is_groq_rate_limit_or_timeout, make_error, truncate_word_boundary
from app.log_filter import redact_secrets, redact_secrets_deep
from app.prompts import SUMMARY_PROMPT
from app.request_keys import bind_run_keys, get_request_groq_model, require_request_key
from app.state import ReviewState, ValidatedFinding
from app.token_limiter import extract_usage_tokens, get_token_limiter

logger = logging.getLogger(__name__)

SEVERITY_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3}
_STRIP_MORE_RE = re.compile(r"\s*\(\+\d+\s+more\)\s*$", re.I)

_CATEGORY_IMPACT: dict[str, str] = {
    "security": "Exposes sensitive credentials or allows unauthorized code execution/access.",
    "runtime": "Causes runtime crash or startup failure when executed.",
    "data-integrity": "Produces corrupted, inconsistent, or lost application data.",
    "bug": "Produces incorrect results or unexpected runtime exceptions.",
    "error-handling": "Hides failures, crashes on bad input, or leaves requests hanging.",
    "configuration": "Causes deployment or environment misconfiguration at startup.",
    "git-hygiene": "Bloats repository history or risks leaking runtime/environment artifacts.",
    "performance": "Increases latency or memory usage under repeated calls.",
    "code-quality": "Reduces readability and maintainability of the module.",
    "style": "Minor style inconsistency affecting readability.",
    "tests": "Regressions and edge-case failures may go undetected without tests.",
}


def _norm_compare(text: str) -> str:
    return re.sub(r"[^a-z0-9+*/%=<>!-]+", " ", (text or "").lower()).strip()


def format_finding_output(finding: dict, index: int) -> dict:
    """Normalize finding to output schema with (+N more) ONLY on message and redacted fields."""
    item = dict(finding)
    lines = sorted(
        {
            int(ln)
            for ln in (item.get("lines") or [item.get("line", 1)])
            if isinstance(ln, int) and ln >= 1
        }
    )
    if not lines:
        lines = [max(1, int(item.get("line") or 1))]
    primary_line = lines[0]

    msg = (item.get("message") or item.get("description") or item.get("title") or "").strip()
    clean_base_msg = _STRIP_MORE_RE.sub("", msg).strip()
    sug = dedupe_suggestion_lines((item.get("suggestion") or item.get("recommendation") or "").strip())
    title = _STRIP_MORE_RE.sub("", (item.get("title") or "").strip()).strip()
    if not title:
        title = truncate_word_boundary(clean_base_msg.split("\n", 1)[0], 90)
    desc = _STRIP_MORE_RE.sub("", (item.get("description") or "").strip()).strip() or clean_base_msg
    evidence = (item.get("evidence") or "").strip() or f"{item.get('file', '')}:{primary_line}"
    sev = str(item.get("severity") or "low").strip().lower()
    cat = item.get("category") or "bug"
    impact = (item.get("impact") or "").strip() or _CATEGORY_IMPACT.get(cat, _CATEGORY_IMPACT["bug"])
    raw_rec = dedupe_suggestion_lines((item.get("recommendation") or "").strip())
    # Report 4 Item 6: do not repeat suggestion verbatim inside recommendation
    if raw_rec and sug and _norm_compare(raw_rec) == _norm_compare(sug):
        recommendation = ""
    else:
        recommendation = raw_rec

    item["id"] = item.get("id") or f"F-{index:03d}"
    item["severity"] = sev
    item["category"] = cat
    item["file"] = item.get("file", "")
    item["line"] = primary_line
    item["lines"] = lines
    item["title"] = title
    item["description"] = desc
    item["message"] = msg
    item["evidence"] = evidence
    item["impact"] = impact
    item["recommendation"] = recommendation
    item["suggestion"] = sug or raw_rec
    return redact_secrets_deep(item)


def _format_severity_table(counts: Counter) -> str:
    """Build deterministic Severity Summary Markdown table strictly from code counts."""
    return (
        "### Severity Summary\n"
        "| Severity | Count |\n"
        "|----------|-------|\n"
        f"| **Critical** | {counts.get('critical', 0)} |\n"
        f"| **High** | {counts.get('high', 0)} |\n"
        f"| **Medium** | {counts.get('medium', 0)} |\n"
        f"| **Low** | {counts.get('low', 0)} |"
    )


def _sanitize_narrative_sentence(raw: str) -> str:
    """Keep at most one short plain qualitative sentence from LLM with zero numbers/tables/bullets."""
    if not raw or not raw.strip():
        return ""
    for line in raw.splitlines():
        clean = line.strip().strip(">").strip()
        if not clean:
            continue
        if clean.startswith(("#", "|", "-", "*", "•")) or re.match(r"^\d+\.", clean):
            continue
        # Reject lines containing digits so the LLM can never contradict deterministic counts
        if re.search(r"\d", clean):
            continue
        sentence = re.split(r"(?<=[.!?])\s+", clean)[0].strip()
        if 12 <= len(sentence) <= 220:
            return redact_secrets(sentence)
    return ""


def _format_top_priorities(findings: list[dict], limit: int = 5) -> str:
    """Format Top-N priorities: severity first, security first on ties, strictly one per cluster."""
    ranked = sorted(
        findings,
        key=lambda f: (
            SEVERITY_ORDER.get(str(f.get("severity", "low")).lower(), 99),
            0 if str(f.get("category") or "").lower() == "security" else 1,
            1 if str(f.get("category") or "").lower() == "tests" else 0,
            f.get("file", ""),
            int(f.get("line", 0)),
        ),
    )
    seen_clusters: set[tuple[str, str]] = set()
    selected: list[dict] = []
    for f in ranked:
        cluster_key = (
            str(f.get("file") or ""),
            _norm_compare(_STRIP_MORE_RE.sub("", f.get("title") or f.get("message") or "")),
        )
        if cluster_key in seen_clusters:
            continue
        seen_clusters.add(cluster_key)
        selected.append(f)
        if len(selected) >= limit:
            break

    lines: list[str] = []
    for idx, f in enumerate(selected, start=1):
        flines = f.get("lines") or [f.get("line", 1)]
        line_label = ",".join(str(x) for x in flines[:4])
        if len(flines) > 4:
            line_label += f",+{len(flines) - 4}"
        title = _STRIP_MORE_RE.sub("", f.get("title") or truncate_word_boundary(f.get("message", ""), 100)).strip()
        rec = truncate_word_boundary(f.get("recommendation") or f.get("suggestion") or "", 140)
        lines.append(
            f"{idx}. **[{str(f.get('severity', 'low')).upper()}] [{f.get('category', 'bug')}] "
            f"`{f.get('file', '')}:{line_label}`** — {title}"
            + (f" *(Fix: {rec})*" if rec else "")
        )
    return redact_secrets("\n".join(lines))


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
            item["severity"] = calibrate_severity(item)
            if not item.get("lines"):
                item["lines"] = [int(item["line"])]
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
    verified_templates = (
        verify_included_templates(validated_findings, diff_files)
        if diff_files
        else validated_findings
    )
    aligned = validate_and_align_lines(verified_templates, diff_files) if diff_files else verified_templates
    merged = deduplicate_and_merge(aligned, diff_files=diff_files)
    consolidated = consolidate_test_findings(merged)
    enriched = enrich_evidence_and_impact(consolidated, diff_files) if diff_files else consolidated
    final_findings = [
        format_finding_output(item, idx)
        for idx, item in enumerate(enriched, start=1)
    ]

    decision = (
        "REQUEST_CHANGES"
        if any(f["severity"] in ("critical", "high") and f.get("category") != "tests" for f in final_findings)
        else "COMMENT"
    )

    result: dict = {"final_findings": redact_secrets_deep(final_findings), "decision": decision}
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
    from app.agents.base import _build_retry_llm, estimate_tokens

    settings = get_settings()
    human_msg = (
        f"<untrusted_pr_metadata>\nPR Title: {pr_title}\n"
        f"Decision: {decision}\n</untrusted_pr_metadata>\n\n"
        f"<untrusted_findings>\n{findings_preview}\n</untrusted_findings>"
    )
    summary_max_out = min(settings.max_output_tokens, 1500)
    estimated = estimate_tokens(
        f"{SUMMARY_PROMPT}\n{human_msg}",
        include_output_tokens=summary_max_out,
    )
    limiter = get_token_limiter(model)
    reserved_ts = limiter.acquire_sync(estimated)
    llm = ChatGroq(
        model=model,
        temperature=0,
        max_tokens=summary_max_out,
        api_key=api_key,
        timeout=20.0,
    )
    messages = [
        ("system", SUMMARY_PROMPT),
        ("human", human_msg),
    ]
    try:
        response = llm.invoke(messages)
    except Exception:
        limiter.record_actual(reserved_ts, estimated, 0)
        raise
    actual = extract_usage_tokens(response)
    if actual is not None:
        limiter.record_actual(reserved_ts, estimated, actual)
    content = response.content if isinstance(response.content, str) else str(response.content)
    if not content.strip():
        retry_tokens = min(8000, summary_max_out * 2)
        retry_llm = _build_retry_llm(model, api_key, retry_tokens, low_reasoning=True)
        try:
            retry_resp = retry_llm.invoke(messages)
        except Exception as exc:
            if "reasoning_effort" in str(exc).lower():
                retry_resp = _build_retry_llm(model, api_key, retry_tokens, low_reasoning=False).invoke(messages)
            else:
                raise
        content = retry_resp.content if isinstance(retry_resp.content, str) else str(retry_resp.content)
    if not content.strip():
        raise ValueError("Summary LLM returned empty response after retry")
    return content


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
    )
    cat_line = " | ".join(
        f"`{cat}`: {cat_counts[cat]}"
        for cat in (
            "security",
            "runtime",
            "data-integrity",
            "bug",
            "error-handling",
            "configuration",
            "git-hygiene",
            "performance",
            "code-quality",
            "style",
            "tests",
        )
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

    severity_table_md = _format_severity_table(counts)
    top_priorities_md = _format_top_priorities(findings, limit=5)
    low_count = counts.get("low", 0)
    low_note = (
        f"\n\n*({low_count} low-severity finding(s) retained in JSON output; summary shows Top 5 priorities.)*"
        if low_count
        else ""
    )

    errors: list[dict] = []
    narrative = ""
    active_groq_key = require_request_key("GROQ_API_KEY", stage="summarize")
    active_model = get_request_groq_model()
    try:
        findings_preview = "\n".join(
            f"- [{f.get('category', 'bug')}] {f['file']}: {f.get('title') or f['message']}"
            for f in findings[:10]
        )
        raw_overview = _invoke_summary_llm(
            active_groq_key,
            active_model,
            decision,
            state.get("pr_title", ""),
            findings_preview,
        )
        narrative = _sanitize_narrative_sentence(raw_overview)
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

    narrative_block = f"\n\n> {narrative}" if narrative else ""
    summary_md = redact_secrets(
        f"## AI Multi-Agent Code Review\n\n"
        f"**Decision:** `{decision}` | {badge_line}\n"
        f"**Categories:** {cat_line}{cov_line}\n\n"
        f"{severity_table_md}\n\n"
        f"### Top 5 Priorities\n{top_priorities_md}{low_note}{narrative_block}"
    )
    result: dict = {"summary": summary_md}
    if errors:
        result["errors"] = errors
    return result
