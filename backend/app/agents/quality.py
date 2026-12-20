"""Quality gates: AST coverage checker, line validator, category rules, semantic dedup, recheck & fix verifier."""

import ast
import json
import logging
import re
from typing import Any
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from app.agents.base import (
    _get_plain_llm,
    _get_structured_llm,
    _invoke_with_retry,
    estimate_tokens,
    extract_source_lines_from_patch,
    format_numbered_patch,
)
from app.config import get_settings
from app.errors import is_groq_rate_limit_or_timeout, make_error
from app.prompts import COVERAGE_PROMPT, FIX_VERIFIER_PROMPT, RECHECK_PROMPT
from app.request_keys import bind_run_keys, require_request_key
from app.state import ALLOWED_CATEGORIES, AGENT_DEFAULT_CATEGORY, ReviewState, VerifiedFixList

logger = logging.getLogger(__name__)

SEVERITY_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3}

# Stopwords ignored during root-cause similarity matching
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "into", "when", "then",
        "else", "none", "true", "false", "code", "line", "file", "function", "method",
        "value", "error", "issue", "should", "could", "would", "will", "uses", "used",
        "using", "may", "can", "not", "are", "was", "has", "have", "been", "does",
        "missing", "add", "use", "fix", "check", "handle", "instead", "without", "also",
        "there", "their", "which", "about", "being", "than", "such", "only", "make",
        "return", "returns", "returned", "call", "calls", "called",
    }
)

_FUNC_REGEX = re.compile(
    r"^\s*(?:async\s+)?(?:def|function|func)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\("
    r"|^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?:async\s*)?\([^)]*\)\s*=>"
)
_BACKTICK_RE = re.compile(r"`([^`]{1,40})`")
_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{1,}")
_RENAME_RE = re.compile(
    r"\brename\s+(?:the\s+)?(?:function\s+|method\s+)?['\"`]?([A-Za-z_][A-Za-z0-9_]*)['\"`]?"
    r"(?:\(\))?\s+to\s+['\"`]?([A-Za-z_][A-Za-z0-9_]*)['\"`]?",
    re.IGNORECASE,
)

# Root-cause signatures used for both dedup merging and deterministic category enforcement
_ROOT_CAUSE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("bare_except", re.compile(r"\bbare\s+except\b|except\s*:|swallow(?:ed|ing)?\s+except|broad\s+except|silent(?:ly)?\s+catch", re.I)),
    ("unclosed_file", re.compile(r"context\s+manager|\bwith\s+open\b|file\s+(?:not|never)\s+closed|unclosed\s+file|resource\s+leak|open\s*\(", re.I)),
    ("mutable_default", re.compile(r"mutable\s+default|default\s+argument.*\[\]|store\s*=\s*\[\]|shared\s+state\s+across\s+calls", re.I)),
    ("eval_exec", re.compile(r"\beval\s*\(|\bexec\s*\(|arbitrary\s+code\s+execution|code\s+injection", re.I)),
    ("sql_injection", re.compile(r"sql\s+injection|string\s+interpolation.*select|parameterized\s+query", re.I)),
    ("command_injection", re.compile(r"command\s+injection|shell\s*=\s*true|os\.system\s*\(", re.I)),
    ("xss", re.compile(r"\bxss\b|cross[- ]site\s+script", re.I)),
    ("hardcoded_secret", re.compile(r"hardcoded\s+(?:secret|password|key|token|api)|api[_ ]?key\s+exposed", re.I)),
    ("path_traversal", re.compile(r"path\s+traversal|unvalidated\s+(?:file\s+)?path|\.\./", re.I)),
    ("unused_import", re.compile(r"unused\s+import|import\s+os\b.*unused", re.I)),
    ("unused_var", re.compile(r"unused\s+variable", re.I)),
    ("float_equality", re.compile(r"float(?:ing)?[- ]?(?:point\s+)?equal|isclose|==\s+on\s+float|direct\s+float", re.I)),
    ("unbound_local", re.compile(r"unboundlocalerror|possibly\s+(?:undefined|uninitialized|unbound)|referenced\s+before\s+assignment", re.I)),
    ("input_value_error", re.compile(r"int\s*\(\s*input\s*\(|float\s*\(\s*input\s*\(|unhandled\s+valueerror.*input|invalid\s+user\s+input", re.I)),
    ("empty_list_avg", re.compile(r"empty\s+list|zero\s+length|len\s*\([^)]*\)\s*==\s*0|average.*empty", re.I)),
    ("div_zero", re.compile(r"divi(?:sion|de)\s+by\s+zero|zerodivisionerror", re.I)),
    ("sqrt_negative", re.compile(r"sqrt.*negative|negative.*sqrt|math\s+domain\s+error", re.I)),
    ("factorial_recursion", re.compile(r"infinite\s+recursion|base\s+case|recursionerror|factorial.*(?:0|negative)", re.I)),
    ("wrong_operator_xor", re.compile(r"\bxor\b|\^\s+instead\s+of\s+\*\*|\*\*\s+instead\s+of\s+\^|bitwise\s+xor", re.I)),
    ("wrong_operator_arith", re.compile(r"wrong\s+operator|subtracts?\s+instead\s+of\s+add|adds?\s+instead\s+of\s+subtract|returns?\s+a\s*-\s*b|//\s+instead\s+of\s+%", re.I)),
    ("missing_test", re.compile(r"\bmissing\s+(?:unit\s+|edge[- ]case\s+)?tests?\b|\bno\s+(?:unit\s+)?tests?\b|\blacks?\s+(?:unit\s+)?tests?\b|\buntested\b|\btest\s+coverage\b", re.I)),
)


def _detect_root_cause_tag(text: str) -> str | None:
    for tag, pattern in _ROOT_CAUSE_PATTERNS:
        if pattern.search(text):
            return tag
    return None


def _build_source_map(diff_files: list[dict]) -> dict[str, dict[int, str]]:
    """Map filename -> {exact_1_based_line_no: source_line_text}."""
    result: dict[str, dict[int, str]] = {}
    for item in diff_files:
        fname = item.get("filename", "")
        patch = item.get("patch") or ""
        if fname and patch:
            result[fname] = extract_source_lines_from_patch(patch)
    return result


def extract_functions(filename: str, line_map: dict[int, str]) -> list[dict[str, Any]]:
    """Extract function/method definitions with exact start/end line numbers (AST for Python, regex fallback)."""
    if not line_map:
        return []
    max_line = max(line_map.keys())
    min_line = min(line_map.keys())

    if filename.endswith(".py"):
        # Reconstruct code aligned to real line numbers so AST lineno matches file lines exactly
        aligned = [line_map.get(n, "") for n in range(1, max_line + 1)]
        source = "\n".join(aligned)
        try:
            tree = ast.parse(source)
            funcs: list[dict[str, Any]] = []
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    # Only include functions that actually exist in the supplied diff/file range
                    if node.lineno >= min_line and node.lineno in line_map:
                        funcs.append(
                            {
                                "name": node.name,
                                "start_line": node.lineno,
                                "end_line": getattr(node, "end_lineno", node.lineno) or node.lineno,
                            }
                        )
            funcs.sort(key=lambda f: f["start_line"])
            return funcs
        except SyntaxError:
            logger.debug("AST parse failed for %s (likely partial diff hunk); using regex fallback", filename)

    # Regex fallback for partial Python diffs or non-Python languages
    sorted_lines = sorted(line_map.items())
    found: list[dict[str, Any]] = []
    for idx, (lineno, code) in enumerate(sorted_lines):
        match = _FUNC_REGEX.match(code)
        if not match:
            continue
        name = match.group(1) or match.group(2)
        if not name:
            continue
        end_line = sorted_lines[idx + 1][0] - 1 if idx + 1 < len(sorted_lines) else max_line
        found.append({"name": name, "start_line": lineno, "end_line": max(lineno, end_line)})
    # Refine end_line based on next function start
    for i in range(len(found) - 1):
        found[i]["end_line"] = max(found[i]["start_line"], found[i + 1]["start_line"] - 1)
    if found:
        found[-1]["end_line"] = max_line
    return found


def compute_coverage(
    diff_files: list[dict],
    findings: list[dict],
    *,
    batch_count: int = 1,
    files_skipped: int = 0,
    trimmed_files: list[str] | None = None,
    extra_reviewed_functions: dict[str, set[str]] | None = None,
) -> dict[str, Any]:
    """Compute file and function review coverage from AST/regex extraction and collected findings."""
    source_map = _build_source_map(diff_files)
    findings_by_file: dict[str, list[dict]] = {}
    for f in findings:
        findings_by_file.setdefault(f.get("file", ""), []).append(f)

    total_functions = 0
    reviewed_functions = 0
    per_file: list[dict[str, Any]] = []
    uncovered_by_file: dict[str, list[dict[str, Any]]] = {}

    for item in diff_files:
        fname = item.get("filename", "")
        line_map = source_map.get(fname, {})
        funcs = extract_functions(fname, line_map)
        file_findings = findings_by_file.get(fname, [])
        extra_set = (extra_reviewed_functions or {}).get(fname, set())

        covered_names: list[str] = []
        uncovered: list[dict[str, Any]] = []
        for fn in funcs:
            name = fn["name"]
            start, end = fn["start_line"], fn["end_line"]
            mentioned = name in extra_set or any(
                (start <= int(fd.get("line", 0)) <= end)
                or re.search(rf"\b{re.escape(name)}\b", f"{fd.get('message', '')} {fd.get('suggestion', '')}")
                for fd in file_findings
                if isinstance(fd.get("line"), int)
            )
            if mentioned:
                covered_names.append(name)
            else:
                uncovered.append(fn)

        total_functions += len(funcs)
        reviewed_functions += len(covered_names)
        if uncovered:
            uncovered_by_file[fname] = uncovered
        per_file.append(
            {
                "file": fname,
                "total_functions": len(funcs),
                "reviewed_functions": len(covered_names),
                "covered_names": covered_names,
                "uncovered_names": [u["name"] for u in uncovered],
            }
        )

    return {
        "files_reviewed": len(diff_files),
        "files_skipped": files_skipped,
        "files_truncated": len(trimmed_files or []),
        "batches_used": max(1, batch_count),
        "total_functions": total_functions,
        "reviewed_functions": reviewed_functions,
        "uncovered_functions": [
            {"file": fname, "name": u["name"], "start_line": u["start_line"], "end_line": u["end_line"]}
            for fname, items in uncovered_by_file.items()
            for u in items
        ],
        "per_file": per_file,
    }


def normalize_category(finding: dict) -> str:
    """Enforce strict category rules so real bugs/error-handling are never hidden under tests/security."""
    agent = str(finding.get("agent", "")).lower()
    raw_cat = str(finding.get("category") or "").strip().lower().replace("_", "-")
    text = f"{finding.get('message', '')} {finding.get('suggestion', '')} {finding.get('code_fix', '')}"
    tag = _detect_root_cause_tag(text)

    if tag == "bare_except":
        return "error-handling"
    if tag == "input_value_error":
        return "error-handling"
    if tag in ("eval_exec", "sql_injection", "command_injection", "xss", "hardcoded_secret", "path_traversal"):
        return "security"
    if tag in (
        "wrong_operator_xor",
        "wrong_operator_arith",
        "factorial_recursion",
        "empty_list_avg",
        "div_zero",
        "sqrt_negative",
        "float_equality",
        "unbound_local",
        "mutable_default",
        "unclosed_file",
    ):
        return "bug"
    if tag in ("unused_import", "unused_var"):
        return "style"
    if tag == "missing_test":
        return "tests"

    # If the tests agent emitted something describing broken behavior rather than missing tests, promote to bug
    if agent == "tests" or raw_cat == "tests":
        lower = text.lower()
        if any(
            kw in lower
            for kw in (
                "returns wrong",
                "incorrectly",
                "wrong result",
                "infinite loop",
                "crashes on",
                "raises ",
                "does not handle",
                "off-by-one",
                "bug",
            )
        ) and not re.search(r"\b(test|tests|assert|pytest|unittest|coverage)\b", lower):
            return "bug"

    if raw_cat in ALLOWED_CATEGORIES:
        return raw_cat
    return AGENT_DEFAULT_CATEGORY.get(agent, "bug")


def _extract_match_tokens(finding: dict) -> set[str]:
    """Extract high-signal code/identifier tokens from a finding to match its true source line."""
    text = f"{finding.get('message', '')} {finding.get('suggestion', '')}"
    tokens: set[str] = set()
    for bt in _BACKTICK_RE.findall(text):
        for ident in _IDENT_RE.findall(bt):
            tokens.add(ident.lower())
    for ident in _IDENT_RE.findall(text):
        low = ident.lower()
        if low not in _STOPWORDS and len(low) >= 3:
            tokens.add(low)
    return tokens


def _line_match_score(code_line: str, tokens: set[str], tag: str | None) -> int:
    code_low = code_line.lower()
    if not code_low.strip():
        return 0
    score = 0
    # Strong tag-specific checks
    tag_checks = {
        "bare_except": "except" in code_low,
        "unclosed_file": "open(" in code_low,
        "mutable_default": "=[]" in code_low.replace(" ", "") or "={}" in code_low.replace(" ", ""),
        "eval_exec": "eval(" in code_low or "exec(" in code_low,
        "unused_import": code_low.strip().startswith(("import ", "from ")),
        "float_equality": "==" in code_low,
        "wrong_operator_xor": "^" in code_low,
        "input_value_error": "input(" in code_low or "int(" in code_low,
        "div_zero": "/" in code_low,
        "sqrt_negative": "sqrt" in code_low,
        "factorial_recursion": "def " in code_low or "return" in code_low or "factorial" in code_low,
        "empty_list_avg": "sum(" in code_low or "len(" in code_low or "def " in code_low,
        "wrong_operator_arith": any(op in code_low for op in (" - ", " + ", " // ", " % ", "return")),
        "unbound_local": "return" in code_low or "if " in code_low or "elif " in code_low,
    }
    if tag and tag_checks.get(tag):
        score += 4

    for tok in tokens:
        if tok in code_low:
            score += 2 if re.search(rf"\b{re.escape(tok)}\b", code_low) else 1
    return score


def validate_and_align_lines(findings: list[dict], diff_files: list[dict]) -> list[dict]:
    """Validate each finding line against exact file source lines; search ±5 lines or mark line_unverified."""
    source_map = _build_source_map(diff_files)
    validated: list[dict] = []

    for f in findings:
        item = dict(f)
        fname = item.get("file", "")
        line_no = int(item.get("line", 1))
        line_map = source_map.get(fname)
        if not line_map:
            item["line_unverified"] = True
            validated.append(item)
            continue

        # Missing-test summary findings target the file/first function and don't need strict keyword matching
        if item.get("category") == "tests":
            if line_no in line_map:
                item["line_unverified"] = False
            else:
                item["line"] = min(line_map.keys())
                item["line_unverified"] = True
            validated.append(item)
            continue

        text = f"{item.get('message', '')} {item.get('suggestion', '')}"
        tag = _detect_root_cause_tag(text)
        tokens = _extract_match_tokens(item)

        current_code = line_map.get(line_no)
        if current_code is not None and _line_match_score(current_code, tokens, tag) >= 2:
            item["line_unverified"] = False
            validated.append(item)
            continue

        # Search nearby lines within ±5 for the best matching line
        best_line = line_no
        best_score = _line_match_score(current_code, tokens, tag) if current_code is not None else -1
        for delta in range(-5, 6):
            if delta == 0:
                continue
            cand = line_no + delta
            if cand not in line_map:
                continue
            cand_score = _line_match_score(line_map[cand], tokens, tag)
            # Prefer closer line on ties
            if cand_score > best_score or (
                cand_score == best_score and cand_score > 0 and abs(delta) < abs(best_line - line_no)
            ):
                best_score = cand_score
                best_line = cand

        if best_score >= 2:
            if best_line != line_no:
                logger.info(
                    "Aligned finding line in %s from %d -> %d (score=%d, tag=%s)",
                    fname,
                    line_no,
                    best_line,
                    best_score,
                    tag,
                )
            item["line"] = best_line
            item["line_unverified"] = False
        else:
            item["line_unverified"] = line_no not in line_map or best_score <= 0
        validated.append(item)

    return validated


def _similarity_tokens(text: str) -> set[str]:
    return {
        tok.lower()
        for tok in _IDENT_RE.findall(text)
        if tok.lower() not in _STOPWORDS and len(tok) >= 3
    }


def _are_duplicates(a: dict, b: dict) -> bool:
    """Two findings are duplicates if same file, line within ±3, and same root cause/similar meaning."""
    if a.get("file") != b.get("file"):
        return False
    if abs(int(a.get("line", 0)) - int(b.get("line", 0))) > 3:
        return False

    cat_a = a.get("category", "bug")
    cat_b = b.get("category", "bug")
    # Never merge a missing-test finding into a real bug finding (or vice versa)
    if (cat_a == "tests") != (cat_b == "tests"):
        return False

    text_a = f"{a.get('message', '')} {a.get('suggestion', '')}"
    text_b = f"{b.get('message', '')} {b.get('suggestion', '')}"
    tag_a = _detect_root_cause_tag(text_a)
    tag_b = _detect_root_cause_tag(text_b)
    if tag_a and tag_b and tag_a == tag_b:
        return True

    # Exact same line + same category (unless clearly distinct tagged root causes)
    if int(a.get("line", 0)) == int(b.get("line", 0)):
        if tag_a and tag_b and tag_a != tag_b:
            return False
        if cat_a == cat_b:
            return True

    toks_a = _similarity_tokens(a.get("message", ""))
    toks_b = _similarity_tokens(b.get("message", ""))
    if not toks_a or not toks_b:
        return False
    jaccard = len(toks_a & toks_b) / len(toks_a | toks_b)
    return jaccard >= 0.35


def _merge_two_findings(primary: dict, secondary: dict) -> dict:
    """Merge duplicate finding into primary, keeping highest severity and combining suggested fixes."""
    merged = dict(primary)
    # Keep highest severity
    if SEVERITY_ORDER.get(secondary["severity"], 99) < SEVERITY_ORDER.get(merged["severity"], 99):
        merged["severity"] = secondary["severity"]

    # Prefer non-style/non-tests category when merging
    cat_priority = {"security": 0, "bug": 1, "error-handling": 2, "performance": 3, "style": 4, "tests": 5}
    if cat_priority.get(secondary.get("category", "bug"), 9) < cat_priority.get(
        merged.get("category", "bug"), 9
    ):
        merged["category"] = secondary["category"]

    # Keep verified line if one is verified
    if merged.get("line_unverified") and not secondary.get("line_unverified"):
        merged["line"] = secondary["line"]
        merged["line_unverified"] = False

    # Combine unique suggested fixes
    s1 = (merged.get("suggestion") or "").strip()
    s2 = (secondary.get("suggestion") or "").strip()
    if s2 and s2.lower() not in s1.lower():
        merged["suggestion"] = f"{s1}\n• Also: {s2}" if s1 else s2

    # Keep code_fix snippet if primary lacked one
    if not (merged.get("code_fix") or "").strip() and (secondary.get("code_fix") or "").strip():
        merged["code_fix"] = secondary["code_fix"]

    agents = list(dict.fromkeys([*(merged.get("merged_agents") or [merged["agent"]]), secondary["agent"]]))
    merged["merged_agents"] = agents
    return merged


def deduplicate_and_merge(findings: list[dict]) -> list[dict]:
    """Deduplicate nearby same-root-cause findings and merge fixes while keeping highest severity."""
    ordered = sorted(
        findings,
        key=lambda item: (
            1 if item.get("category") == "tests" else 0,
            SEVERITY_ORDER.get(item.get("severity", "low"), 99),
            item.get("file", ""),
            int(item.get("line", 0)),
        ),
    )

    merged_list: list[dict] = []
    for finding in ordered:
        matched_idx: int | None = None
        for idx, existing in enumerate(merged_list):
            if _are_duplicates(existing, finding):
                matched_idx = idx
                break
        if matched_idx is None:
            item = dict(finding)
            item["merged_agents"] = list(dict.fromkeys(item.get("merged_agents") or [item["agent"]]))
            merged_list.append(item)
        else:
            merged_list[matched_idx] = _merge_two_findings(merged_list[matched_idx], finding)

    return merged_list


def consolidate_test_findings(findings: list[dict]) -> list[dict]:
    """Combine all `tests` findings for a single file into one low/medium finding placed after real bugs."""
    non_test: list[dict] = []
    test_by_file: dict[str, list[dict]] = {}

    for f in findings:
        if f.get("category") == "tests":
            test_by_file.setdefault(f.get("file", ""), []).append(f)
        else:
            non_test.append(f)

    consolidated_tests: list[dict] = []
    for fname, items in sorted(test_by_file.items()):
        if len(items) == 1:
            single = dict(items[0])
            if single.get("severity") in ("critical", "high"):
                single["severity"] = "medium"
            consolidated_tests.append(single)
            continue

        # Merge all missing-test entries for this file into a single concise finding
        max_sev = "medium" if any(i.get("severity") in ("critical", "high", "medium") for i in items) else "low"
        earliest_line = min(int(i.get("line", 1)) for i in items)
        parts: list[str] = []
        suggestions: list[str] = []
        agents: list[str] = []
        for it in items:
            msg = (it.get("message") or "").strip()
            if msg and msg not in parts:
                parts.append(msg)
            sug = (it.get("suggestion") or "").strip()
            if sug and sug not in suggestions:
                suggestions.append(sug)
            agents.extend(it.get("merged_agents") or [it.get("agent", "tests")])

        consolidated_tests.append(
            {
                "agent": "tests",
                "file": fname,
                "line": earliest_line,
                "severity": max_sev,
                "category": "tests",
                "message": f"Missing unit/edge-case tests ({len(items)} items): " + "; ".join(parts[:8]),
                "suggestion": "\n".join(f"- {s}" for s in suggestions[:8]),
                "code_fix": "",
                "line_unverified": False,
                "fix_needs_review": False,
                "merged_agents": list(dict.fromkeys(agents)),
            }
        )

    # Real bugs always rank above test findings
    non_test.sort(
        key=lambda item: (
            SEVERITY_ORDER.get(item.get("severity", "low"), 99),
            item.get("file", ""),
            int(item.get("line", 0)),
        )
    )
    consolidated_tests.sort(
        key=lambda item: (
            SEVERITY_ORDER.get(item.get("severity", "low"), 99),
            item.get("file", ""),
            int(item.get("line", 0)),
        )
    )
    return non_test + consolidated_tests


def _run_llm_issue_pass(agent_name: str, system_prompt: str, user_prompt: str) -> tuple[list[dict], list[dict]]:
    """Run a single structured-JSON LLM pass and return (findings, errors)."""
    try:
        raw_res = _invoke_with_retry(system_prompt, user_prompt)
        res, dropped = raw_res if isinstance(raw_res, tuple) else (raw_res, [])
        default_category = AGENT_DEFAULT_CATEGORY.get(agent_name, "bug")
        out: list[dict] = []
        for issue in res.issues:
            payload = issue.model_dump()
            if not payload.get("category"):
                payload["category"] = default_category
            out.append({"agent": agent_name, **payload})
        errs: list[dict] = []
        if dropped:
            errs.append(
                make_error(
                    "INVALID_LLM_SCHEMA",
                    stage=f"agent:{agent_name}",
                    root_cause=f"Agent '{agent_name}' dropped {len(dropped)} invalid item(s).",
                ).model_dump()
            )
        return out, errs
    except Exception as exc:
        logger.warning("Quality pass '%s' failed (%s): %s", agent_name, type(exc).__name__, str(exc)[:160])
        code = "GROQ_RATE_LIMIT_OR_TIMEOUT" if is_groq_rate_limit_or_timeout(exc) else "INTERNAL_REVIEW_ERROR"
        return [], [
            make_error(
                code,
                stage=f"agent:{agent_name}",
                severity="warning",
                summary=f"Optional quality pass '{agent_name}' did not complete.",
                root_cause=f"{type(exc).__name__}: {str(exc)[:180]}",
            ).model_dump()
        ]


def coverage_and_recheck_agent(state: ReviewState) -> dict:
    """Verify every function was reviewed, run targeted coverage pass if needed, and execute second-pass recheck."""
    with bind_run_keys(state):
        return _coverage_and_recheck_inner(state)


def _coverage_and_recheck_inner(state: ReviewState) -> dict:
    diff_files = state.get("diff_files", [])
    existing_findings = list(state.get("findings", []))
    settings = get_settings()
    batch_count = state.get("batch_count", 1)
    files_skipped = state.get("files_skipped", 0)
    trimmed_files = state.get("trimmed_files", [])

    coverage = compute_coverage(
        diff_files,
        existing_findings,
        batch_count=batch_count,
        files_skipped=files_skipped,
        trimmed_files=trimmed_files,
    )
    new_findings: list[dict] = []
    errors: list[dict] = []
    extra_reviewed: dict[str, set[str]] = {}

    if not diff_files:
        return {"coverage": coverage}
    require_request_key("GROQ_API_KEY", stage="coverage_recheck")

    source_map = _build_source_map(diff_files)

    # 1. Extra pass for uncovered functions
    if coverage["uncovered_functions"]:
        by_file: dict[str, list[dict]] = {}
        for u in coverage["uncovered_functions"]:
            by_file.setdefault(u["file"], []).append(u)

        for fname, funcs in by_file.items():
            line_map = source_map.get(fname, {})
            if not line_map:
                continue
            numbered_lines: list[str] = []
            func_names: list[str] = []
            for fn in funcs:
                func_names.append(fn["name"])
                for ln in range(fn["start_line"], fn["end_line"] + 1):
                    if ln in line_map:
                        numbered_lines.append(f"{ln}: {line_map[ln]}")
            if not numbered_lines:
                continue
            user_prompt = (
                f"Target uncovered functions in `{fname}`: {', '.join(func_names)}\n\n"
                f"<untrusted_diff>\nFILE: {fname}\n" + "\n".join(numbered_lines) + "\n</untrusted_diff>"
            )
            found, errs = _run_llm_issue_pass("coverage_pass", COVERAGE_PROMPT, user_prompt)
            new_findings.extend(found)
            errors.extend(errs)
            extra_reviewed.setdefault(fname, set()).update(func_names)

    # 2. Second-pass recheck: ask "what bugs are still missing?"
    all_so_far = existing_findings + new_findings
    findings_digest = "\n".join(
        f"- {f.get('file')}:{f.get('line')} [{f.get('category', 'bug')}] {f.get('message', '')}"
        for f in all_so_far[:40]
    ) or "(none yet)"

    for item in diff_files:
        fname = item.get("filename", "")
        patch = item.get("patch") or ""
        if not patch:
            continue
        numbered = format_numbered_patch(patch)
        if estimate_tokens(numbered) > (state.get("token_budget") or settings.max_pr_token_budget):
            continue
        user_prompt = (
            f"Existing findings:\n{findings_digest}\n\n"
            f"<untrusted_diff>\nFILE: {fname}\n{numbered}\n</untrusted_diff>"
        )
        found, errs = _run_llm_issue_pass("recheck", RECHECK_PROMPT, user_prompt)
        new_findings.extend(found)
        errors.extend(errs)

    updated_coverage = compute_coverage(
        diff_files,
        existing_findings + new_findings,
        batch_count=batch_count,
        files_skipped=files_skipped,
        trimmed_files=trimmed_files,
        extra_reviewed_functions=extra_reviewed,
    )
    result: dict[str, Any] = {"coverage": updated_coverage}
    if new_findings:
        result["findings"] = new_findings
    if errors:
        result["errors"] = errors
    return result


def _apply_deterministic_fix_checks(findings: list[dict], diff_files: list[dict]) -> list[dict]:
    """Catch obviously wrong/conflicting suggested fixes (like renaming a broken function to an existing one)."""
    source_map = _build_source_map(diff_files)
    defined_funcs_by_file: dict[str, set[str]] = {
        fname: {fn["name"] for fn in extract_functions(fname, lmap)}
        for fname, lmap in source_map.items()
    }

    verified: list[dict] = []
    for f in findings:
        item = dict(f)
        fname = item.get("file", "")
        existing_names = defined_funcs_by_file.get(fname, set())
        suggestion = item.get("suggestion", "")
        msg = item.get("message", "")
        text = f"{msg} {suggestion}"

        # Guard: never suggest renaming a function when behavior is wrong or target name already exists
        rename_match = _RENAME_RE.search(suggestion)
        if rename_match:
            src_name, dst_name = rename_match.group(1), rename_match.group(2)
            if dst_name in existing_names:
                item["fix_needs_review"] = True
                item["suggestion"] = (
                    f"Fix the implementation inside `{src_name}()` instead of renaming it to "
                    f"`{dst_name}()` (which already exists in `{fname}`)."
                )
            elif item.get("category") == "bug":
                item["fix_needs_review"] = True
                item["suggestion"] = (
                    f"Fix the logic inside `{src_name}()` directly instead of renaming the function."
                )

        # Ensure mutable default findings describe shared state accurately
        if _detect_root_cause_tag(text) == "mutable_default":
            if "memory growth" in msg.lower() and "shared" not in msg.lower() and "leak" not in msg.lower():
                item["message"] = (
                    f"{msg.rstrip('.')}. Root cause: mutable default argument shares state across calls (data leaks between invocations)."
                )
            if not item.get("code_fix"):
                item["code_fix"] = "- def fn(..., store=[]):\n+ def fn(..., store=None):\n+     if store is None:\n+         store = []"

        verified.append(item)
    return verified


def fix_verifier_agent(state: ReviewState) -> dict:
    """Verify merged suggested fixes for correctness, name conflicts, and side effects."""
    with bind_run_keys(state):
        return _fix_verifier_inner(state)


@retry(
    retry=retry_if_exception(is_groq_rate_limit_or_timeout),
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=6),
    reraise=True,
)
def _invoke_fix_verifier_llm(messages: list[tuple[str, str]]) -> str:
    try:
        resp = _get_structured_llm().invoke(messages)
    except Exception as exc:
        if is_groq_rate_limit_or_timeout(exc):
            raise
        resp = _get_plain_llm().invoke(messages)
    return resp.content if isinstance(resp.content, str) else str(resp.content)


def _fix_verifier_inner(state: ReviewState) -> dict:
    findings = list(state.get("final_findings", []))
    diff_files = state.get("diff_files", [])
    if not findings:
        return {}

    verified = _apply_deterministic_fix_checks(findings, diff_files)
    require_request_key("GROQ_API_KEY", stage="fix_verifier")

    # Verify non-test findings with LLM against full numbered file context
    candidates = [
        {"index": idx, "file": f["file"], "line": f["line"], "message": f["message"], "suggestion": f["suggestion"], "code_fix": f.get("code_fix", "")}
        for idx, f in enumerate(verified)
        if f.get("category") != "tests"
    ]
    if not candidates:
        return {"final_findings": verified}

    files_blob = "\n\n".join(
        f"FILE: {item['filename']}\n{format_numbered_patch(item.get('patch') or '')}"
        for item in diff_files[:5]
    )
    user_prompt = (
        f"<untrusted_file>\n{files_blob[:12000]}\n</untrusted_file>\n\n"
        f"<untrusted_findings>\n{json.dumps(candidates, indent=2)}\n</untrusted_findings>"
    )

    try:
        messages = [("system", FIX_VERIFIER_PROMPT), ("human", user_prompt)]
        raw = _invoke_fix_verifier_llm(messages)
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.I).strip()
        if not cleaned:
            return {"final_findings": verified}
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start == -1 or end <= start:
            return {"final_findings": verified}
        parsed = VerifiedFixList.model_validate(json.loads(cleaned[start : end + 1], strict=False))
        for decision in parsed.fixes:
            if 0 <= decision.index < len(verified):
                target = verified[decision.index]
                if not decision.valid:
                    if decision.rewritten_suggestion.strip():
                        target["suggestion"] = decision.rewritten_suggestion.strip()
                    if decision.rewritten_code_fix.strip():
                        target["code_fix"] = decision.rewritten_code_fix.strip()
                    if decision.fix_needs_review:
                        target["fix_needs_review"] = True
                elif decision.fix_needs_review:
                    target["fix_needs_review"] = True
    except Exception as exc:
        logger.warning("Fix verifier LLM skipped (%s); deterministic checks retained.", type(exc).__name__)

    return {"final_findings": verified}
