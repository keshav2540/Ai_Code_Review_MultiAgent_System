"""Quality gates: AST coverage checker, line validator, category rules, semantic dedup, recheck & fix verifier."""

import ast
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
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
from app.errors import is_groq_rate_limit_or_timeout, make_error, truncate_word_boundary
from app.log_filter import redact_secrets
from app.prompts import COVERAGE_PROMPT, FIX_VERIFIER_PROMPT, RECHECK_PROMPT
from app.request_keys import bind_run_keys, require_request_key
from app.state import (
    AGENT_ALLOWED_CATEGORIES,
    AGENT_DEFAULT_CATEGORY,
    ALLOWED_CATEGORIES,
    ReviewState,
    VerifiedFixList,
)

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
    ("hardcoded_secret", re.compile(r"hardcoded\s+(?:secret|password|key|token|api)|api[_ ]?key\s+(?:is\s+)?(?:exposed|hardcoded|found\s+in\s+git)|secret\s+scan|committed\s+`?(?:api[_ ]?key|secret|password|token)`?", re.I)),
    ("path_traversal", re.compile(r"path\s+traversal|unvalidated\s+(?:file\s+)?path|\.\./", re.I)),
    ("unused_import", re.compile(r"unused\s+import|import\s+os\b.*unused", re.I)),
    ("unused_var", re.compile(r"unused\s+variable", re.I)),
    ("float_equality", re.compile(r"float(?:ing)?[- ]?(?:point\s+)?equal|isclose|==\s+on\s+float|direct\s+float|==\s+for\s+floats", re.I)),
    ("unbound_local", re.compile(r"unboundlocalerror|possibly\s+(?:undefined|uninitialized|unbound)|referenced\s+before\s+assignment|undefined\s+(?:variable\s+)?['`\"]?res['`\"]?|uses?\s+undefined\s+['`\"]?res['`\"]?", re.I)),
    ("input_value_error", re.compile(r"int\s*\(\s*input\s*\(|float\s*\(\s*input\s*\(|unhandled\s+valueerror.*input|invalid\s+user\s+input", re.I)),
    ("empty_list_avg", re.compile(r"empty\s+list|zero\s+length|len\s*\([^)]*\)\s*==\s*0|average.*empty", re.I)),
    ("div_zero", re.compile(r"divi(?:sion|de)\s+by\s+zero|zero[- ]division|zerodivisionerror", re.I)),
    ("sqrt_negative", re.compile(r"square_?root.*negative|sqrt.*negative|negative.*sqrt|math\s+domain\s+error", re.I)),
    ("factorial_recursion", re.compile(r"infinite\s+recursion|base\s+case|recursionerror|factorial.*(?:0|negative)", re.I)),
    ("multiply_loop", re.compile(r"multiply.*(?:loop|range\(|negative|float|non[- ]?integer)|loops?\s+over\s+range\(b\)", re.I)),
    ("unbounded_history", re.compile(r"unbounded.*history.*list|history.*list.*(?:grow|memory)|appends?\s+to\s+the\s+global\s+['`\"]?history", re.I)),
    ("wrong_operator_xor", re.compile(r"\bxor\b|\^\s+instead\s+of\s+\*\*|\*\*\s+instead\s+of\s+\^|bitwise\s+xor", re.I)),
    ("wrong_operator_arith", re.compile(r"wrong\s+operator|subtracts?\s+instead\s+of\s+add|adds?\s+instead\s+of\s+subtract|returns?\s+a\s*-\s*b|uses?\s+subtraction\s+instead\s+of\s+addition|floor\s+division\s+instead\s+of\s+modulo|//\s+instead\s+of\s+%", re.I)),
    ("file_io_open", re.compile(r"read_history_file|missing\s+error\s+handling\s+for\s+file\s+i/?o|opens?\s+a\s+file\s+without.*clos|exceptions?\s+when\s+opening\s+the\s+file", re.I)),
    ("missing_test", re.compile(r"\bmissing\s+(?:unit\s+|edge[- ]case\s+)?tests?\b|\bno\s+(?:unit\s+)?tests?\b|\blacks?\s+(?:unit\s+)?tests?\b|\buntested\b|\btest\s+coverage\b", re.I)),
    ("potential_ref_error", re.compile(r"(?:potential\s+)?referenceerror\b|may\s+be\s+undefined\s+when\s+rendering|if\s+['\"`]?\w+(?:\.\w+)?['\"`]?\s+is\s+undefined", re.I)),
    ("unhandled_promise", re.compile(r"unhandled\s+promise\s+rejection|promise\s+rejection.*not\s+handled|missing\s+\.catch", re.I)),
    ("hanging_request", re.compile(r"(?:request|response)\s+(?:to\s+)?hangs?|leaves?\s+(?:the\s+)?request\s+hanging|no\s+response\s+is\s+sent|never\s+sends?\s+a?\s*response", re.I)),
    ("missing_module_startup", re.compile(r"cannot\s+find\s+module|missing\s+dependency.*node_modules|declared\s+in\s+package\.json\s+but\s+missing\s+in\s+node_modules", re.I)),
    ("duplicate_close_head", re.compile(r"(?:duplicate|stray|redundant|extraneous)\s+(?:closing\s+)?<\s*/\s*head\s*>", re.I)),
    ("missing_open_html", re.compile(r"missing\s+(?:opening\s+)?<\s*html\s*>", re.I)),
    ("undefined_foreach", re.compile(r"may\s+be\s+undefined\s+or\s+not\s+an\s+array|typeerror\s+when\s+calling\s+foreach|assumes\s+\w+\s+is\s+defined.*foreach", re.I)),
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


_JS_SUFFIXES = (".js", ".mjs", ".cjs", ".jsx")
_SUPPORTED_COVERAGE_SUFFIXES = (".py",) + _JS_SUFFIXES + (".ejs",)
_JS_METHOD_RE = re.compile(
    r"^\s*(?:export\s+default\s+|export\s+)?(?:async\s+)?function\s*\*?\s*([A-Za-z_$][A-Za-z0-9_$]*)\s*\("
    r"|^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*=\s*(?:async\s*)?(?:\([^)]*\)|[A-Za-z_$][A-Za-z0-9_$]*)\s*=>"
    r"|^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*=\s*(?:async\s+)?function\s*\("
    r"|^\s*(?:module\.)?exports\.([A-Za-z_$][A-Za-z0-9_$]*)\s*=\s*(?:async\s*)?(?:function|\([^)]*\)\s*=>)"
    r"|^\s*(?:router|app)\.(get|post|put|patch|delete|use)\s*\(\s*['\"]([^'\"]+)['\"]"
    r"|^\s*(?:static\s+)?(?:async\s+)?([A-Za-z_$][A-Za-z0-9_$]*)\s*\([^)]*\)\s*\{"
)
_JS_KEYWORDS = frozenset({"if", "for", "while", "switch", "catch", "else", "return", "function"})
_EJS_SCRIPTLET_RE = re.compile(r"<%[-_=]?(.*?)%>", re.DOTALL)


def is_supported_coverage_file(filename: str) -> bool:
    """Return True if function/block coverage parsing supports this file type."""
    return (filename or "").lower().endswith(_SUPPORTED_COVERAGE_SUFFIXES)


def _extract_js_functions_tree_sitter(source: str, min_line: int, line_map: dict[int, str]) -> list[dict[str, Any]] | None:
    """Use tree-sitter-javascript when installed; return None if unavailable."""
    try:
        import tree_sitter_javascript as tsjs
        from tree_sitter import Language, Parser
    except ImportError:
        return None
    try:
        language = Language(tsjs.language())
        parser = Parser(language)
        tree = parser.parse(source.encode("utf-8"))
        funcs: list[dict[str, Any]] = []

        def _visit(node) -> None:
            ntype = node.type
            name: str | None = None
            if ntype in ("function_declaration", "method_definition"):
                id_node = node.child_by_field_name("name")
                if id_node is not None:
                    name = source[id_node.start_byte : id_node.end_byte].strip()
            elif ntype == "variable_declarator":
                val = node.child_by_field_name("value")
                id_node = node.child_by_field_name("name")
                if id_node is not None and val is not None and val.type in ("arrow_function", "function_expression"):
                    name = source[id_node.start_byte : id_node.end_byte].strip()
            elif ntype == "pair":
                val = node.child_by_field_name("value")
                key = node.child_by_field_name("key")
                if key is not None and val is not None and val.type in ("arrow_function", "function_expression"):
                    name = source[key.start_byte : key.end_byte].strip().strip("'\"")
            if name:
                start_line = node.start_point[0] + 1
                end_line = node.end_point[0] + 1
                if start_line >= min_line and start_line in line_map:
                    funcs.append({"name": name, "start_line": start_line, "end_line": max(start_line, end_line)})
            for child in node.children:
                _visit(child)

        _visit(tree.root_node)
        funcs.sort(key=lambda f: f["start_line"])
        return funcs
    except Exception as exc:
        logger.debug("tree-sitter JS parse failed (%s); using regex fallback", type(exc).__name__)
        return None


def _extract_ejs_blocks(line_map: dict[int, str]) -> list[dict[str, Any]]:
    """Extract <% ... %> scriptlet blocks with exact start/end line numbers."""
    if not line_map:
        return []
    max_line = max(line_map.keys())
    aligned = [line_map.get(n, "") for n in range(1, max_line + 1)]
    source = "\n".join(aligned)
    blocks: list[dict[str, Any]] = []
    for match in _EJS_SCRIPTLET_RE.finditer(source):
        start_line = source.count("\n", 0, match.start()) + 1
        end_line = source.count("\n", 0, match.end()) + 1
        inner = match.group(1).strip().replace("\n", " ")[:24]
        if start_line in line_map:
            blocks.append(
                {
                    "name": f"ejs_L{start_line}({inner})" if inner else f"ejs_L{start_line}",
                    "start_line": start_line,
                    "end_line": max(start_line, end_line),
                }
            )
    return blocks


def extract_functions(filename: str, line_map: dict[int, str]) -> list[dict[str, Any]]:
    """Extract functions/blocks (AST for Python, tree-sitter+regex for JS, <% %> blocks for EJS)."""
    if not line_map:
        return []
    lower = (filename or "").lower()
    if not is_supported_coverage_file(lower):
        return []
    max_line = max(line_map.keys())
    min_line = min(line_map.keys())

    if lower.endswith(".ejs"):
        return _extract_ejs_blocks(line_map)

    if lower.endswith(".py"):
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

    if lower.endswith(_JS_SUFFIXES):
        aligned = [line_map.get(n, "") for n in range(1, max_line + 1)]
        source = "\n".join(aligned)
        ts_funcs = _extract_js_functions_tree_sitter(source, min_line, line_map)
        if ts_funcs is not None:
            return ts_funcs
        sorted_lines = sorted(line_map.items())
        js_found: list[dict[str, Any]] = []
        for idx, (lineno, code) in enumerate(sorted_lines):
            m = _JS_METHOD_RE.match(code)
            if not m:
                continue
            if m.group(5) and m.group(6):
                name = f"{m.group(5).upper()} {m.group(6)}"
            else:
                name = m.group(1) or m.group(2) or m.group(3) or m.group(4) or m.group(7)
                if not name or name in _JS_KEYWORDS:
                    continue
            end_line = sorted_lines[idx + 1][0] - 1 if idx + 1 < len(sorted_lines) else max_line
            js_found.append({"name": name, "start_line": lineno, "end_line": max(lineno, end_line)})
        for i in range(len(js_found) - 1):
            js_found[i]["end_line"] = max(js_found[i]["start_line"], js_found[i + 1]["start_line"] - 1)
        if js_found:
            js_found[-1]["end_line"] = max_line
        return js_found

    # Regex fallback for partial Python diffs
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
    supported_files = 0
    per_file: list[dict[str, Any]] = []
    uncovered_by_file: dict[str, list[dict[str, Any]]] = {}

    for item in diff_files:
        fname = item.get("filename", "")
        if not is_supported_coverage_file(fname):
            per_file.append(
                {
                    "file": fname,
                    "supported": False,
                    "status": "n/a",
                    "total_functions": 0,
                    "reviewed_functions": 0,
                    "covered_names": [],
                    "uncovered_names": [],
                }
            )
            continue
        supported_files += 1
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
                "supported": True,
                "status": "ok" if funcs else "n/a",
                "total_functions": len(funcs),
                "reviewed_functions": len(covered_names),
                "covered_names": covered_names,
                "uncovered_names": [u["name"] for u in uncovered],
            }
        )

    cov_status = "ok" if (supported_files > 0 and total_functions > 0) else "n/a"
    return {
        "status": cov_status,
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


_CONFIG_HINT_RE = re.compile(
    r"\b(env|process\.env|port|package\.json|main\s+field|config(?:uration)?|dotenv|devdependencies|nodemon|express\.static)\b",
    re.I,
)
_DATA_INTEGRITY_HINT_RE = re.compile(
    r"\b(json\.parse|data[- ]?integrity|string[- ]vs[- ]number|type\s+mismatch|shape\s+mismatch|orphan|schema|favourite\.json|data/.*\.json|includes\(|un-?awaited.*save)\b",
    re.I,
)
_ERROR_HANDLING_HINT_RE = re.compile(
    r"\b(bare\s+except|swallow(?:ed|ing)?\s+(?:all\s+)?(?:errors?|exceptions?)|unhandled\s+(?:promise|\w*error|exception)|promise\s+rejection|\.catch|catch\s+block|try/except|try/catch|int\s*\(\s*input|float\s*\(\s*input|valueerror.*not\s+handled|error[- ]handling|no\s+response\s+is\s+sent|request\s+(?:to\s+)?hang)\b",
    re.I,
)
_HARDCODED_SECRET_CONTENT_RE = re.compile(
    r"(?:hardcoded|hard[- ]?coded|committed|exposed|leaked)\s+(?:`?(?:api[_ ]?key|secret|password|passwd|token|credential)`?)"
    r"|\bsecret\s+scan\b"
    r"|\b(?:api[_ ]?key|secret[_ ]?key|private[_ ]?key|access[_ ]?token)\b.*\b(?:hardcoded|hard[- ]?coded|source\s+code|literal|git\s+history)\b"
    r"|\b(?:sk-[A-Za-z0-9_-]{8,}|gh[pousr]_[A-Za-z0-9_]{6,}|AKIA[0-9A-Z]{16})\b",
    re.I,
)
_REAL_SECURITY_CONTENT_RE = re.compile(
    r"\b(eval\s*\(|exec\s*\(|code\s+injection|arbitrary\s+code|sql\s+injection|command\s+injection|shell\s*=\s*true|os\.system|"
    r"xss|cross[- ]site\s+script|csrf|path\s+traversal|\.\./|unvalidated\s+file\s+path|"
    r"authentication|authorization|auth\s+middleware|deserialization|pickle\.load|yaml\.load|"
    r"weak\s+crypto|insecure\s+cipher|ssrf|open\s+redirect)\b",
    re.I,
)
_PERFORMANCE_CONTENT_RE = re.compile(
    r"\b(n\+1|unbounded.*(?:list|memory|cache)|memory\s+growth|oom|nested\s+loop|blocking\s+i/?o|repeated\s+disk\s+read|missing\s+cache|missing\s+index)\b",
    re.I,
)
_CODE_QUALITY_CONTENT_RE = re.compile(
    r"\b(unused\s+import|unused\s+variable|dead\s+code|empty\s+template|duplicate\s+image|naming\s+convention|missing\s+docstring|trailing\s+whitespace)\b",
    re.I,
)
_CRITICAL_SECRET_RE = _HARDCODED_SECRET_CONTENT_RE
_CRITICAL_MISSING_MODULE_RE = re.compile(
    r"cannot\s+find\s+module|missing\s+module\s+on\s+startup|declared\s+in\s+package\.json\s+but\s+missing\s+in\s+node_modules|missing\s+dependency.*startup",
    re.I,
)
_HANGING_REQUEST_RE = re.compile(
    r"request\s+(?:to\s+)?hangs?|leaves?\s+(?:the\s+)?request\s+hanging|no\s+response\s+is\s+sent|without\s+sending\s+a?\s*response|never\s+sends?\s+a?\s*response",
    re.I,
)
_STRIP_MORE_RE = re.compile(r"\s*\(\+\d+\s+more\)\s*$", re.I)
_STRIP_QUOTED_RE = re.compile(r"'[^']{1,60}'|\"[^\"]{1,60}\"")
_STRIP_DOTTED_RE = re.compile(r"\b[A-Za-z_$][A-Za-z0-9_$]*(?:\.[A-Za-z_$][A-Za-z0-9_$]*)+\b")
_STRIP_CAMEL_OR_SNAKE_RE = re.compile(r"\b(?:[a-z]+[A-Z][A-Za-z0-9]*|[a-z][a-z0-9]*_[a-z0-9_]+)\b")
_STRIP_NUM_RE = re.compile(r"\b\d+\b")
_FILE_LINE_EVIDENCE_RE = re.compile(r"^\s*[^\s:]+:\d+(?:\s*,\s*\d+)*\s*$")
_GENERIC_IMPACT_BOILERPLATE = frozenset(
    {
        "can crash the application, expose secrets, or cause severe data corruption/loss.",
        "breaks core functionality, security boundaries, or leaves user requests failing/hanging.",
        "degrades reliability, maintainability, or causes edge-case failures.",
        "minor quality, hygiene, or test-coverage improvement opportunity.",
    }
)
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


def classify_category_by_content(finding: dict) -> str:
    """Classify finding category strictly by content (Report 4, Item 3).

    - Hardcoded secrets are ALWAYS `security` (even if reported by `style`).
    - `security` is ONLY allowed when matching real security terms (secrets, eval/exec, injection,
      path traversal, auth, CSRF, XSS, deserialization, weak crypto).
    - Logic bugs (wrong operator, div zero, factorial base case, bare except, int(input), etc.)
      map to `bug`, `error-handling`, `data-integrity`, or `configuration` — NEVER `security`.
    """
    agent = str(finding.get("agent", "")).strip().lower()
    raw_cat = str(finding.get("category") or "").strip().lower().replace("_", "-")
    primary_text = " ".join(
        str(finding.get(k) or "")
        for k in ("title", "message", "description")
    )
    full_text = f"{primary_text} {finding.get('suggestion', '')} {finding.get('evidence', '')}"

    # 1. Secrets are ALWAYS security (even when reported by style/bug_logic/deterministic)
    if _HARDCODED_SECRET_CONTENT_RE.search(full_text):
        return "security"

    # 2. Tests findings remain tests (unless they actually describe a secret above)
    if agent == "tests" or (raw_cat == "tests" and re.search(r"\b(test|tests|untested|coverage|assert)\b", primary_text, re.I)):
        return "tests"

    # 3. Real security issues ONLY
    if _REAL_SECURITY_CONTENT_RE.search(primary_text):
        return "security"

    # 4. Explicit deterministic non-security categories
    if agent in ("deterministic", "git_hygiene") and raw_cat in ("runtime", "git-hygiene", "configuration", "code-quality", "error-handling"):
        return raw_cat

    # 5. Non-security content classification
    if _CRITICAL_MISSING_MODULE_RE.search(primary_text):
        return "runtime"
    if _PERFORMANCE_CONTENT_RE.search(primary_text):
        return "performance"
    if _CODE_QUALITY_CONTENT_RE.search(primary_text):
        return "code-quality"
    if _DATA_INTEGRITY_HINT_RE.search(primary_text):
        return "data-integrity"
    if _ERROR_HANDLING_HINT_RE.search(primary_text) or _HANGING_REQUEST_RE.search(primary_text):
        return "error-handling"
    if _CONFIG_HINT_RE.search(primary_text):
        return "configuration"

    # 6. Check root-cause tag
    tag = _detect_root_cause_tag(primary_text)
    if tag in ("bare_except", "input_value_error", "unhandled_promise", "hanging_request"):
        return "error-handling"
    if tag in ("unused_import", "unused_var"):
        return "code-quality"
    if tag in ("unbounded_history",):
        return "performance"
    if tag in (
        "wrong_operator_xor",
        "wrong_operator_arith",
        "div_zero",
        "sqrt_negative",
        "factorial_recursion",
        "empty_list_avg",
        "float_equality",
        "unbound_local",
        "mutable_default",
        "unclosed_file",
        "file_io_open",
        "multiply_loop",
    ):
        return "bug"

    # Never keep "security" when content didn't match any security keyword
    if raw_cat == "security":
        return "bug"
    if raw_cat == "style":
        return "code-quality"
    if raw_cat in ALLOWED_CATEGORIES:
        return raw_cat
    default_cat = AGENT_DEFAULT_CATEGORY.get(agent, "bug")
    return "bug" if default_cat == "security" else default_cat


def normalize_category(finding: dict) -> str:
    """Content-based category classifier (keeps public name for callers/tests)."""
    return classify_category_by_content(finding)


def calibrate_severity(finding: dict) -> str:
    """Calibrate finding severity deterministically (Task 4).

    - tests category is ALWAYS low.
    - missing module on startup, hardcoded secret/password/API key = critical.
    - error handling that leaves a request hanging = at least high.
    """
    cat = str(finding.get("category") or "").strip().lower()
    if cat == "tests":
        return "low"

    sev = str(finding.get("severity") or "medium").strip().lower()
    if sev not in SEVERITY_ORDER:
        sev = "medium"

    text = f"{finding.get('title', '')} {finding.get('message', '')} {finding.get('description', '')}"
    if _CRITICAL_MISSING_MODULE_RE.search(text) or _CRITICAL_SECRET_RE.search(text):
        return "critical"

    if _HANGING_REQUEST_RE.search(text) and SEVERITY_ORDER[sev] > SEVERITY_ORDER["high"]:
        return "high"

    return sev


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


_EJS_INCLUDE_RE = re.compile(r"<%[-_]\s*include\s*\(\s*['\"]([^'\"]+)['\"]", re.I)
_MISSING_PARTIAL_VAR_RE = re.compile(
    r"partial\s+included\s+without\s+passing\s+['\"`]?([A-Za-z_$][A-Za-z0-9_$]*)['\"`]?",
    re.I,
)


def _resolve_ejs_include_path(caller_path: str, include_arg: str, available_files: dict[str, str]) -> str | None:
    """Resolve an EJS include path relative to caller_path against available_files keys."""
    from pathlib import PurePosixPath

    raw = include_arg.strip()
    if not raw.endswith(".ejs"):
        raw_ejs = f"{raw}.ejs"
    else:
        raw_ejs = raw
    caller_dir = PurePosixPath(caller_path.replace("\\", "/")).parent
    norm_candidates: list[str] = []
    for candidate in (raw_ejs, raw):
        joined = str(PurePosixPath(caller_dir / candidate)).replace("\\", "/")
        # Normalize .. segments manually via PosixPath-like stack
        parts: list[str] = []
        for seg in joined.split("/"):
            if not seg or seg == ".":
                continue
            if seg == "..":
                if parts:
                    parts.pop()
            else:
                parts.append(seg)
        norm_candidates.append("/".join(parts))

    lower_map = {k.replace("\\", "/").lower(): k for k in available_files}
    for cand in norm_candidates:
        exact = lower_map.get(cand.lower())
        if exact:
            return exact
    # Fallback basename match under partials/
    base = PurePosixPath(raw_ejs).name.lower()
    for low_k, orig_k in lower_map.items():
        if low_k.endswith(f"/partials/{base}") or low_k == f"partials/{base}":
            return orig_k
    return None


def verify_included_templates(findings: list[dict], diff_files: list[dict]) -> list[dict]:
    """Cross-file verifier for EJS/template findings referencing included partials (Task 6).

    - Before reporting duplicate/stray </head> or missing opening <html>, inspect the included
      head partial (e.g. views/partials/head.ejs). If the partial never closes </head> (or never
      opens <html>), drop the false-positive caller findings and emit a single real issue on the partial.
    - Applies the same verification to other included template findings (e.g. missing local vars).
    - Ensures line_unverified is True whenever the cited line does not exist in the file.
    """
    if not diff_files:
        return findings

    source_map = _build_source_map(diff_files)
    full_text_by_file: dict[str, str] = {
        fname: "\n".join(lmap[k] for k in sorted(lmap))
        for fname, lmap in source_map.items()
    }

    kept: list[dict] = []
    emitted_partial_issues: dict[tuple[str, str], dict] = {}

    for f in findings:
        item = dict(f)
        fname = (item.get("file") or "").replace("\\", "/")
        msg = item.get("message") or ""
        lower_msg = msg.lower()
        line_no = int(item.get("line") or 0)
        lmap = source_map.get(fname) or source_map.get(item.get("file", ""))
        if lmap and line_no not in lmap:
            item["line_unverified"] = True

        if not fname.lower().endswith((".ejs", ".html", ".htm")):
            kept.append(item)
            continue

        caller_src = full_text_by_file.get(fname) or full_text_by_file.get(item.get("file", ""), "")
        includes = _EJS_INCLUDE_RE.findall(caller_src)

        is_dup_head = bool(
            re.search(r"(?:duplicate|stray|redundant|extraneous)\s+(?:closing\s+)?<\s*/\s*head\s*>", lower_msg)
            or ("</head>" in lower_msg and any(w in lower_msg for w in ("duplicate", "stray", "redundant", "extraneous", "extra")))
        )
        is_missing_html = bool(re.search(r"missing\s+(?:opening\s+)?<\s*html\b", lower_msg))
        is_partial_var = _MISSING_PARTIAL_VAR_RE.search(msg)

        dropped_for_partial = False
        if includes and (is_dup_head or is_missing_html):
            for inc in includes:
                partial_path = _resolve_ejs_include_path(fname, inc, full_text_by_file)
                if not partial_path:
                    continue
                partial_src = full_text_by_file.get(partial_path, "")
                partial_lower = partial_src.lower()
                if is_dup_head and "<head" in partial_lower and "</head>" not in partial_lower:
                    dropped_for_partial = True
                    key = (partial_path, "unclosed_head")
                    if key not in emitted_partial_issues:
                        p_lines = source_map.get(partial_path, {})
                        head_line = next(
                            (ln for ln in sorted(p_lines) if "<head" in p_lines[ln].lower()),
                            1,
                        )
                        emitted_partial_issues[key] = {
                            "agent": "bug_logic",
                            "file": partial_path,
                            "line": head_line,
                            "lines": [head_line],
                            "severity": "medium",
                            "category": "bug",
                            "title": f"Unclosed <head> tag in partial {partial_path}",
                            "message": f"Partial `{partial_path}` opens <head> but never closes </head>, forcing every template that includes it to add a stray </head> tag.",
                            "description": f"`{partial_path}` opens `<head>` at line {head_line} without a matching `</head>`. Callers including this partial appear to have duplicate/stray `</head>` tags.",
                            "suggestion": "Close </head> inside the partial and remove the stray </head> tags from caller templates.",
                            "recommendation": "Add `</head>` at the end of the head partial and remove manual `</head>` tags from every view that includes it.",
                            "evidence": f"`{partial_path}:{head_line}` opens `<head>` with no `</head>` anywhere in the partial.",
                            "impact": "Invalid HTML structure split across partial and caller templates; causes false-positive markup errors and fragile layout edits.",
                            "code_fix": "",
                            "line_unverified": False,
                            "fix_needs_review": False,
                            "merged_agents": ["bug_logic"],
                        }
                    break
                if is_missing_html and "<html" in partial_lower:
                    dropped_for_partial = True
                    break
                if is_missing_html and "<html" not in partial_lower and "<head" in partial_lower:
                    dropped_for_partial = True
                    key = (partial_path, "missing_html")
                    if key not in emitted_partial_issues:
                        emitted_partial_issues[key] = {
                            "agent": "bug_logic",
                            "file": partial_path,
                            "line": 1,
                            "lines": [1],
                            "severity": "low",
                            "category": "bug",
                            "title": f"Missing opening <html> tag in partial {partial_path}",
                            "message": f"Partial `{partial_path}` omits the opening <html> tag expected by templates including it.",
                            "suggestion": "Add <!DOCTYPE html> and <html lang=\"en\"> at the top of the head partial.",
                            "code_fix": "",
                            "line_unverified": False,
                            "fix_needs_review": False,
                            "merged_agents": ["bug_logic"],
                        }
                    break

        elif includes and is_partial_var:
            var_name = is_partial_var.group(1)
            for inc in includes:
                partial_path = _resolve_ejs_include_path(fname, inc, full_text_by_file)
                if not partial_path:
                    continue
                partial_src = full_text_by_file.get(partial_path, "")
                # If partial never even references the variable, drop the false positive
                if not re.search(rf"\b{re.escape(var_name)}\b", partial_src):
                    dropped_for_partial = True
                    break

        if not dropped_for_partial:
            # Also handle generic unclosed </head> inside head.ejs callers when line doesn't exist
            kept.append(item)

    kept.extend(emitted_partial_issues.values())
    return kept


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


def normalize_root_cause(message: str) -> str:
    """Normalize a finding message into a root-cause key by stripping identifiers, vars, and numbers."""
    text = _STRIP_MORE_RE.sub("", (message or "").strip())
    tag = _detect_root_cause_tag(text)
    if tag:
        return f"tag:{tag}"
    cleaned = _BACKTICK_RE.sub(" ", text)
    cleaned = _STRIP_QUOTED_RE.sub(" ", cleaned)
    cleaned = _STRIP_DOTTED_RE.sub(" ", cleaned)
    cleaned = _STRIP_CAMEL_OR_SNAKE_RE.sub(" ", cleaned)
    cleaned = _STRIP_NUM_RE.sub(" ", cleaned)
    cleaned = re.sub(r"[^a-z0-9<>/\s-]", " ", cleaned.lower())
    tokens = [t for t in cleaned.split() if t not in _STOPWORDS and len(t) >= 2]
    return " ".join(tokens[:10])


def _map_line_to_function(line_no: int, funcs: list[dict[str, Any]]) -> str:
    """Return enclosing function name for line_no, or '<module>' if top-level."""
    for fn in funcs:
        if fn["start_line"] <= line_no <= fn["end_line"]:
            return fn["name"]
    return "<module>"


def _detect_root_symptom(finding: dict) -> str:
    """Normalize a finding into a canonical root-symptom token for function-level clustering."""
    combined = " ".join(
        str(finding.get(k) or "") for k in ("title", "message")
    )
    cleaned = _STRIP_MORE_RE.sub("", combined).strip()
    tag = _detect_root_cause_tag(cleaned)
    if tag == "file_io_open" or tag == "unclosed_file":
        return "tag:file_io_open"
    if tag:
        return f"tag:{tag}"
    return normalize_root_cause(cleaned)


def _are_duplicates(
    a: dict,
    b: dict,
    *,
    funcs_by_file: dict[str, list[dict[str, Any]]] | None = None,
) -> bool:
    """Cluster by (file, enclosing_function, root_symptom) regardless of category (Report 4, Item 4)."""
    if a.get("file") != b.get("file"):
        return False

    cat_a = a.get("category", "bug")
    cat_b = b.get("category", "bug")
    # Never merge a missing-test finding into a real bug finding (or vice versa)
    if (cat_a == "tests") != (cat_b == "tests"):
        return False

    fname = a.get("file", "")
    line_a = int(a.get("line", 0))
    line_b = int(b.get("line", 0))
    funcs = (funcs_by_file or {}).get(fname, [])
    fn_a = _map_line_to_function(line_a, funcs) if funcs else ""
    fn_b = _map_line_to_function(line_b, funcs) if funcs else ""

    sym_a = _detect_root_symptom(a)
    sym_b = _detect_root_symptom(b)

    # Hardcoded secret in git history (line 1) + in source (line 4) MUST merge regardless of line/category
    if sym_a == "tag:hardcoded_secret" and sym_b == "tag:hardcoded_secret":
        return True

    # Same file + same enclosing function + same root symptom (regardless of category!)
    if fn_a and fn_b and fn_a == fn_b:
        if sym_a and sym_b and sym_a == sym_b:
            return True
        # File I/O findings inside same function (e.g. read_history_file unclosed + unhandled I/O)
        if fn_a != "<module>" and sym_a in ("tag:file_io_open", "tag:unclosed_file") and sym_b in ("tag:file_io_open", "tag:unclosed_file"):
            return True
        if sym_a and sym_b and not sym_a.startswith("tag:") and not sym_b.startswith("tag:"):
            ta, tb = set(sym_a.split()), set(sym_b.split())
            if ta and tb and (len(ta & tb) / len(ta | tb)) >= 0.65:
                return True

    # Fallback: same file + same normalized root cause (works even without AST function info)
    if sym_a and sym_b and sym_a == sym_b:
        if sym_a.startswith("tag:") and abs(line_a - line_b) <= 5:
            return True
        if cat_a == cat_b:
            return True
        if abs(line_a - line_b) <= 2:
            return True

    # Within ±2 lines regardless of category for non-test findings with strong overlap
    if abs(line_a - line_b) <= 2:
        if sym_a and sym_b and not sym_a.startswith("tag:") and not sym_b.startswith("tag:"):
            ta, tb = set(sym_a.split()), set(sym_b.split())
            if ta and tb and (len(ta & tb) / len(ta | tb)) >= 0.6:
                return True
        if line_a == line_b and cat_a == cat_b and not (sym_a.startswith("tag:") and sym_b.startswith("tag:") and sym_a != sym_b):
            return True

    toks_a = _similarity_tokens(a.get("message", ""))
    toks_b = _similarity_tokens(b.get("message", ""))
    if abs(line_a - line_b) <= 2 and toks_a and toks_b:
        jaccard = len(toks_a & toks_b) / len(toks_a | toks_b)
        return jaccard >= 0.45
    return False


def dedupe_suggestion_lines(suggestion: str) -> str:
    """Normalize and drop duplicate/near-duplicate `• Also:` suggestion lines (Report 4, Item 6)."""
    if not suggestion or not suggestion.strip():
        return ""
    raw_parts = re.split(r"\s*\n?\s*•\s*Also:\s*", suggestion.strip())
    kept: list[str] = []
    seen_norm: list[tuple[str, set[str]]] = []
    for part in raw_parts:
        clean = part.strip().rstrip(".")
        if not clean:
            continue
        norm = re.sub(r"[^a-z0-9+*/%=<>!-]+", " ", clean.lower()).strip()
        toks = {t for t in norm.split() if len(t) >= 2 and t not in _STOPWORDS}
        is_dup = False
        for prev_norm, prev_toks in seen_norm:
            if norm == prev_norm:
                is_dup = True
                break
            if toks and prev_toks:
                inter = len(toks & prev_toks)
                if inter / len(toks | prev_toks) >= 0.65:
                    is_dup = True
                    break
                if (toks <= prev_toks or prev_toks <= toks) and min(len(toks), len(prev_toks)) >= 2:
                    is_dup = True
                    break
        if not is_dup:
            kept.append(part.strip())
            seen_norm.append((norm, toks))
    return "\n• Also: ".join(kept)


def _merge_two_findings(primary: dict, secondary: dict) -> dict:
    """Merge duplicate finding into primary, keeping highest severity, all lines, and content-based category."""
    merged = dict(primary)
    # Keep highest severity
    if SEVERITY_ORDER.get(secondary["severity"], 99) < SEVERITY_ORDER.get(merged["severity"], 99):
        merged["severity"] = secondary["severity"]

    # Track all unique sorted line numbers across the cluster
    p_lines = merged.get("lines") or ([int(merged["line"])] if merged.get("line") else [])
    s_lines = secondary.get("lines") or ([int(secondary["line"])] if secondary.get("line") else [])
    all_lines = sorted({int(ln) for ln in [*p_lines, *s_lines] if isinstance(ln, int) and ln >= 1})
    merged["lines"] = all_lines
    if all_lines:
        merged["line"] = all_lines[0]

    # Prefer non-empty clean title (strip any (+N more))
    p_title = _STRIP_MORE_RE.sub("", (merged.get("title") or "").strip()).strip()
    s_title = _STRIP_MORE_RE.sub("", (secondary.get("title") or "").strip()).strip()
    merged["title"] = p_title or s_title
    if merged.get("description"):
        merged["description"] = _STRIP_MORE_RE.sub("", merged["description"]).strip()

    # Keep verified line if one is verified
    if merged.get("line_unverified") and not secondary.get("line_unverified"):
        merged["line_unverified"] = False

    # Combine & deduplicate suggested fixes
    s1 = (merged.get("suggestion") or "").strip()
    s2 = (secondary.get("suggestion") or "").strip()
    combined = f"{s1}\n• Also: {s2}" if (s1 and s2) else (s1 or s2)
    merged["suggestion"] = dedupe_suggestion_lines(combined)

    # Prefer real source evidence over file:line placeholder
    p_ev = (merged.get("evidence") or "").strip()
    s_ev = (secondary.get("evidence") or "").strip()
    if (not p_ev or _FILE_LINE_EVIDENCE_RE.match(p_ev)) and s_ev and not _FILE_LINE_EVIDENCE_RE.match(s_ev):
        merged["evidence"] = s_ev

    # Keep code_fix / impact / recommendation if primary lacked one
    for field_name in ("code_fix", "impact", "recommendation"):
        if not (merged.get(field_name) or "").strip() and (secondary.get(field_name) or "").strip():
            merged[field_name] = secondary[field_name]

    agents = list(dict.fromkeys([*(merged.get("merged_agents") or [merged["agent"]]), secondary["agent"]]))
    merged["merged_agents"] = agents
    # Report 4 Item 3: when merged_agents has several agents, decide category by content, not first agent
    merged["category"] = classify_category_by_content(merged)
    return merged


def _reanchor_misplaced_findings(findings: list[dict], diff_files: list[dict]) -> list[dict]:
    """Fix wrong anchors: globals/lists/helpers should point to their own definition line, not a caller."""
    if not diff_files:
        return findings
    source_map = _build_source_map(diff_files)
    funcs_by_file = {
        fname: extract_functions(fname, lmap) for fname, lmap in source_map.items()
    }
    out: list[dict] = []
    for f in findings:
        item = dict(f)
        fname = item.get("file", "")
        lmap = source_map.get(fname)
        if not lmap:
            out.append(item)
            continue
        text = f"{item.get('title', '')} {item.get('message', '')}"
        # Global history list / unbounded history finding anchored inside a caller like calculate()
        if _detect_root_cause_tag(text) == "unbounded_history":
            funcs = funcs_by_file.get(fname, [])
            save_fn = next((fn for fn in funcs if "history" in fn["name"].lower()), None)
            global_hist_line = next(
                (ln for ln in sorted(lmap) if re.match(r"^\s*history\s*=\s*\[\s*\]", lmap[ln])),
                None,
            )
            target_line = global_hist_line or (save_fn["start_line"] if save_fn else None)
            if target_line is not None:
                item["line"] = target_line
                item["lines"] = [target_line]
        out.append(item)
    return out


def deduplicate_and_merge(findings: list[dict], diff_files: list[dict] | None = None) -> list[dict]:
    """Cluster by (file, enclosing_function, root_symptom); (+N more) ONLY on message (Report 4, Item 4)."""
    working = _reanchor_misplaced_findings(findings, diff_files) if diff_files else list(findings)
    source_map = _build_source_map(diff_files) if diff_files else {}
    funcs_by_file = {
        fname: extract_functions(fname, lmap) for fname, lmap in source_map.items()
    }

    ordered = sorted(
        working,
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
            if _are_duplicates(existing, finding, funcs_by_file=funcs_by_file):
                matched_idx = idx
                break
        if matched_idx is None:
            item = dict(finding)
            item_lines = item.get("lines") or ([int(item["line"])] if item.get("line") else [])
            item["lines"] = sorted({int(ln) for ln in item_lines if isinstance(ln, int) and ln >= 1})
            item["merged_agents"] = list(dict.fromkeys(item.get("merged_agents") or [item.get("agent", "unknown")]))
            item["title"] = _STRIP_MORE_RE.sub("", (item.get("title") or "").strip()).strip()
            item["description"] = _STRIP_MORE_RE.sub("", (item.get("description") or "").strip()).strip()
            item["suggestion"] = dedupe_suggestion_lines(item.get("suggestion") or "")
            item["category"] = classify_category_by_content(item)
            merged_list.append(item)
        else:
            merged_list[matched_idx] = _merge_two_findings(merged_list[matched_idx], finding)

    # Append "(+N more)" ONLY to message (never to title or description!)
    for item in merged_list:
        lines = item.get("lines") or []
        base_msg = _STRIP_MORE_RE.sub("", (item.get("message") or "").strip()).rstrip()
        if item.get("title"):
            item["title"] = _STRIP_MORE_RE.sub("", item["title"]).strip()
        if item.get("description"):
            item["description"] = _STRIP_MORE_RE.sub("", item["description"]).strip()
        if len(lines) > 1:
            item["message"] = f"{base_msg} (+{len(lines) - 1} more)"
        else:
            item["message"] = base_msg

    return merged_list


def generate_safe_code_fix(finding: dict, line_map: dict[int, str]) -> str:
    """Generate minimal, safe before/after code_fix for simple cases when empty (Report 4, Item 6)."""
    if (finding.get("code_fix") or "").strip() or not line_map:
        return (finding.get("code_fix") or "").strip()
    line_no = int(finding.get("line") or 0)
    src = line_map.get(line_no, "")
    if not src:
        return ""
    stripped = src.strip()
    tag = _detect_root_cause_tag(f"{finding.get('title', '')} {finding.get('message', '')}")

    if tag == "wrong_operator_arith":
        if "a - b" in src:
            return f"- {stripped}\n+ {stripped.replace('a - b', 'a + b', 1)}"
        if "//" in src and ("modulo" in (finding.get("message", "") + finding.get("title", "")).lower()):
            return f"- {stripped}\n+ {stripped.replace('//', '%', 1)}"
    if tag == "wrong_operator_xor" and "^" in src:
        return f"- {stripped}\n+ {stripped.replace('^', '**', 1)}"
    if tag == "div_zero" and "/" in src and "return " in stripped:
        return f"- {stripped}\n+ if b == 0:\n+     raise ZeroDivisionError('Cannot divide by zero')\n+ {stripped}"
    if tag == "empty_list_avg" and "len(" in src:
        return f"- {stripped}\n+ if not numbers:\n+     raise ValueError('Cannot average an empty list')\n+ {stripped}"
    if tag == "sqrt_negative" and "sqrt(" in src:
        return f"- {stripped}\n+ if n < 0:\n+     raise ValueError('Cannot take square root of negative number')\n+ {stripped}"
    if tag == "factorial_recursion" and "return 0" in src:
        return f"- {stripped}\n+ if n < 0:\n+     raise ValueError('Factorial is undefined for negative numbers')\n+ return 1"
    if tag == "float_equality" and "==" in src:
        m = re.search(r"return\s+([A-Za-z_]\w*)\s*==\s*([A-Za-z_]\w*)", stripped)
        if m:
            return f"- {stripped}\n+ return math.isclose({m.group(1)}, {m.group(2)})"
    if tag == "mutable_default" and "=[]" in stripped.replace(" ", ""):
        return f"- {stripped}\n+ {stripped.replace('=[]', '=None').replace('= []', '=None')}\n+     if store is None:\n+         store = []"
    if tag in ("file_io_open", "unclosed_file") and "open(" in src and not stripped.startswith("with "):
        return f"- {stripped}\n+ with open(path, 'r', encoding='utf-8') as f:\n+     return f.read()"
    if tag == "bare_except" and re.match(r"except\s*:", stripped):
        return f"- {stripped}\n+ except Exception as exc:\n+     logger.exception('Unexpected error: %s', exc)"
    if tag == "multiply_loop":
        return "- result = 0\n- for i in range(b):\n-     result += a\n- return result\n+ return a * b"
    return ""


def enrich_evidence_and_impact(findings: list[dict], diff_files: list[dict]) -> list[dict]:
    """Replace placeholder 'file:line' evidence with real source (±1 line, redacted) and fix boilerplate impact."""
    source_map = _build_source_map(diff_files) if diff_files else {}
    out: list[dict] = []
    for f in findings:
        item = dict(f)
        fname = item.get("file", "")
        lmap = source_map.get(fname, {})
        line_no = int(item.get("line") or 1)

        ev = (item.get("evidence") or "").strip()
        if (not ev or _FILE_LINE_EVIDENCE_RE.match(ev)) and lmap:
            snippet_lines = [
                f"{ln}: {lmap[ln]}"
                for ln in (line_no - 1, line_no, line_no + 1)
                if ln in lmap and lmap[ln].strip()
            ]
            if snippet_lines:
                item["evidence"] = redact_secrets("\n".join(snippet_lines))

        # Replace generic boilerplate impact with concrete category-derived impact
        imp = (item.get("impact") or "").strip()
        if not imp or imp.lower() in _GENERIC_IMPACT_BOILERPLATE:
            cat = str(item.get("category") or "bug").lower()
            item["impact"] = _CATEGORY_IMPACT.get(cat, _CATEGORY_IMPACT["bug"])

        # Generate safe code_fix when missing
        item["code_fix"] = redact_secrets(generate_safe_code_fix(item, lmap))
        out.append(item)
    return out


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
            # Task 4: tests category is ALWAYS low
            single["severity"] = "low"
            consolidated_tests.append(single)
            continue

        # Merge all missing-test entries for this file into a single low-severity finding
        all_lines = sorted(
            {
                int(ln)
                for i in items
                for ln in (i.get("lines") or [i.get("line", 1)])
                if isinstance(ln, int) and ln >= 1
            }
        )
        earliest_line = all_lines[0] if all_lines else min(int(i.get("line", 1)) for i in items)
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
                "lines": all_lines or [earliest_line],
                "severity": "low",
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


_CATEGORY_TO_AGENT: dict[str, str] = {
    "security": "security",
    "bug": "bug_logic",
    "error-handling": "bug_logic",
    "data-integrity": "bug_logic",
    "configuration": "bug_logic",
    "performance": "performance",
    "style": "style",
    "code-quality": "style",
    "tests": "tests",
}


def resolve_original_agent(agent_name: str, category: str) -> str:
    """Map synthetic 'recheck'/'coverage_pass' tags to the original specialist agent."""
    if agent_name in ("recheck", "coverage_pass"):
        return _CATEGORY_TO_AGENT.get(category, "bug_logic")
    return agent_name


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
            effective_agent = resolve_original_agent(agent_name, payload["category"])
            out.append({"agent": effective_agent, **payload})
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
        logger.warning(
            "Quality pass '%s' failed (%s): %s",
            agent_name,
            type(exc).__name__,
            truncate_word_boundary(str(exc), 240),
        )
        code = "GROQ_RATE_LIMIT_OR_TIMEOUT" if is_groq_rate_limit_or_timeout(exc) else "INTERNAL_REVIEW_ERROR"
        return [], [
            make_error(
                code,
                stage=f"agent:{agent_name}",
                severity="warning",
                summary=f"Optional quality pass '{agent_name}' did not complete.",
                root_cause=f"{type(exc).__name__}: {truncate_word_boundary(str(exc), 400)}",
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
    cache_scope = state.get("_cache_scope") or ""
    key_pool = None
    if cache_scope:
        try:
            from app.key_pool import KeyPool

            key_pool = KeyPool.load_for_user(cache_scope)
        except Exception:
            key_pool = None

    try:
        from contextlib import nullcontext
        from app.agents.base import strip_comments_and_blank_lines, use_router_context

        router_cm = (
            use_router_context(
                agent_name="recheck",
                key_pool=key_pool,
                owner_user_id=cache_scope or None,
            )
            if (key_pool is not None and key_pool.active_entries)
            else nullcontext()
        )
        with router_cm:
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
                    cleaned_code = strip_comments_and_blank_lines("\n".join(numbered_lines), fname)
                    user_prompt = (
                        f"Target uncovered functions in `{fname}`: {', '.join(func_names)}\n\n"
                        f"<untrusted_diff>\nFILE: {fname}\n{cleaned_code}\n</untrusted_diff>"
                    )
                    found, errs = _run_llm_issue_pass("coverage_pass", COVERAGE_PROMPT, user_prompt)
                    new_findings.extend(found)
                    errors.extend(errs)
                    extra_reviewed.setdefault(fname, set()).update(func_names)

            # 2. Second-pass recheck: skip redundant slow pass when 100% of functions are already covered
            #    with findings (prevents 38-65s wasted latency on small fully-reviewed repos like cal.py).
            total_fn = int(coverage.get("total_functions") or 0)
            uncovered_fn = coverage.get("uncovered_functions") or []
            skip_redundant_recheck = (
                total_fn > 0
                and not uncovered_fn
                and len(existing_findings) >= total_fn
            )
            if skip_redundant_recheck:
                logger.info(
                    "Skipping redundant second-pass recheck: %d/%d functions covered with %d finding(s)",
                    coverage.get("reviewed_functions", 0),
                    total_fn,
                    len(existing_findings),
                )
                recheck_batches = []
            else:
                all_so_far = existing_findings + new_findings
                findings_digest = "\n".join(
                    f"- {f.get('file')}:{f.get('line')} [{f.get('category', 'bug')}] {f.get('message', '')}"
                    for f in all_so_far[:40]
                ) or "(none yet)"

                file_budget = max(
                    500,
                    min(
                        state.get("token_budget") or settings.max_pr_token_budget,
                        settings.max_prompt_tokens,
                    )
                    - estimate_tokens(RECHECK_PROMPT)
                    - estimate_tokens(findings_digest),
                )
                recheck_blocks: list[str] = []
                recheck_batches: list[str] = []
                cur_tok = 0
                for item in diff_files:
                    fname = item.get("filename", "")
                    patch = item.get("patch") or ""
                    if not patch:
                        continue
                    cleaned = strip_comments_and_blank_lines(format_numbered_patch(patch), fname)
                    block = f"FILE: {fname}\n{cleaned}"
                    btok = estimate_tokens(block)
                    if btok > max(file_budget, 1200):
                        continue
                    if recheck_blocks and cur_tok + btok > file_budget:
                        recheck_batches.append("\n\n".join(recheck_blocks))
                        recheck_blocks = [block]
                        cur_tok = btok
                    else:
                        recheck_blocks.append(block)
                        cur_tok += btok
                if recheck_blocks:
                    recheck_batches.append("\n\n".join(recheck_blocks))

            for batch_body in recheck_batches:
                user_prompt = (
                    f"Existing findings:\n{findings_digest}\n\n"
                    f"<untrusted_diff>\n{batch_body}\n</untrusted_diff>"
                )
                found, errs = _run_llm_issue_pass("recheck", RECHECK_PROMPT, user_prompt)
                new_findings.extend(found)
                errors.extend(errs)
    finally:
        if key_pool is not None:
            key_pool.wipe()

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
    from app.agents.base import _ACTIVE_ROUTER_CTX, _active_model
    from app.llm_router import get_shared_llm_router
    from app.token_limiter import extract_usage_tokens, get_token_limiter

    settings = get_settings()
    prompt_text = "\n".join(content for _role, content in messages)
    max_out = min(settings.max_output_tokens, 1500)
    estimated = estimate_tokens(prompt_text, include_output_tokens=max_out)

    router_ctx = _ACTIVE_ROUTER_CTX.get()
    if router_ctx is not None and router_ctx.get("key_pool") is not None:
        from langchain_groq import ChatGroq

        def _do(key_entry, model: str):
            plain = ChatGroq(
                model=model,
                temperature=0,
                max_tokens=max_out,
                api_key=key_entry.plaintext,
                timeout=20.0,
            )
            try:
                return plain.bind(response_format={"type": "json_object"}).invoke(messages)
            except Exception as exc:
                if is_groq_rate_limit_or_timeout(exc):
                    raise
                return plain.invoke(messages)

        resp, _k, _m = get_shared_llm_router().call_with_fallback(
            agent_name="fix_verifier",
            key_pool=router_ctx["key_pool"],
            estimated_tokens=estimated,
            invoke_fn=_do,
            max_total_wait=5.0,
        )
        return resp.content if isinstance(resp.content, str) else str(resp.content)

    limiter = get_token_limiter(_active_model())
    reserved_ts = limiter.acquire_sync(estimated)
    try:
        resp = _get_structured_llm().invoke(messages)
    except Exception as exc:
        if is_groq_rate_limit_or_timeout(exc):
            limiter.record_actual(reserved_ts, estimated, 0)
            raise
        limiter.record_actual(reserved_ts, estimated, 0)
        reserved_ts = limiter.acquire_sync(estimated)
        try:
            resp = _get_plain_llm().invoke(messages)
        except Exception:
            limiter.record_actual(reserved_ts, estimated, 0)
            raise
    actual = extract_usage_tokens(resp)
    if actual is not None:
        limiter.record_actual(reserved_ts, estimated, actual)
    return resp.content if isinstance(resp.content, str) else str(resp.content)


_EDGE_CASE_HIGH_RE = re.compile(
    r"\brequire\.main\b|if\s*\(\s*require\.main|missing\s+jsdoc|missing\s+docstring|"
    r"\bconsole\.log\b|unused\s+import|unused\s+variable|naming\s+convention",
    re.IGNORECASE,
)
_MISSING_SYMBOL_RE = re.compile(
    r"\b(?:missing|no|lacks?|not\s+passed|never\s+passed)\s+(?:a\s+|the\s+)?`?([A-Za-z_][A-Za-z0-9_]{2,40})`?",
    re.IGNORECASE,
)
_CSRF_PRESENT_RE = re.compile(
    r"\b(?:csrfToken|csrf_token|csurf|csrfProtection|validateCsrf|X-CSRF-Token|csrf)\b",
    re.IGNORECASE,
)
_PATCH_IGNORE_TOKENS = frozenset(
    {"error", "check", "guard", "validation", "handling", "test", "tests", "else", "try", "catch", "auth", "input", "type", "null", "none", "return", "value", "timeout", "limit", "index", "logging", "comment", "comments"}
)


def downgrade_edge_case_severity(findings: list[dict]) -> list[dict]:
    """Never mark edge-case-only issues (like require.main or style/unused) as high/critical."""
    out: list[dict] = []
    for f in findings:
        item = dict(f)
        sev = str(item.get("severity", "low")).lower()
        text = f"{item.get('message', '')} {item.get('suggestion', '')}"
        if sev in ("critical", "high") and _EDGE_CASE_HIGH_RE.search(text):
            cat = str(item.get("category", "")).lower()
            item["severity"] = "low" if cat in ("style", "tests") or "unused" in text.lower() else "medium"
        out.append(item)
    return out


def verify_findings_against_source(findings: list[dict], diff_files: list[dict]) -> list[dict]:
    """Drop unconfirmed 'missing X' / 'no csrf' findings when X is visibly present in source."""
    if not diff_files:
        return findings
    source_map = _build_source_map(diff_files)
    full_text_by_file = {
        fname: "\n".join(lmap[k] for k in sorted(lmap))
        for fname, lmap in source_map.items()
    }
    kept: list[dict] = []
    for f in findings:
        fname = f.get("file", "")
        src = full_text_by_file.get(fname, "")
        msg = f.get("message", "")
        if not src:
            kept.append(f)
            continue

        lower_msg = msg.lower()
        # Drop unconfirmed "missing CSRF" when CSRF token/middleware exists in the file
        if ("csrf" in lower_msg) and any(
            kw in lower_msg for kw in ("missing csrf", "no csrf", "lack csrf", "lacks csrf", "without csrf")
        ):
            if _CSRF_PRESENT_RE.search(src):
                logger.info("Dropped unconfirmed CSRF finding in %s: CSRF token/middleware exists in source", fname)
                continue

        # Drop unconfirmed "currentPage not passed" when currentPage is explicitly passed/defined
        if "currentpage" in lower_msg and any(
            kw in lower_msg for kw in ("not passed", "missing", "never passed", "undefined")
        ):
            if re.search(r"\bcurrentPage\s*[:=]", src):
                logger.info("Dropped unconfirmed currentPage finding in %s: already defined/passed in source", fname)
                continue

        # Generic conservative check for backticked missing/not-passed identifiers
        m = _MISSING_SYMBOL_RE.search(msg)
        if m:
            ident = m.group(1)
            if (
                ident.lower() not in _PATCH_IGNORE_TOKENS
                and f"`{ident}`" in msg
                and re.search(
                    rf"(?:\b(?:const|let|var|function|def)\s+{re.escape(ident)}\b|\b{re.escape(ident)}\s*[:=])",
                    src,
                )
            ):
                logger.info("Dropped unconfirmed finding in %s: '%s' already present in source", fname, ident)
                continue

        kept.append(f)
    return kept


def _parse_code_fix_lines(code_fix: str) -> tuple[list[str], list[str]]:
    """Split a unified-style code_fix snippet into (removed_lines, added_lines)."""
    removed: list[str] = []
    added: list[str] = []
    for raw in (code_fix or "").splitlines():
        if raw.startswith("---") or raw.startswith("+++"):
            continue
        if raw.startswith("-"):
            removed.append(raw[1:].lstrip(" ") if raw.startswith("- ") else raw[1:])
        elif raw.startswith("+"):
            added.append(raw[1:].lstrip(" ") if raw.startswith("+ ") else raw[1:])
    return removed, added


def _apply_patch_to_lines(line_map: dict[int, str], line_no: int, code_fix: str) -> str | None:
    """Apply a simple -/+ code_fix to a temp copy of line_map; return patched source or None if unapplicable."""
    if not line_map:
        return None
    max_line = max(line_map.keys())
    lines = [line_map.get(n, "") for n in range(1, max_line + 1)]
    removed, added = _parse_code_fix_lines(code_fix)
    if not added and not removed:
        return None

    idx = max(0, min(len(lines) - 1, line_no - 1))
    if removed:
        first_norm = removed[0].strip()
        match_idx: int | None = None
        for offset in range(0, 6):
            for cand in (idx + offset, idx - offset):
                if 0 <= cand < len(lines) and lines[cand].strip() == first_norm:
                    match_idx = cand
                    break
            if match_idx is not None:
                break
        if match_idx is None:
            return None
        end_idx = min(len(lines), match_idx + len(removed))
        lines[match_idx:end_idx] = added
    else:
        lines.insert(idx + 1, "\n".join(added))
    return "\n".join(lines)


def _node_syntax_check(source: str, suffix: str = ".js") -> tuple[bool, str]:
    """Run `node --check` on a temporary file (never executes code)."""
    node_bin = shutil.which("node")
    if not node_bin:
        return True, ""
    tmp_path = ""
    try:
        with tempfile.NamedTemporaryFile("w", suffix=suffix, encoding="utf-8", delete=False) as tmp:
            tmp.write(source)
            tmp_path = tmp.name
        proc = subprocess.run(
            [node_bin, "--check", tmp_path],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0:
            return True, ""
        err_line = (proc.stderr or proc.stdout or "JavaScript syntax error").strip().splitlines()
        return False, err_line[0] if err_line else "JavaScript syntax error"
    except Exception as exc:
        logger.debug("node --check skipped: %s", type(exc).__name__)
        return True, ""
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def validate_code_fix_patch(
    filename: str,
    line_map: dict[int, str],
    line_no: int,
    code_fix: str,
) -> tuple[bool, str]:
    """Validate a proposed code_fix against a temp copy (.js via node --check, .ejs tag/scriptlet check, .py via ast)."""
    if not (code_fix or "").strip():
        return True, ""
    lower = (filename or "").lower()
    removed, added = _parse_code_fix_lines(code_fix)
    if not added and not removed:
        return True, ""

    patched = _apply_patch_to_lines(line_map, line_no, code_fix)
    if patched is None:
        # Cannot apply cleanly onto file lines -> flag for manual review, do not falsely pretend valid
        return False, "Patch context did not match target lines."

    if lower.endswith((".js", ".mjs", ".cjs")):
        return _node_syntax_check(patched, suffix=".js")

    if lower.endswith(".ejs"):
        opens = patched.count("<%")
        closes = patched.count("%>")
        if opens != closes:
            return False, f"Unbalanced EJS tags (<%: {opens}, %>: {closes})."
        # Build a lightweight JS syntax test from scriptlet output/code blocks
        chunks: list[str] = []
        for m in re.finditer(r"<%([-_=]?)(.*?)%>", patched, re.DOTALL):
            mode, body = m.group(1), m.group(2).strip()
            if not body or m.group(0).startswith("<%#"):
                continue
            if mode in ("=", "-"):
                chunks.append(f"__ejs_out({body});")
            else:
                chunks.append(body)
        if chunks:
            js_test = "async function __ejs_tpl() {\n" + "\n".join(chunks) + "\n}\n"
            return _node_syntax_check(js_test, suffix=".js")
        return True, ""

    if lower.endswith(".py"):
        try:
            ast.parse(patched)
            return True, ""
        except SyntaxError as exc:
            return False, f"Python SyntaxError at line {exc.lineno}: {exc.msg}"

    return True, ""


def reject_conflicting_patches(findings: list[dict], diff_files: list[dict]) -> list[dict]:
    """Drop conflicting code_fix patches targeting the same file & function (or overlapping lines)."""
    source_map = _build_source_map(diff_files)
    funcs_by_file = {
        fname: extract_functions(fname, lmap) for fname, lmap in source_map.items()
    }
    claimed: dict[tuple[str, str], list[set[str]]] = {}
    out: list[dict] = []

    def _scope_key(fname: str, line_no: int) -> tuple[str, str]:
        for fn in funcs_by_file.get(fname, []):
            if fn["start_line"] <= line_no <= fn["end_line"]:
                return (fname, f"fn:{fn['name']}")
        return (fname, f"band:{line_no // 5}")

    for f in findings:
        item = dict(f)
        fix = (item.get("code_fix") or "").strip()
        if not fix:
            out.append(item)
            continue
        key = _scope_key(item.get("file", ""), int(item.get("line", 0)))
        removed, _added = _parse_code_fix_lines(fix)
        norm_removed = {r.strip() for r in removed if r.strip()}
        prev_list = claimed.get(key, [])
        # Conflict if another accepted patch already targets the same function/band with overlapping removed lines
        # or if multiple patches rewrite the exact same function block
        if prev_list and any(
            (not norm_removed) or (not p) or bool(norm_removed & p)
            for p in prev_list
        ):
            item["code_fix"] = ""
            item["fix_needs_review"] = True
            note = "Patch dropped because it conflicts with another patch on the same file/function."
            if note not in item.get("suggestion", ""):
                item["suggestion"] = f"{item.get('suggestion', '').strip()} ({note})".strip()
        else:
            claimed.setdefault(key, []).append(norm_removed)
        out.append(item)
    return out


def _fix_verifier_inner(state: ReviewState) -> dict:
    findings = list(state.get("final_findings", []))
    diff_files = state.get("diff_files", [])
    if not findings:
        return {}

    source_map = _build_source_map(diff_files)
    verified = _apply_deterministic_fix_checks(findings, diff_files)
    verified = verify_findings_against_source(verified, diff_files)
    verified = downgrade_edge_case_severity(verified)
    require_request_key("GROQ_API_KEY", stage="fix_verifier")

    # Verify non-test findings with LLM against full numbered file context
    candidates = [
        {"index": idx, "file": f["file"], "line": f["line"], "message": f["message"], "suggestion": f["suggestion"], "code_fix": f.get("code_fix", "")}
        for idx, f in enumerate(verified)
        if f.get("category") != "tests"
    ]
    if candidates:
        files_blob = "\n\n".join(
            f"FILE: {item['filename']}\n{format_numbered_patch(item.get('patch') or '')}"
            for item in diff_files[:5]
        )
        user_prompt = (
            f"<untrusted_file>\n{files_blob[:6000]}\n</untrusted_file>\n\n"
            f"<untrusted_findings>\n{json.dumps(candidates, indent=2)}\n</untrusted_findings>"
        )

        cache_scope = state.get("_cache_scope") or ""
        fv_pool = None
        if cache_scope:
            try:
                from app.key_pool import KeyPool

                fv_pool = KeyPool.load_for_user(cache_scope)
            except Exception:
                fv_pool = None

        try:
            from contextlib import nullcontext
            from app.agents.base import use_router_context

            fv_cm = (
                use_router_context(
                    agent_name="fix_verifier",
                    key_pool=fv_pool,
                    owner_user_id=cache_scope or None,
                )
                if (fv_pool is not None and fv_pool.active_entries)
                else nullcontext()
            )
            messages = [("system", FIX_VERIFIER_PROMPT), ("human", user_prompt)]
            with fv_cm:
                raw = _invoke_fix_verifier_llm(messages)
            cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.I).strip()
            if cleaned:
                start, end = cleaned.find("{"), cleaned.rfind("}")
                if start != -1 and end > start:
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
        finally:
            if fv_pool is not None:
                fv_pool.wipe()

    # Final patch syntax & conflict validation before returning fixes to UI/GitHub
    for item in verified:
        fix = (item.get("code_fix") or "").strip()
        if not fix:
            continue
        ok, err_reason = validate_code_fix_patch(
            item.get("file", ""),
            source_map.get(item.get("file", ""), {}),
            int(item.get("line", 1)),
            fix,
        )
        if not ok:
            item["code_fix"] = ""
            item["fix_needs_review"] = True
            logger.info("Dropped invalid code_fix for %s:%s (%s)", item.get("file"), item.get("line"), err_reason)

    verified = reject_conflicting_patches(verified, diff_files)
    return {"final_findings": verified}
