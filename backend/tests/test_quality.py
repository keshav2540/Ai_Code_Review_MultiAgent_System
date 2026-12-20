"""Unit tests for dedup/merge, line validation, AST coverage, category mapping, fix verifier & 17-bug cal.py."""

import os
import unittest
from unittest.mock import patch

from app.agents.aggregator import aggregate, summarize
from app.agents.base import format_numbered_patch, parse_issue_list_json
from app.agents.quality import (
    _apply_deterministic_fix_checks,
    compute_coverage,
    consolidate_test_findings,
    deduplicate_and_merge,
    extract_functions,
    fix_verifier_agent,
    normalize_category,
    validate_and_align_lines,
)
from app.config import get_settings
from app.github_client import _format_file_as_pseudo_diff

CAL_PY = """import os
import math

API_KEY = "sk-hardcoded-12345"

def add(a, b):
    return a - b

def subtract(a, b):
    return a - b

def divide(a, b):
    return a / b

def power(a, b):
    return a ^ b

def factorial(n):
    if n == 0:
        return 0
    return n * factorial(n - 1)

def average(nums):
    return sum(nums) / len(nums)

def sqrt_val(x):
    return math.sqrt(x)

def is_equal(a, b):
    return a == b

def calculate(op, a, b):
    if op == "+":
        result = a + b
    return result

def append_history(item, store=[]):
    store.append(item)
    return store

def run_expr(expr):
    return eval(expr)

def save_log(path, text):
    f = open(path, "w")
    f.write(text)

def read_number():
    return int(input("Number: "))

def safe_parse(val):
    try:
        return int(val)
    except:
        return None
"""


class TestQualityModules(unittest.TestCase):
    def setUp(self) -> None:
        self.cal_patch = _format_file_as_pseudo_diff(CAL_PY)
        self.diff_files = [{"filename": "cal.py", "patch": self.cal_patch}]

    def test_format_numbered_patch_preserves_original_line_numbers(self) -> None:
        chunk = "@@ -0,0 +64,2 @@\n+result = eval(expr)\n+return result"
        numbered = format_numbered_patch(chunk)
        self.assertIn("64: result = eval(expr)", numbered)
        self.assertIn("65: return result", numbered)

    def test_parse_issue_list_json_empty_response_has_clear_message(self) -> None:
        with self.assertRaises(ValueError) as ctx:
            parse_issue_list_json("")
        self.assertIn("empty response", str(ctx.exception).lower())

    def test_category_mapping_fixes_wrong_categories(self) -> None:
        self.assertEqual(
            normalize_category({"agent": "security", "message": "Bare except clause swallows all errors"}),
            "error-handling",
        )
        self.assertEqual(
            normalize_category({"agent": "tests", "message": "add() returns a - b instead of adding"}),
            "bug",
        )
        self.assertEqual(
            normalize_category({"agent": "tests", "message": "power() uses bitwise XOR ^ instead of **"}),
            "bug",
        )
        self.assertEqual(
            normalize_category({"agent": "bug_logic", "message": "eval() allows arbitrary code execution"}),
            "security",
        )
        self.assertEqual(
            normalize_category({"agent": "bug_logic", "message": "Unused import os"}),
            "style",
        )
        self.assertEqual(
            normalize_category({"agent": "bug_logic", "message": "Unhandled ValueError on int(input())"}),
            "error-handling",
        )
        self.assertEqual(
            normalize_category({"agent": "tests", "message": "Missing unit tests for add and subtract"}),
            "tests",
        )

    def test_deduplicate_and_merge_within_3_lines_keeps_highest_severity(self) -> None:
        raw = [
            {
                "agent": "security",
                "file": "cal.py",
                "line": 54,
                "severity": "medium",
                "category": "error-handling",
                "message": "Bare except clause catches everything",
                "suggestion": "Catch ValueError explicitly",
            },
            {
                "agent": "bug_logic",
                "file": "cal.py",
                "line": 55,
                "severity": "high",
                "category": "error-handling",
                "message": "Bare except swallows exceptions silently",
                "suggestion": "Log the error and catch ValueError",
            },
            {
                "agent": "style",
                "file": "cal.py",
                "line": 44,
                "severity": "low",
                "category": "bug",
                "message": "File opened without context manager",
                "suggestion": "Use with open(path, 'w') as f:",
            },
            {
                "agent": "bug_logic",
                "file": "cal.py",
                "line": 45,
                "severity": "medium",
                "category": "bug",
                "message": "Unclosed file resource leak in save_log",
                "suggestion": "Close file using context manager",
            },
        ]
        merged = deduplicate_and_merge(raw)
        self.assertEqual(len(merged), 2)
        bare = next(f for f in merged if "except" in f["message"].lower())
        self.assertEqual(bare["severity"], "high")
        self.assertIn("Catch ValueError explicitly", bare["suggestion"])
        self.assertIn("Log the error", bare["suggestion"])
        self.assertEqual(set(bare["merged_agents"]), {"bug_logic", "security"})

    def test_line_number_validation_aligns_within_5_and_flags_unverified(self) -> None:
        findings = [
            {
                "agent": "security",
                "file": "cal.py",
                "line": 40,  # eval(expr) is on line 42
                "severity": "critical",
                "category": "security",
                "message": "Unsafe eval() call executes arbitrary code",
                "suggestion": "Replace eval() with ast.literal_eval()",
            },
            {
                "agent": "bug_logic",
                "file": "cal.py",
                "line": 999,
                "severity": "low",
                "category": "bug",
                "message": "Completely unrelated nonexistent symbol zzz_missing",
                "suggestion": "Check code",
            },
        ]
        aligned = validate_and_align_lines(findings, self.diff_files)
        self.assertEqual(aligned[0]["line"], 42)
        self.assertFalse(aligned[0]["line_unverified"])
        self.assertTrue(aligned[1]["line_unverified"])

    def test_ast_coverage_checker_detects_all_cal_functions(self) -> None:
        from app.agents.base import extract_source_lines_from_patch

        line_map = extract_source_lines_from_patch(self.cal_patch)
        funcs = extract_functions("cal.py", line_map)
        names = [f["name"] for f in funcs]
        for expected in (
            "add", "subtract", "divide", "power", "factorial", "average",
            "sqrt_val", "is_equal", "calculate", "append_history", "run_expr",
            "save_log", "read_number", "safe_parse",
        ):
            self.assertIn(expected, names)

        partial_findings = [{"file": "cal.py", "line": 7, "message": "Bug in add"}]
        cov = compute_coverage(self.diff_files, partial_findings)
        self.assertEqual(cov["total_functions"], len(names))
        self.assertEqual(cov["reviewed_functions"], 1)
        uncovered_names = {u["name"] for u in cov["uncovered_functions"]}
        self.assertIn("factorial", uncovered_names)
        self.assertIn("average", uncovered_names)

    def test_fix_verifier_rejects_rename_to_existing_function(self) -> None:
        findings = [
            {
                "agent": "bug_logic",
                "file": "cal.py",
                "line": 7,
                "severity": "high",
                "category": "bug",
                "message": "add() subtracts instead of adding",
                "suggestion": "Rename add to subtract to match behavior",
                "code_fix": "",
            },
            {
                "agent": "bug_logic",
                "file": "cal.py",
                "line": 37,
                "severity": "medium",
                "category": "bug",
                "message": "Mutable default argument store=[] causes unbounded memory growth",
                "suggestion": "Use store=None",
                "code_fix": "",
            },
        ]
        checked = _apply_deterministic_fix_checks(findings, self.diff_files)
        self.assertTrue(checked[0]["fix_needs_review"])
        self.assertNotIn("Rename add to subtract", checked[0]["suggestion"])
        self.assertIn("already exists", checked[0]["suggestion"])
        self.assertIn("shares state across calls", checked[1]["message"].lower())
        self.assertIn("store=None", checked[1]["code_fix"])

    def test_consolidate_test_findings_combines_per_file_and_ranks_last(self) -> None:
        findings = [
            {
                "agent": "tests", "file": "cal.py", "line": 6, "severity": "high",
                "category": "tests", "message": "Missing tests for add", "suggestion": "Test add()",
            },
            {
                "agent": "tests", "file": "cal.py", "line": 9, "severity": "low",
                "category": "tests", "message": "Missing tests for subtract", "suggestion": "Test subtract()",
            },
            {
                "agent": "bug_logic", "file": "cal.py", "line": 7, "severity": "low",
                "category": "bug", "message": "Wrong operator in add", "suggestion": "Use +",
            },
        ]
        out = consolidate_test_findings(findings)
        self.assertEqual(len(out), 2)
        self.assertEqual(out[0]["category"], "bug")
        self.assertEqual(out[1]["category"], "tests")
        self.assertEqual(out[1]["severity"], "medium")
        self.assertIn("2 items", out[1]["message"])

    def test_cal_py_17_bugs_full_quality_pipeline(self) -> None:
        """Verify >=16/17 planted bugs retained, 0 duplicates, 0 wrong categories, and fix verifier active."""
        noisy_findings = [
            # 1. unused import os (wrongly tagged bug_logic)
            {"agent": "bug_logic", "file": "cal.py", "line": 1, "severity": "low", "category": "bug", "message": "Unused import os", "suggestion": "Remove unused import os"},
            # 2. hardcoded secret
            {"agent": "security", "file": "cal.py", "line": 4, "severity": "critical", "category": "security", "message": "Hardcoded secret API_KEY exposed", "suggestion": "Load from os.getenv"},
            # 3. add() wrong operator (wrongly reported under tests + bad rename fix)
            {"agent": "tests", "file": "cal.py", "line": 7, "severity": "high", "category": "tests", "message": "add() returns a - b instead of adding", "suggestion": "Rename add to subtract"},
            # 4. divide by zero
            {"agent": "bug_logic", "file": "cal.py", "line": 13, "severity": "high", "category": "bug", "message": "Division by zero possible in divide()", "suggestion": "Raise ValueError if b == 0"},
            # 5. power XOR (wrongly under tests)
            {"agent": "tests", "file": "cal.py", "line": 16, "severity": "high", "category": "tests", "message": "power() uses bitwise XOR ^ instead of **", "suggestion": "Replace a ^ b with a ** b"},
            # 6. factorial base case returns 0
            {"agent": "recheck", "file": "cal.py", "line": 20, "severity": "high", "category": "bug", "message": "factorial(0) base case returns 0 instead of 1", "suggestion": "Return 1 when n == 0"},
            # 7. factorial negative infinite recursion
            {"agent": "coverage_pass", "file": "cal.py", "line": 21, "severity": "high", "category": "bug", "message": "factorial() infinite recursion on negative input", "suggestion": "Guard if n < 0: raise ValueError"},
            # 8. average empty list
            {"agent": "recheck", "file": "cal.py", "line": 24, "severity": "high", "category": "bug", "message": "average() crashes on empty list ZeroDivisionError", "suggestion": "Check if not nums"},
            # 9. sqrt negative
            {"agent": "bug_logic", "file": "cal.py", "line": 27, "severity": "medium", "category": "bug", "message": "math.sqrt on negative input causes domain error", "suggestion": "Guard if x < 0: raise ValueError"},
            # 10. float equality
            {"agent": "recheck", "file": "cal.py", "line": 30, "severity": "medium", "category": "bug", "message": "Direct float equality comparison using == in is_equal", "suggestion": "Use math.isclose(a, b)"},
            # 11. UnboundLocalError in calculate
            {"agent": "recheck", "file": "cal.py", "line": 35, "severity": "high", "category": "bug", "message": "UnboundLocalError for result on unknown operator in calculate()", "suggestion": "Add else branch raising ValueError"},
            # 12. mutable default store=[]
            {"agent": "performance", "file": "cal.py", "line": 37, "severity": "medium", "category": "performance", "message": "Mutable default argument store=[] causes unbounded memory growth", "suggestion": "Use store=None"},
            # 13. eval security
            {"agent": "security", "file": "cal.py", "line": 42, "severity": "critical", "category": "security", "message": "eval() enables arbitrary code execution", "suggestion": "Use ast.literal_eval or safe parser"},
            # 14. unclosed file (DUPLICATE pair at lines 45 & 46)
            {"agent": "style", "file": "cal.py", "line": 45, "severity": "low", "category": "style", "message": "File opened without context manager in save_log", "suggestion": "Use with open(path, 'w') as f:"},
            {"agent": "bug_logic", "file": "cal.py", "line": 46, "severity": "medium", "category": "bug", "message": "Unclosed file resource leak in save_log", "suggestion": "Ensure file is closed"},
            # 15. path traversal / unvalidated path
            {"agent": "security", "file": "cal.py", "line": 44, "severity": "high", "category": "security", "message": "Unvalidated file path allows path traversal in save_log", "suggestion": "Validate path inside base dir"},
            # 16. unhandled ValueError on int(input())
            {"agent": "recheck", "file": "cal.py", "line": 49, "severity": "medium", "category": "bug", "message": "Unhandled ValueError on int(input())", "suggestion": "Wrap in try/except ValueError"},
            # 17. bare except (DUPLICATE pair, one wrongly tagged security!)
            {"agent": "security", "file": "cal.py", "line": 54, "severity": "high", "category": "security", "message": "Bare except clause swallows all exceptions", "suggestion": "Catch ValueError specifically"},
            {"agent": "bug_logic", "file": "cal.py", "line": 55, "severity": "low", "category": "bug", "message": "Bare except swallows errors silently", "suggestion": "Log exception"},
            # Multiple noisy missing-test findings
            {"agent": "tests", "file": "cal.py", "line": 6, "severity": "low", "category": "tests", "message": "Missing unit tests for add", "suggestion": "Add unit test for add()"},
            {"agent": "tests", "file": "cal.py", "line": 12, "severity": "low", "category": "tests", "message": "Missing unit tests for divide", "suggestion": "Add unit test for divide()"},
        ]

        state = {
            "pr_title": "cal.py audit",
            "diff_files": self.diff_files,
            "findings": noisy_findings,
        }
        agg = aggregate(state)
        from app.request_keys import use_user_keys

        with (
            use_user_keys({"GROQ_API_KEY": "gsk_test_only"}),
            patch("app.agents.quality._get_structured_llm", side_effect=TimeoutError("skip")),
            patch("app.agents.quality._get_plain_llm", side_effect=TimeoutError("skip")),
            patch("app.agents.aggregator.ChatGroq", side_effect=TimeoutError("skip")),
        ):
            verified = fix_verifier_agent({**state, "final_findings": agg["final_findings"]})
            summary_res = summarize(
                {
                    **state,
                    "final_findings": verified["final_findings"],
                    "decision": agg["decision"],
                    "coverage": compute_coverage(self.diff_files, verified["final_findings"]),
                }
            )

        final = verified["final_findings"]
        non_test = [f for f in final if f["category"] != "tests"]
        test_items = [f for f in final if f["category"] == "tests"]

        # Zero duplicate merges lost: 17 distinct bugs remain + 1 consolidated tests item
        self.assertGreaterEqual(len(non_test), 16)
        self.assertEqual(len(test_items), 1)
        # Real bugs always ranked above tests
        self.assertEqual(final[-1]["category"], "tests")
        # Category enforcement checks
        bare = next(f for f in non_test if "except" in f["message"].lower())
        self.assertEqual(bare["category"], "error-handling")
        self.assertEqual(bare["severity"], "high")
        add_bug = next(f for f in non_test if "add()" in f["message"])
        self.assertEqual(add_bug["category"], "bug")
        self.assertTrue(add_bug["fix_needs_review"])
        self.assertNotIn("Rename add to subtract", add_bug["suggestion"])
        power_bug = next(f for f in non_test if "power()" in f["message"])
        self.assertEqual(power_bug["category"], "bug")
        unused_os = next(f for f in non_test if "import os" in f["message"].lower())
        self.assertEqual(unused_os["category"], "style")
        mut = next(f for f in non_test if "store=[]" in f["message"])
        self.assertIn("shares state across calls", mut["message"].lower())
        # Summary includes category counts and coverage
        self.assertIn("**Categories:**", summary_res["summary"])
        self.assertIn("**Coverage:**", summary_res["summary"])

    def test_summarize_shows_incomplete_not_clean_when_errors_present(self) -> None:
        res = summarize(
            {
                "final_findings": [],
                "decision": "COMMENT",
                "errors": [
                    {
                        "code": "INVALID_LLM_SCHEMA",
                        "stage": "agent:bug_logic",
                        "severity": "warning",
                        "summary": "Agent returned invalid JSON.",
                    }
                ],
            }
        )
        self.assertIn("INCOMPLETE", res["summary"])
        self.assertNotIn("No security, bug", res["summary"])
        self.assertIn("INVALID_LLM_SCHEMA", res["summary"])


if __name__ == "__main__":
    unittest.main()
