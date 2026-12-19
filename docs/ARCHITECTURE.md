# Architecture, Core Code & Prompt Design

This document covers the internal design of the Multi-Agent AI Code Reviewer: LangGraph state management, starter module implementations, structured prompt templates, and optional MCP integration.

---

## 1. LangGraph State & Parallel Execution

LangGraph uses a shared `ReviewState` passed between nodes. Because the 5 specialist agents execute concurrently via fan-out edges from `fetch_diff`, `findings` **must** use Python's `operator.add` reducer so parallel outputs are concatenated rather than overwritten.

```mermaid
flowchart LR
    State["ReviewState\n(repo, pr_number, diff_files, findings, summary)"] --> S["security node"]
    State --> B["bug_logic node"]
    State --> P["performance node"]
    S -.-> Merge["findings += [...] (operator.add reducer)"]
    B -.-> Merge
    P -.-> Merge
```

> **Important LangGraph Gotcha:** Because `findings` has `Annotated[list[dict], operator.add]`, returning a deduplicated list to `findings` from the `aggregate` node will **append** to `findings` rather than replacing it. Use a separate state key such as `final_findings: list[dict]` for the deduplicated output.

---

## 2. Core Code Reference

### `app/state.py` — Shared State & Pydantic Models

```python
from typing import TypedDict, Annotated
import operator
from pydantic import BaseModel


class Issue(BaseModel):
    file: str
    line: int
    severity: str  # critical | high | medium | low
    message: str
    suggestion: str


class IssueList(BaseModel):
    issues: list[Issue]


class ReviewState(TypedDict):
    repo: str
    pr_number: int
    diff_files: list[dict]                        # [{filename, patch}]
    findings: Annotated[list[dict], operator.add] # parallel merge
    final_findings: list[dict]                    # deduplicated & ranked output
    summary: str
    decision: str                                 # COMMENT | REQUEST_CHANGES
```

### `app/agents/security.py` — Example Specialist Agent

```python
from langchain_groq import ChatGroq
from app.state import IssueList
from app.prompts import SECURITY_PROMPT

llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0)
sec_llm = llm.with_structured_output(IssueList)


def security_agent(state: dict) -> dict:
    diff = "\n\n".join(
        f"FILE: {f['filename']}\n{f['patch']}"
        for f in state["diff_files"]
        if f.get("patch")
    )
    res = sec_llm.invoke([("system", SECURITY_PROMPT), ("human", diff)])
    return {
        "findings": [
            {"agent": "security", **i.model_dump()} for i in res.issues
        ]
    }
```

### `app/graph.py` — Workflow Construction

```python
from langgraph.graph import StateGraph, START, END
from app.state import ReviewState

AGENTS = {
    "security": security_agent,
    "bug_logic": bug_agent,
    "performance": perf_agent,
    "style": style_agent,
    "tests": test_agent,
}

g = StateGraph(ReviewState)
g.add_node("fetch_diff", fetch_diff)
g.add_node("aggregate", aggregate)
g.add_node("summarize", summarize)
g.add_node("post_review", post_review)

for name, fn in AGENTS.items():
    g.add_node(name, fn)
    g.add_edge("fetch_diff", name)   # fan-out
    g.add_edge(name, "aggregate")    # fan-in

g.add_edge(START, "fetch_diff")
g.add_edge("aggregate", "summarize")
g.add_edge("summarize", "post_review")
g.add_edge("post_review", END)

review_app = g.compile()
```

### `app/agents/aggregator.py` — Deduplication & Decision Logic

```python
ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3}


def aggregate(state: dict) -> dict:
    seen, out = set(), []
    for f in sorted(state["findings"], key=lambda x: ORDER.get(x["severity"], 99)):
        key = (f["file"], f["line"])
        if key in seen:
            continue
        seen.add(key)
        out.append(f)

    decision = (
        "REQUEST_CHANGES"
        if any(f["severity"] in ("critical", "high") for f in out)
        else "COMMENT"
    )
    return {"final_findings": out, "decision": decision}
```

### `app/github_client.py` — Posting Inline PR Reviews

```python
from github import Github, Auth


def post_review(state: dict) -> dict:
    gh = Github(auth=Auth.Token(GITHUB_TOKEN))
    pr = gh.get_repo(state["repo"]).get_pull(state["pr_number"])

    # Cap inline comments to avoid flooding the PR
    findings = state.get("final_findings", state["findings"])[:25]
    comments = [
        {
            "path": f["file"],
            "line": f["line"],
            "side": "RIGHT",
            "body": (
                f"**[{f['severity'].upper()}] {f['agent']}**\n"
                f"{f['message']}\n\nSuggestion: {f['suggestion']}"
            ),
        }
        for f in findings
    ]

    pr.create_review(
        body=state["summary"],
        event=state["decision"],
        comments=comments,
    )
    return {}
```

> **Line Mapping Note:** GitHub rejects inline comments if `line` does not fall on a valid `RIGHT`-side line in the PR diff hunk. Parse unified diff hunks (`@@ ... +start,count @@`) to validate line numbers, and place any unmappable issues into the top-level `summary` body.

### `app/main.py` — Manual Review Endpoints

```python
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()


class ManualReviewRequest(BaseModel):
    repo: str
    pr_number: int
    dry_run: bool = True


@app.post("/review")
def trigger_manual_review(payload: ManualReviewRequest):
    return review_app.invoke({
        "repo": payload.repo,
        "pr_number": payload.pr_number,
        "findings": [],
        "post_to_github": not payload.dry_run,
    })
```

---

## 3. Prompt Design & Structured Output

### Example Prompt Template (`app/prompts.py`)

```python
SECURITY_PROMPT = """
You are a senior application security reviewer.
Review ONLY the code changes (diff) given below.
Look for: injection, hardcoded secrets, XSS, insecure auth,
unsafe deserialization, path traversal, weak crypto.

Rules:
- Report only real, specific issues in the changed lines.
- If nothing is wrong, return an empty issues list.
- severity must be one of: critical, high, medium, low.
- Give a concrete fix in `suggestion`.
- Do not comment on style or performance.
"""
```

### Expected JSON Output

```json
{
  "issues": [
    {
      "file": "app/db.py",
      "line": 42,
      "severity": "critical",
      "message": "User input concatenated into SQL query (SQL injection).",
      "suggestion": "Use parameterized query: cursor.execute(sql, (uid,))"
    }
  ]
}
```

### Prompt Engineering Guidelines
- **Negative instructions:** Tell each agent what *not* to review (e.g., `"Do not comment on style or performance"`) to prevent duplicate findings across specialists.
- **Deterministic output:** Set `temperature=0` for consistent, repeatable code reviews.
- **Changed lines only:** Restrict review scope to modified diff lines rather than entire files to avoid noisy pre-existing issues.
- **Deduplication:** Collapse findings sharing the same `(file, line)` and similar descriptions while preserving the highest severity.

---

## 4. MCP (Model Context Protocol) Integration

MCP is **not required** for the core pipeline—the GitHub REST API (PyGithub) covers the manual diff-to-comment workflow with minimal moving parts. Treat MCP as an optional enhancement layer once the fixed pipeline is working:

| Approach | When to Use |
| :--- | :--- |
| **Direct GitHub API (PyGithub / `httpx`)** | **Default.** Simple, fast, minimal moving parts. Build this first. |
| **GitHub MCP Server** | When agents should dynamically decide what repo context to fetch (read files, search code, list commits) via LangChain MCP adapters. |
| **Custom MCP Server** | Exposing local review tools (linters, test runners) over a standardized tool interface. |

**Recommended Progression:** Ship the fixed pipeline (`fetch_diff` -> parallel agents) first, then attach MCP tools to the Security Agent (e.g., *"find callers of this modified function"*) to fetch deeper cross-file context on demand.
