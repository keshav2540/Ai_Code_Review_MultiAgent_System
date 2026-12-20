# Multi-Agent AI Code Reviewer

An on-demand GitHub Pull Request and repository code review system built with **LangGraph**, **LangChain**, **Groq**, **FastAPI**, **Pydantic v2**, and **React (Code Review Studio)**. You enter a repository and PR number (or branch/path in Full Code Review mode), optionally select files within a token budget, and run 5 specialized AI agents in parallel—then an aggregator deduplicates, ranks, and formats inline review comments plus a summary.

---

## Table of Contents

- [Overview](#overview)
- [System Architecture](#system-architecture)
- [Agent Responsibilities](#agent-responsibilities)
- [LangGraph Workflow](#langgraph-workflow)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Quick Start & Local Testing](#quick-start--local-testing)
- [Environment Variables](#environment-variables)
- [API Endpoints](#api-endpoints)
- [Challenges & Mitigations](#challenges--mitigations)
- [Data Privacy & Retention](#data-privacy--retention)
- [Future Improvements](#future-improvements)
- [Detailed Documentation](#detailed-documentation)

---

## Overview

Manual code reviews are slow, and reviewer fatigue leads to missed bugs, security vulnerabilities, and inconsistent standards. Conversely, a single monolithic `"review this code"` LLM prompt produces generic, noisy feedback.

This project solves both problems with a **parallel multi-agent architecture**:

- **Focused Specialists:** Each agent uses a narrow, role-specific prompt with negative instructions to minimize overlap and improve accuracy.
- **Parallel Speed:** All 5 specialist agents analyze the PR diff concurrently via LangGraph fan-out, keeping total latency close to a single agent call.
- **Structured & Reliable:** Pydantic v2 (`with_structured_output`) enforces strict JSON schemas (`file`, `line`, `severity`, `message`, `suggestion`).
- **Modular & Debuggable:** Adding a new reviewer (e.g., Documentation Agent) requires adding a single graph node, and each agent trace is observable individually via LangSmith.

### End-to-End Flow

1. A developer enters a repository (`owner/repo`) and PR number (or branch/path) in **Code Review Studio** or calls `POST /review` / `POST /full-review`.
2. Optionally, the UI loads the token-aware file list (`POST /files/preview`) so the developer can select specific files within the token budget.
3. The FastAPI backend fetches the PR diff (or scoped repository files) via the GitHub API and enforces token/context budgets.
4. LangGraph runs the enabled specialist agents in parallel on the budgeted files.
5. The Aggregator validates schemas, deduplicates findings, ranks them by severity, and computes `REQUEST_CHANGES` vs `COMMENT`.
6. Results stream live to the UI over SSE. In PR Review mode, inline comments (max 25) and summary are only posted to GitHub when `dry_run=false`.

---

## System Architecture

```mermaid
flowchart TD
    Dev["Developer: Code Review Studio UI / Manual API"] --> API["FastAPI Server (Auth Guard + Rate Limit + SSE)"]
    API --> LG["LangGraph Orchestrator (Fetch Diff/Files, Token Budget, Shared State)"]

    Static["Static Tools (Optional: Bandit / Semgrep / ESLint)"] -.-> LG
    LG <--> Groq["Groq LLM (Llama 3.3 70B Versatile)"]

    LG --> A1["Security Agent"]
    LG --> A2["Bug / Logic Agent"]
    LG --> A3["Performance Agent"]
    LG --> A4["Style / Best Practice Agent"]
    LG --> A5["Test Coverage Agent"]

    A1 --> Agg["Aggregator (Dedupe, Severity Rank, Final Summary)"]
    A2 --> Agg
    A3 --> Agg
    A4 --> Agg
    A5 --> Agg

    Agg --> GH["GitHub API (Inline Review Comments + Summary)"]
```

---

## Agent Responsibilities

| Agent                           | Focus Areas                                                                                                                      | Example Finding                                       |
| :------------------------------ | :------------------------------------------------------------------------------------------------------------------------------- | :---------------------------------------------------- |
| **Security Agent**              | SQL injection, hardcoded secrets/API keys, XSS, insecure deserialization, weak auth/crypto, path traversal, unsafe `eval`/`exec` | `critical` — API key hardcoded in `config.py` line 12 |
| **Bug / Logic Agent**           | Null/undefined dereferences, off-by-one errors, faulty conditionals, unhandled exceptions, race conditions                       | `high` — Possible `None` dereference at line 48       |
| **Performance Agent**           | N+1 queries, nested loops, blocking calls in async code, missing indexes or caching                                              | `medium` — DB query inside `for` loop                 |
| **Style / Best Practice Agent** | Naming, dead code, duplication, overly long functions, missing docstrings, SOLID violations                                      | `low` — Function handles 3 responsibilities; split it |
| **Test Coverage Agent**         | New logic lacking tests, missing edge cases, concrete test suggestions                                                           | `medium` — No test covering the empty-list case       |
| **Aggregator**                  | Deduplication, severity ranking, PR summary, `COMMENT` vs `REQUEST_CHANGES` decision                                             | Final formatted Markdown review + inline comments     |

> **Implementation Tip:** Start by building 3 core agents (`security`, `bug_logic`, `style`) end-to-end, then incrementally add `performance` and `tests`.

---

## LangGraph Workflow

LangGraph orchestrates a `StateGraph` with parallel fan-out and fan-in. Parallel nodes write to a shared `findings` list using `Annotated[list[dict], operator.add]` so concurrent agents merge results instead of overwriting each other.

```mermaid
flowchart LR
    START((START)) --> fetch_diff["fetch_diff"]
    fetch_diff --> chunk_files["chunk_files"]
    chunk_files --> load_context["load_context (repo rules, README)"]

    load_context --> security["security"]
    load_context --> bug_logic["bug_logic"]
    load_context --> performance["performance"]
    load_context --> style["style"]
    load_context --> tests["tests"]

    security --> aggregate["aggregate"]
    bug_logic --> aggregate
    performance --> aggregate
    style --> aggregate
    tests --> aggregate

    aggregate --> summarize["summarize"]
    summarize --> gate{"severity gate (critical/high?)"}
    gate -->|Yes| post_req["post_review (REQUEST_CHANGES)"]
    gate -->|No| post_cmt["post_review (COMMENT)"]
    post_req --> END((END))
    post_cmt --> END
```

---

## Tech Stack

| Layer                            | Technology                                                       | Purpose                                                                      |
| :------------------------------- | :--------------------------------------------------------------- | :--------------------------------------------------------------------------- |
| **Language**                     | Python 3.11+                                                     | Strong AI/LLM ecosystem                                                      |
| **Orchestration**                | LangGraph                                                        | Stateful workflow graph, parallel fan-out/fan-in, conditional edges, retries |
| **LLM Framework**                | LangChain (`langchain-groq`, `langchain-core`)                   | Prompt templates, structured output, tool abstractions                       |
| **LLM Provider**                 | Groq (`llama-3.3-70b-versatile`; `8B Instant` for lighter tasks) | High-speed inference with accessible free tier                               |
| **Structured Output**            | Pydantic v2 + `with_structured_output`                           | Strictly validated JSON responses from every agent                           |
| **Backend API**                  | FastAPI + Uvicorn                                                | Manual review API, SSE streaming, and auto-generated `/docs`                 |
| **GitHub Integration**           | PyGithub (REST API); GitHub App in prod                          | Fetching PR diffs/files and posting inline review comments                   |
| **Database _(Optional)_**        | PostgreSQL (Neon) / SQLite                                       | Review history, repo settings, dashboard storage                             |
| **Static Analysis _(Optional)_** | Bandit, Semgrep, ESLint, Ruff                                    | Ground LLM findings with deterministic static checks                         |
| **Code Parsing _(Optional)_**    | `tree-sitter`                                                    | Language-aware, function-level diff chunking                                 |
| **Observability**                | LangSmith (or Langfuse)                                          | Per-agent trace inspection, token usage, latency                             |
| **Deploy**                       | Docker + Render / Railway / AWS EC2                              | Containerized deployment                                                     |
| **Dashboard**                    | React + Vite + TypeScript                                        | Code Review Studio UI for manual PR & Full Code reviews                      |

---

## Project Structure

```text
multi_agent _code_reviewer/
├── backend/
│   ├── app/
│   │   ├── main.py              # FastAPI app (/files/preview, /review, /full-review, /reviews, /health)
│   │   ├── config.py            # Environment config loaded from backend/.env
│   │   ├── errors.py            # Structured ReviewError diagnostics & exception mapping
│   │   ├── github_client.py     # PR diff & scoped full-repo fetchers, inline comment posting
│   │   ├── graph.py             # PR Review & Full Code Review LangGraph StateGraphs
│   │   ├── state.py             # ReviewState TypedDict & strict ValidatedFinding schema
│   │   ├── prompts.py           # Untrusted-delimiter prompts for 5 specialist agents
│   │   └── agents/
│   │       ├── base.py          # Token budgeter, chunking, structured LLM runner & retries
│   │       ├── security.py
│   │       ├── bug_logic.py
│   │       ├── performance.py
│   │       ├── style.py
│   │       ├── tests.py
│   │       └── aggregator.py    # Schema validation, dedupe, severity gate & fallback summary
│   ├── tests/
│   │   ├── test_core.py
│   │   ├── test_full_review.py
│   │   └── test_e2e_scenarios.py
│   ├── requirements.txt
│   ├── Dockerfile
│   └── .env.example
├── frontend/                    # Code Review Studio (React + Vite + TypeScript)
│   ├── src/
│   │   ├── App.tsx              # Mode switcher, config panel, tabs & diagnostics
│   │   ├── api.ts               # SSE stream client & CORS/unreachable error builder
│   │   ├── types.ts
│   │   └── components/
│   │       ├── PipelineBar.tsx
│   │       ├── KpiCards.tsx
│   │       └── ErrorDrawer.tsx  # Troubleshooting & suggested fix drawer
│   ├── tests/
│   │   └── error_drawer.test.ts
│   ├── package.json
│   └── .env.example
├── docs/
│   ├── ARCHITECTURE.md
│   └── BUILD_PLAN.md
└── README.md
```

### Core Backend Dependencies (`backend/requirements.txt`)

```text
fastapi
uvicorn[standard]
langgraph
langchain
langchain-groq
pydantic>=2
PyGithub
httpx
python-dotenv
```

---

## Quick Start & Local Testing

### 1. Backend Setup (`backend/`)

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
copy .env.example .env
```

Fill in the server-level variables inside `backend/.env`:

- `MONGODB_URI` (MongoDB Atlas `mongodb+srv://...` connection string)
- `MONGODB_DB_NAME` (e.g. `reviewbot_studio`)
- `JWT_SECRET` (`python -c "import secrets;print(secrets.token_urlsafe(32))"`)
- `ENCRYPTION_KEY` (`python -c "import os,base64;print(base64.b64encode(os.urandom(32)).decode())"`)
- For **local HTTP dev only**, set `COOKIE_SECURE=false`. **In production, always serve over HTTPS with `COOKIE_SECURE=true` so `httpOnly` + `Secure` session cookies are protected in transit.**

User-level secrets (`GROQ_API_KEY`, `GITHUB_TOKEN`, optional `LANGCHAIN_API_KEY`) are entered per user in the **Settings** page after login and stored AES-256-GCM encrypted in MongoDB Atlas.

Then start FastAPI:

```powershell
.\.venv\Scripts\uvicorn.exe app.main:app --reload --port 8000
```

### 2. Frontend Setup (`frontend/` — Code Review Studio)

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. `Dry Run` is enabled by default so testing never posts accidental comments to GitHub.

### 3. Run Automated Verification Tests

```powershell
# Backend unit & end-to-end scenario tests
cd backend
.\.venv\Scripts\python.exe -m unittest discover -s tests -v

# Frontend build & error-drawer diagnostic tests
cd frontend
npm test
npm run build
```

### 4. Test Manually via `POST /review` or `POST /full-review`

```powershell
# PR Review (dry_run=true default)
curl -X POST http://localhost:8000/review `
  -H "Content-Type: application/json" `
  -d '{"repo": "owner/test-repo", "pr_number": 1, "dry_run": true}'

# Full Code Review (branch/path/ignore-glob scoped, never posts to GitHub)
curl -X POST http://localhost:8000/full-review `
  -H "Content-Type: application/json" `
  -d '{"repo": "owner/test-repo", "branch": "main", "target_path": "app"}'
```

---

## Environment Variables (`backend/.env`)

```ini
GROQ_API_KEY=
GROQ_MODEL=llama-3.3-70b-versatile
GITHUB_TOKEN=                        # Or GitHub App credentials for production
CORS_ALLOWED_ORIGINS=http://localhost:5173,http://127.0.0.1:5173,http://[::1]:5173
REVIEW_API_KEY=                      # Optional X-API-Key guard for manual/UI endpoints
RATE_LIMIT_PER_MINUTE=30
MAX_PR_TOKEN_BUDGET=6000
MAX_CONTEXT_CHARS=2000
DEFAULT_DRY_RUN=true
LANGCHAIN_TRACING_V2=false           # Optional: LangSmith tracing
LANGCHAIN_API_KEY=                   # Optional: LangSmith API key
```

---

## API Endpoints

### Backend API (FastAPI)

| Endpoint                   | Description                                                                                            |
| :------------------------- | :----------------------------------------------------------------------------------------------------- |
| `POST /files/preview`      | Lists PR or repo files with per-file estimated tokens and token-budget fit                             |
| `POST /review`             | Manual PR review trigger (`dry_run=true` by default) with token budget, file selection & agent toggles |
| `POST /review/stream`      | SSE stream emitting `step`, `result`, and structured `error` events for PR review                      |
| `POST /full-review`        | Branch/path/ignore-glob scoped Full Code Review (never calls `post_review`)                            |
| `POST /full-review/stream` | SSE stream emitting `step`, `result`, and structured `error` events for Full Code Review               |
| `GET /reviews/{id}`        | Returns stored review summary, findings, token metrics, and structured diagnostics                     |
| `GET /reviews?repo=`       | Lists historical reviews filtered by repository                                                        |
| `GET /health`              | Health/uptime check (`{"status": "ok"}`)                                                               |

### GitHub REST API Usage

| Method & Endpoint                                | Usage                                                             |
| :----------------------------------------------- | :---------------------------------------------------------------- |
| `GET /repos/{owner}/{repo}/pulls/{n}`            | Fetch PR metadata (title, description, base/head branches)        |
| `GET /repos/{owner}/{repo}/pulls/{n}/files`      | Fetch changed files and unified diff patches                      |
| `GET /repos/{owner}/{repo}/contents/{path}?ref=` | Fetch full file contents when extra surrounding context is needed |
| `POST /repos/{owner}/{repo}/pulls/{n}/reviews`   | Submit review (`body`, inline `comments`, and `event`)            |
| `POST /repos/{owner}/{repo}/issues/{n}/comments` | Post general summary comment                                      |
| `POST /repos/{owner}/{repo}/check-runs`          | _(Optional)_ Report pass/fail check status on the PR              |

> **Auth Note:** A Personal Access Token (PAT) works well during development. For production, use a **GitHub App** (App ID + private key -> JWT -> installation token) scoped to **Pull requests (read/write)**, **Contents (read)**, and **Metadata (read)**.

---

## Challenges & Mitigations

| Challenge                         | Mitigation                                                                                                                                        |
| :-------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------ |
| **Large diffs & LLM rate limits** | Chunk diffs per file, skip lockfiles/binaries, enforce a max patch size, and add retry/backoff across Groq calls                                  |
| **Hallucinated issues**           | Enforce strict `"changed lines only"` prompts with `temperature=0`, cross-check against static tools (Bandit/Semgrep), and add a confidence field |
| **Duplicate comments**            | Deduplicate in the Aggregator by `(file, line)` keeping highest severity; update/resolve prior bot comments on new pushes                         |
| **GitHub inline line mismatch**   | Parse patch hunks to map findings to valid `RIGHT`-side diff line numbers; move unmappable findings into the PR summary                           |
| **Secrets exposure**              | Store keys in `.env`/secret managers, optionally enforce `REVIEW_API_KEY`, and never log tokens                                                   |

---

## Data Privacy & Retention

- **Minimal Code Exposure:** Only modified diff patches (and optional targeted file context) are sent to the LLM inference endpoint—not the full repository history.
- **Self-Hosting Option:** Because the system is built on LangChain/LangGraph and OpenAI-compatible endpoints, Groq can be swapped for a self-hosted or VPC-hosted model when reviewing private/proprietary codebases.
- **No Secret Logging:** Auth tokens and API keys must never be persisted in application logs.
- **Data Retention Policy:** Review findings stored in an optional database should follow your repository's retention policy and avoid storing raw source code outside transient in-memory processing.

---

## Future Improvements

- Repo-specific rules configuration via `.reviewbot.yml`
- Auto-fix patches formatted as GitHub **Suggested Changes** blocks
- Codebase-wide RAG for deeper cross-file context
- Developer feedback loop (thumbs up/down reactions on bot comments)
- Multi-language AST chunking via `tree-sitter`
- Optional MCP tool integration (e.g., letting the Security agent look up function callers across the repo)

---

## Detailed Documentation

- [**Function-by-Function Working Reference**](file:///c:/Users/HP/OneDrive/Desktop/null/multi_agent%20_code_reviewer/docs/FUNCTIONS_REFERENCE.md) — Complete breakdown of every module, class, and function across `backend/` and `frontend/`.
- [**Architecture, Code Reference & Prompts**](file:///c:/Users/HP/OneDrive/Desktop/null/multi_agent%20_code_reviewer/docs/ARCHITECTURE.md) — LangGraph state design, core Python module templates, agent prompt engineering, JSON schemas, and MCP integration notes.
- [**10-Day Build Plan, Deployment & APIs**](file:///c:/Users/HP/OneDrive/Desktop/null/multi_agent%20_code_reviewer/docs/BUILD_PLAN.md) — Day-by-day implementation roadmap, production deployment pipeline, and testing guide.
