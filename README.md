# Multi-Agent AI Code Reviewer

An automated GitHub Pull Request code review system built with **LangGraph**, **LangChain**, **Groq**, **FastAPI**, and **Pydantic v2**. Whenever a PR is opened or updated, specialized AI agents inspect the diff in parallel across security, logic, performance, style, and test coverage—then an aggregator deduplicates, ranks, and posts inline review comments plus a summary back to GitHub.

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
1. A developer opens a PR or pushes a new commit (`opened`, `synchronize`, `reopened`).
2. GitHub sends a `pull_request` webhook event to the FastAPI backend.
3. FastAPI verifies the `X-Hub-Signature-256` HMAC header, immediately returns `200 OK`, and queues the review in a background task/worker.
4. The backend fetches PR changed files and patches via the GitHub API.
5. LangGraph runs the specialist agents in parallel on the diff.
6. The Aggregator deduplicates findings, ranks them by severity, determines the review event (`REQUEST_CHANGES` vs `COMMENT`), and posts inline comments + a summary back to the PR.

---

## System Architecture

```mermaid
flowchart TD
    Dev["Developer: PR Open / New Commit Push"] --> WH["GitHub Webhook (event: pull_request)"]
    WH --> API["FastAPI Server (Signature Verify + Background Job)"]
    API --> LG["LangGraph Orchestrator (Fetch Diff, Chunk Files, Shared State)"]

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

| Agent | Focus Areas | Example Finding |
| :--- | :--- | :--- |
| **Security Agent** | SQL injection, hardcoded secrets/API keys, XSS, insecure deserialization, weak auth/crypto, path traversal, unsafe `eval`/`exec` | `critical` — API key hardcoded in `config.py` line 12 |
| **Bug / Logic Agent** | Null/undefined dereferences, off-by-one errors, faulty conditionals, unhandled exceptions, race conditions | `high` — Possible `None` dereference at line 48 |
| **Performance Agent** | N+1 queries, nested loops, blocking calls in async code, missing indexes or caching | `medium` — DB query inside `for` loop |
| **Style / Best Practice Agent** | Naming, dead code, duplication, overly long functions, missing docstrings, SOLID violations | `low` — Function handles 3 responsibilities; split it |
| **Test Coverage Agent** | New logic lacking tests, missing edge cases, concrete test suggestions | `medium` — No test covering the empty-list case |
| **Aggregator** | Deduplication, severity ranking, PR summary, `COMMENT` vs `REQUEST_CHANGES` decision | Final formatted Markdown review + inline comments |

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

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Language** | Python 3.11+ | Strong AI/LLM ecosystem |
| **Orchestration** | LangGraph | Stateful workflow graph, parallel fan-out/fan-in, conditional edges, retries |
| **LLM Framework** | LangChain (`langchain-groq`, `langchain-core`) | Prompt templates, structured output, tool abstractions |
| **LLM Provider** | Groq (`llama-3.3-70b-versatile`; `8B Instant` for lighter tasks) | High-speed inference with accessible free tier |
| **Structured Output** | Pydantic v2 + `with_structured_output` | Strictly validated JSON responses from every agent |
| **Backend API** | FastAPI + Uvicorn | Async webhook server and auto-generated `/docs` |
| **GitHub Integration** | PyGithub or `httpx` (REST API); GitHub App in prod | Fetching PR diffs/files and posting inline review comments |
| **Background Jobs** | FastAPI `BackgroundTasks` -> Celery/RQ + Redis (scale) | Satisfies GitHub's 10s webhook timeout |
| **Database *(Optional)*** | PostgreSQL (Neon) / SQLite | Review history, repo settings, dashboard storage |
| **Static Analysis *(Optional)*** | Bandit, Semgrep, ESLint, Ruff | Ground LLM findings with deterministic static checks |
| **Code Parsing *(Optional)*** | `tree-sitter` | Language-aware, function-level diff chunking |
| **Observability** | LangSmith (or Langfuse) | Per-agent trace inspection, token usage, latency |
| **Dev Tunnel & Deploy** | `ngrok` / `cloudflared`, Docker + Render / Railway / AWS EC2 | Local webhook testing and containerized deployment |
| **Dashboard *(Optional)*** | React + Vite + Tailwind | Review history, metrics, and configuration UI |

---

## Project Structure

```text
code-review-agent/
├── app/
│   ├── main.py              # FastAPI app (/webhook, /review, /reviews, /health)
│   ├── config.py            # Environment config (GROQ_API_KEY, GITHUB_TOKEN, WEBHOOK_SECRET)
│   ├── github_client.py     # Fetch PR diffs/files & post inline reviews
│   ├── graph.py             # LangGraph StateGraph definition & compilation
│   ├── state.py             # ReviewState TypedDict & Pydantic models (Issue, IssueList)
│   ├── prompts.py           # Specialist agent system prompts
│   └── agents/
│       ├── security.py
│       ├── bug_logic.py
│       ├── performance.py
│       ├── style.py
│       ├── tests.py
│       └── aggregator.py    # Deduplication, severity sorting & decision logic
├── tests/
├── requirements.txt
├── Dockerfile
└── .env.example
```

### Core Dependencies (`requirements.txt`)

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

### 1. Install Dependencies & Configure Environment
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

### 2. Run the FastAPI Server
```bash
uvicorn app.main:app --reload
```

### 3. Test Manually Before Connecting Webhooks
Trigger a review directly via `POST /review` against a test repository containing an intentionally buggy PR (e.g., hardcoded password, SQL string concatenation, N+1 query):
```bash
curl -X POST http://localhost:8000/review \
  -H "Content-Type: application/json" \
  -d '{"repo": "owner/test-repo", "pr_number": 1}'
```

### 4. Connect GitHub Webhooks Locally
Expose your local server using `ngrok`:
```bash
ngrok http 8000
```
In your GitHub repository, navigate to **Settings > Webhooks > Add webhook**:
- **Payload URL:** `https://<your-ngrok-domain>/webhook`
- **Content type:** `application/json`
- **Secret:** Matches `WEBHOOK_SECRET` in `.env`
- **Events:** Select **Pull requests** (`opened`, `synchronize`, `reopened`)

---

## Environment Variables

```ini
GROQ_API_KEY=gsk_xxx
GITHUB_TOKEN=ghp_xxx                 # Or GitHub App credentials for production
WEBHOOK_SECRET=some-long-random-string
LANGCHAIN_TRACING_V2=true            # Optional: LangSmith tracing
LANGCHAIN_API_KEY=ls_xxx             # Optional: LangSmith API key
```

---

## API Endpoints

### Backend API (FastAPI)

| Endpoint | Description |
| :--- | :--- |
| `POST /webhook` | Receives GitHub `pull_request` events, verifies HMAC signature, and queues the review job |
| `POST /review` | Manual trigger accepting `{"repo": "...", "pr_number": ...}` for testing |
| `GET /reviews/{id}` | Returns stored review summary and findings JSON for a dashboard |
| `GET /reviews?repo=` | Lists historical reviews filtered by repository |
| `GET /health` | Health/uptime check |

### GitHub REST API Usage

| Method & Endpoint | Usage |
| :--- | :--- |
| `GET /repos/{owner}/{repo}/pulls/{n}` | Fetch PR metadata (title, description, base/head branches) |
| `GET /repos/{owner}/{repo}/pulls/{n}/files` | Fetch changed files and unified diff patches |
| `GET /repos/{owner}/{repo}/contents/{path}?ref=` | Fetch full file contents when extra surrounding context is needed |
| `POST /repos/{owner}/{repo}/pulls/{n}/reviews` | Submit review (`body`, inline `comments`, and `event`) |
| `POST /repos/{owner}/{repo}/issues/{n}/comments` | Post general summary comment |
| `POST /repos/{owner}/{repo}/check-runs` | *(Optional)* Report pass/fail check status on the PR |

> **Auth Note:** A Personal Access Token (PAT) works well during development. For production, use a **GitHub App** (App ID + private key -> JWT -> installation token) scoped to **Pull requests (read/write)**, **Contents (read)**, and **Metadata (read)**.

---

## Challenges & Mitigations

| Challenge | Mitigation |
| :--- | :--- |
| **Large diffs & LLM rate limits** | Chunk diffs per file, skip lockfiles/binaries, enforce a max patch size, and add retry/backoff across Groq calls |
| **Hallucinated issues** | Enforce strict `"changed lines only"` prompts with `temperature=0`, cross-check against static tools (Bandit/Semgrep), and add a confidence field |
| **Duplicate comments** | Deduplicate in the Aggregator by `(file, line)` keeping highest severity; update/resolve prior bot comments on new pushes |
| **GitHub inline line mismatch** | Parse patch hunks to map findings to valid `RIGHT`-side diff line numbers; move unmappable findings into the PR summary |
| **10-second webhook timeout** | Verify signature and return `200 OK` immediately while running LangGraph asynchronously in a background worker |
| **Parallel state overwrites** | Use `Annotated[list[dict], operator.add]` on `findings`, and store deduplicated results in a separate key (e.g., `final_findings`) |
| **Secrets exposure** | Store keys in `.env`/secret managers, enforce `X-Hub-Signature-256` verification, and never log tokens |

---

## Data Privacy & Retention

- **Minimal Code Exposure:** Only modified diff patches (and optional targeted file context) are sent to the LLM inference endpoint—not the full repository history.
- **Self-Hosting Option:** Because the system is built on LangChain/LangGraph and OpenAI-compatible endpoints, Groq can be swapped for a self-hosted or VPC-hosted model when reviewing private/proprietary codebases.
- **No Secret Logging:** Webhook payloads and auth tokens must never be persisted in application logs.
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

- [**Architecture, Code Reference & Prompts**](file:///c:/Users/HP/OneDrive/Desktop/null/multi_agent%20_code_reviewer/docs/ARCHITECTURE.md) — LangGraph state design, core Python module templates, agent prompt engineering, JSON schemas, and MCP integration notes.
- [**10-Day Build Plan, Deployment & APIs**](file:///c:/Users/HP/OneDrive/Desktop/null/multi_agent%20_code_reviewer/docs/BUILD_PLAN.md) — Day-by-day implementation roadmap, production deployment pipeline, and testing guide.
