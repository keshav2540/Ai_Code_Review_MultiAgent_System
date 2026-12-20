# 10-Day Build Plan, APIs & Deployment Guide

This guide outlines the incremental day-by-day build schedule, external API specifications, local testing workflow, and deployment pipeline for the Multi-Agent AI Code Reviewer (manual on-demand flow).

---

## 1. Step-by-Step Build Plan

|  Day   | Tasks                                                                                                      | Milestone / Deliverable                         |
| :----: | :--------------------------------------------------------------------------------------------------------- | :---------------------------------------------- |
| **1**  | Set up Python 3.11+ venv, repo structure, `backend/.env`, GitHub PAT + Groq API key, and a test repository | Environment and credentials ready               |
| **2**  | Implement `github_client.py` to fetch PR changed files and diff patches; verify via CLI script             | PR diff prints cleanly in terminal              |
| **3**  | Build `state.py` + first specialist agent (`security.py`) with Pydantic structured output                  | Single agent outputs validated JSON issues      |
| **4**  | Add `bug_logic` and `style` agents + wire LangGraph parallel fan-out/fan-in (`graph.py`)                   | Parallel multi-agent graph executes end-to-end  |
| **5**  | Implement `aggregate` (dedupe, severity rank, decision) and `summarize` nodes                              | Clean, deduplicated findings + review summary   |
| **6**  | Implement `post_review` to submit inline PR comments; add diff hunk line-mapping logic                     | Real inline review comments appear on GitHub PR |
| **7**  | Build FastAPI manual review endpoints (`/files/preview`, `/review`, `/full-review`, SSE streams)           | On-demand reviews run via API and UI            |
| **8**  | Add `performance` and `tests` agents, LangSmith tracing, token budgeting, and retry/backoff error handling | Robust 5-agent production pipeline              |
| **9**  | Containerize with Docker, deploy backend and frontend, and optionally convert PAT auth to a GitHub App     | Publicly hosted manual review studio            |
| **10** | Finalize README, record demo GIF, and optionally add Postgres/SQLite review history                        | Portfolio-ready release                         |

---

## 2. Deployment Pipeline

```mermaid
flowchart LR
    UI["Code Review Studio (React UI)"] --> FastAPI["FastAPI Backend (/review, /full-review, /files/preview)"]
    FastAPI --> LG["LangGraph + Groq (Llama 3.3 70B)"]
    LG --> UI
    LG -->|Only when dry_run=false| GH["GitHub Review Comments"]
```

---

## 3. API Integration Details

### A) Groq LLM API

- **Endpoint:** OpenAI-compatible `https://api.groq.com/openai/v1/chat/completions`
- **LangChain Client:** `ChatGroq` using `GROQ_API_KEY`
- **Models:** `llama-3.3-70b-versatile` for specialist code analysis; `8B Instant` for lighter summarization or classification tasks (verify current model IDs in the Groq console).
- **Rate Limits:** Free tier enforces requests-per-minute and tokens-per-minute limits. Enforce token budgets, chunk large diffs by file, skip lockfiles/binary diffs, and add exponential backoff/retries between agent calls.

### B) GitHub App Authentication (Production)

For production deployments beyond a personal PAT:

1. Create a GitHub App with permissions:
   - **Pull requests:** Read & write
   - **Contents:** Read-only
   - **Metadata:** Read-only
2. Generate a short-lived JWT using the App ID + private key.
3. Exchange the JWT for a per-repository installation access token.

---

## 4. Local Testing Workflow

1. **Test via Manual Endpoint First:** Start with `POST /review` (`{"repo": "owner/repo", "pr_number": 1, "dry_run": true}`) or `POST /full-review`.
2. **Preview Token-Aware File Selection:** Call `POST /files/preview` (or click **Load Files** in Code Review Studio) to inspect per-file token estimates before running the agents.
3. **Create a Deliberately Buggy Test PR:** Include a hardcoded API key, a string-concatenated SQL query, an N+1 query inside a loop, a missing null check, and untested new logic to verify all 5 agents fire accurately.
