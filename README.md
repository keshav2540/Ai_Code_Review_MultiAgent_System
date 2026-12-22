# Multi-Agent AI Code Reviewer (Code Review Studio)

An on-demand GitHub Pull Request and Full Code review system built with **LangGraph**, **LangChain**, **Groq**, **FastAPI**, **MongoDB Atlas**, **Pydantic v2**, and **React (Vite + TypeScript)**.

Enter a repository (`owner/repo`) and PR number (or branch/path in Full Code mode), optionally pick files within a token budget, and run **6 specialized AI agents** alongside **deterministic static checks** (no LLM). Results are deduplicated with function-level clustering, classified by content, scrubbed of secrets, summarized deterministically, and streamed live to the UI over SSE.

---

## Table of Contents

- [Features](#features)
- [Architecture](#architecture)
- [Specialist Agents & Quality Gates](#specialist-agents--quality-gates)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Local Development](#local-development)
- [Environment Variables](#environment-variables)
- [Deployment (Render + Vercel)](#deployment-render--vercel)
- [API Endpoints](#api-endpoints)
- [Security & Secret Redaction](#security--secret-redaction)

---

## Features

- **Two Review Modes:**
  - **PR Review:** Reviews changed unified diff hunks (`dry_run=true` by default). Posts up to 25 inline comments + summary to GitHub only when `dry_run=false`.
  - **Full Code Review:** Reviews scoped repository branches/paths with pre-fetch junk filtering (`node_modules/`, `.git/`, `dist/`, `build/`, `venv/`, `__pycache__/`). Never posts to GitHub.
- **Per-Mode Run History:** PR Review mode shows only PR run history; Full Code mode shows only Full Code run history.
- **Deterministic Checks (Full Code, No LLM):** Missing declared dependencies in `node_modules` (`critical` `runtime`), tracked `node_modules` (`high` `git-hygiene`), `node --check` on JS, `ejs.compile`/scriptlet checks, git-history secret scan (with fallback for commits truncated by GitHub's API), missing `main` file, unused dependencies, `npm start` depending on `devDependencies`, missing `.env.example`, `express.static` after routes, `PORT` fallback, missing global error-handling middleware, duplicate images, empty templates, and tracked `data/*.json`.
- **Cross-File Verification & Clustering:**
  - Verifies EJS partial includes (e.g., `views/partials/head.ejs`) to drop false-positive duplicate `</head>` / missing `<html>` findings and emit the single root issue on the partial.
  - Clusters findings by `(file, enclosing_function, root_symptom)` using Python `ast` and `tree-sitter`/regex for JS. Keeps highest severity, all unique `lines`, real `±1` source evidence, and appends `(+N more)` only to `message`.
- **Content-Based Categorization & Severity Calibration:**
  - Hardcoded secrets are always `security`; `security` is only assigned for genuine security risks (secrets, `eval`/`exec`, injection, path traversal, auth, CSRF, XSS, deserialization, weak crypto).
  - `tests` findings are always `low`; missing startup modules and committed secrets are `critical`; hanging error handlers are at least `high`.
- **Multi-Key Groq Pool & LLM Reliability:**
  - Per-user AES-256-GCM encrypted Groq API keys with model-first, then key fallback (`LLMRouter`) and independent per-`(key, model)` 60s sliding-window TPM limiters.
  - Bounded concurrency (max 3 parallel specialist agents), exponential backoff + jitter on `RateLimit`/`Timeout`/`Connection` errors, HTTP `413` split-and-retry, automatic `404` model skip, empty-response retry with doubled `max_tokens` (capped at `8000`) and low reasoning effort, and tolerant JSON parsing with a single strict retry.
  - Non-fatal `INVALID_LLM_SCHEMA` warnings appear as dismissible toast pop-ups instead of cluttering the Errors drawer.
- **Deterministic Summary & Structured Output:**
  - Every finding includes `id`, `severity`, `category`, `file`, `lines`, `title`, `description`, `evidence`, `impact`, and `recommendation` (plus `suggestion`, `code_fix`, `line_unverified`, `fix_needs_review`, `merged_agents`).
  - Severity table, category counts, and **Top 5 Priorities** are computed strictly in code; the LLM writes only a single short qualitative narrative sentence with no numbers.
  - Per-step timings (`step_durations_ms`) are recorded in `pipeline_steps` and `metrics`.

---

## Architecture

```mermaid
flowchart LR
    UI["React UI (Code Review Studio)"] --> API["FastAPI (JWT Cookie Auth + CSRF + Rate Limit + SSE)"]
    API --> Fetch["fetch_diff / fetch_repo_files (Pre-fetch junk filter)"]
    Fetch --> Det["deterministic_checks (full_code only, no LLM)"]
    Det --> Agents["specialist_groups (LLMRouter, max concurrency 3)"]
    Agents --> Recheck["coverage_recheck (AST/JS/EJS coverage)"]
    Recheck --> Agg["aggregate (template verify, cluster, calibrate, redact)"]
    Agg --> FV["fix_verifier (syntax & conflict checks)"]
    FV --> Sum["summarize (deterministic table + Top 5 + 1-line narrative)"]
    Sum --> Post["post_review (PR mode & dry_run=false only)"]
```

> **Note:** Both `backend/Dockerfile` and `backend/Procfile` run Uvicorn with `--workers 1` because `TokenLimiter` windows and `LLMRouter` cooldowns are held in memory per process.

---

## Specialist Agents & Quality Gates

| Component | Role |
| :-- | :-- |
| `security` | Secrets, injections, XSS, CSRF, auth/permissions, path traversal, unsafe `eval`/`exec`, weak crypto |
| `bug_logic` | Logic defects, edge cases, undefined variables, unhandled exceptions, resource leaks |
| `data_flow` | Cross-file type/shape bugs across controllers, models, DB utils, and sampled `data/*.json` (string-vs-number IDs, orphan refs, un-awaited saves before redirect) |
| `performance` | N+1 queries, nested loops, blocking I/O, missing caching/indexes, unbounded memory growth *(routed to controllers & models)* |
| `style` | Maintainability, dead code, unused imports/vars, naming, docstrings |
| `tests` | Missing unit/edge-case test coverage *(always `low`, routed to controllers & models)* |
| `deterministic_checks` | Static, runtime, and git-hygiene checks without LLM calls (`full_code` mode) |
| `aggregate` / `fix_verifier` / `summarize` | Cross-file partial verification, function-level clustering, real source evidence, patch syntax/conflict validation, secret redaction, and deterministic summary |

---

## Tech Stack

| Layer | Technology |
| :-- | :-- |
| **Backend** | Python 3.12+, FastAPI, Uvicorn, Pydantic v2 |
| **AI Orchestration** | LangGraph, LangChain (`langchain-groq`, `langchain-core`), Groq |
| **Code Parsing** | Python `ast`, `tree-sitter` + `tree-sitter-javascript` |
| **GitHub** | PyGithub (REST API with retry/backoff) |
| **Database & Auth** | MongoDB Atlas (`pymongo[srv]`), Argon2 (`argon2-cffi`), JWT (`PyJWT`), AES-256-GCM (`cryptography`) |
| **Frontend** | React 19, Vite 6, TypeScript, Lucide Icons |
| **Deploy** | Docker / Render (backend) + Vercel (frontend) |

---

## Project Structure

```text
multi_agent _code_reviewer/
├── backend/
│   ├── app/
│   │   ├── main.py                  # FastAPI app, routes, SSE streaming, per-step timing
│   │   ├── config.py                # Env settings, model fallback, TPM limits, secret defs
│   │   ├── auth.py                  # Argon2 + httpOnly JWT cookie auth
│   │   ├── crypto_service.py        # AES-256-GCM per-user secret encryption
│   │   ├── db.py                    # MongoDB Atlas client & collections
│   │   ├── key_pool.py              # Encrypted multi-key Groq KeyPool
│   │   ├── llm_router.py            # Model-first, key-fallback router with cooldowns
│   │   ├── token_limiter.py         # Per-(key, model) 60s TPM limiter & file caches
│   │   ├── rate_limit.py            # MongoDB-backed per-user/IP rate limiter
│   │   ├── log_filter.py            # Secret redaction (logs, strings, recursive dicts/lists)
│   │   ├── errors.py                # Structured ReviewError catalog & exception mapping
│   │   ├── request_keys.py          # Request-scoped decrypted key vault
│   │   ├── settings_routes.py       # /settings/secrets, /settings/preferences, /settings/keys
│   │   ├── github_client.py         # PR/repo fetchers, junk filter, git-history secret scan, posting
│   │   ├── deterministic_checks.py  # Non-LLM static/runtime/git-hygiene checks
│   │   ├── graph.py                 # PR Review & Full Code LangGraph StateGraphs
│   │   ├── state.py                 # ReviewState & Pydantic finding schemas
│   │   ├── prompts.py               # Untrusted-delimiter prompts
│   │   └── agents/
│   │       ├── base.py              # Tolerant JSON parser, retry/backoff, file routing
│   │       ├── groups.py            # Bounded parallel execution (max concurrency 3)
│   │       ├── quality.py           # Content categories, clustering, evidence, template & fix checks
│   │       ├── aggregator.py        # Normalization, deterministic summary & Top-5 priorities
│   │       ├── security.py
│   │       ├── bug_logic.py
│   │       ├── data_flow.py
│   │       ├── performance.py
│   │       ├── style.py
│   │       └── tests.py
│   ├── requirements.txt
│   ├── Dockerfile
│   ├── Procfile
│   └── .env.example
├── frontend/
│   ├── src/
│   │   ├── App.tsx                  # Mode switcher, per-mode run history, toast warnings, tabs
│   │   ├── api.ts                   # REST & SSE client
│   │   ├── types.ts
│   │   └── components/              # AuthPage, ConfigPanel, SettingsPage, KeyPoolSection, PipelineBar, KpiCards, ErrorDrawer
│   ├── public/code-review.svg
│   ├── package.json
│   ├── vercel.json
│   └── .env.example
└── README.md
```

---

## Local Development

### 1. Backend

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
copy .env.example .env
```

Set the required server variables in `backend/.env`:

```ini
MONGODB_URI=mongodb+srv://<user>:<password>@<cluster>.mongodb.net/
MONGODB_DB_NAME=reviewbot_studio
JWT_SECRET=<at-least-16-char-random-secret>
ENCRYPTION_KEY=<base64-encoded-32-random-bytes>
APP_ENV=development
COOKIE_SECURE=false
COOKIE_SAMESITE=lax
CORS_ALLOWED_ORIGINS=http://localhost:5173,http://127.0.0.1:5173,http://[::1]:5173
```

Generate secrets with Python:

```powershell
python -c "import secrets;print(secrets.token_urlsafe(32))"
python -c "import os,base64;print(base64.b64encode(os.urandom(32)).decode())"
```

Start the API server:

```powershell
.\.venv\Scripts\uvicorn.exe app.main:app --reload --port 8000 --workers 1
```

### 2. Frontend

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`, register/sign in, open **Settings**, and save your **GitHub Token** (`ghp_...` / `github_pat_...`) and one or more **Groq API Keys** (`gsk_...`). Keys are encrypted per user in MongoDB Atlas.

Production build check:

```powershell
cd frontend
npm run build
```

---

## Environment Variables

### Backend (`backend/.env` / Render)

| Variable | Required | Description |
| :-- | :-- | :-- |
| `MONGODB_URI` | Yes | MongoDB Atlas connection string (`mongodb+srv://...`) |
| `MONGODB_DB_NAME` | Yes | Database name (default `reviewbot_studio`) |
| `JWT_SECRET` | Yes | Session signing key (minimum 16 characters) |
| `ENCRYPTION_KEY` | Yes | Base64-encoded 32-byte key for AES-256-GCM secret encryption |
| `ENCRYPTION_KEY_VERSION` | No | Key version integer (default `1`) |
| `APP_ENV` | Yes | `development` or `production` |
| `COOKIE_SECURE` | Yes | Must be `true` when `APP_ENV=production` or `COOKIE_SAMESITE=none` |
| `COOKIE_SAMESITE` | No | `lax` (recommended with Vercel `/api` proxy), `strict`, or `none` |
| `CORS_ALLOWED_ORIGINS` | Yes | Comma-separated exact frontend origins (no `*`) |
| `GROQ_MODEL` | No | Default Groq model ID |
| `MODEL_FALLBACK` | No | Ordered JSON array or CSV of fallback Groq models |
| `AGENT_MODELS` | No | Optional JSON map overriding starting model per agent |
| `TPM_LIMIT` / `TPM_LIMIT_<MODEL>` | No | Per-model tokens-per-minute limits |
| `MAX_PROMPT_TOKENS` | No | Per-call prompt token cap (default `3500`) |
| `MAX_OUTPUT_TOKENS` | No | Default output `max_tokens` (default `4096`) |
| `MAX_CONCURRENCY` | No | Override parallel agent count (specialist group runner caps at `3`) |
| `MAX_CONCURRENT_REVIEWS` | No | Global simultaneous review cap (default `5`) |
| `TRUST_PROXY_HOPS` | No | Reverse proxy hop count (Render: `1`) |
| `DEMO_USER_ID` / `DEMO_PASSWORD` | No | Optional one-click demo account (disabled when blank) |

### Frontend (`frontend/.env` / Vercel)

| Variable | Description |
| :-- | :-- |
| `VITE_API_BASE_URL` | `http://localhost:8000` locally, `/api` on Vercel with `vercel.json` proxy |

---

## Deployment (Render + Vercel)

### Backend on Render (Docker or Python Web Service)
1. Ensure all files in `backend/app/` and `frontend/src/` are committed to Git.
2. Create a Render Web Service with Root Directory `backend`:
   - Using `Dockerfile` (already runs `uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1`), **or**
   - Native Python using `Procfile` start command.
   - *(Optional)* Install Node.js in the Dockerfile if you want `node --check` and JS/EJS patch syntax checks active inside the container.
3. Configure all required production environment variables (`MONGODB_URI`, `MONGODB_DB_NAME`, `JWT_SECRET`, `ENCRYPTION_KEY`, `APP_ENV=production`, `COOKIE_SECURE=true`, `COOKIE_SAMESITE=lax`, `CORS_ALLOWED_ORIGINS=https://<your-vercel-domain>`).
4. Set `MODEL_FALLBACK` and `GROQ_MODEL` to models enabled on your Groq account.
5. Verify `GET https://<your-render-service>.onrender.com/health` returns `{"status": "ok"}`.

### Frontend on Vercel
1. Replace `YOUR-RENDER-SERVICE.onrender.com` in `frontend/vercel.json` with your real Render service URL.
2. Import the repository in Vercel with Root Directory `frontend` and Build Command `npm run build` (Output Directory `dist`).
3. Set `VITE_API_BASE_URL=/api` in Vercel Project Environment Variables.
4. Deploy. All `/api/*` requests proxy same-origin to Render so `httpOnly` + `SameSite=lax` session cookies work cleanly.

---

## API Endpoints

| Method & Path | Auth | Description |
| :-- | :-- | :-- |
| `GET /health` | No | Uptime check (`{"status": "ok"}`) |
| `POST /auth/register`, `POST /auth/login`, `POST /auth/logout`, `GET /auth/me` | Mixed | User accounts & session cookie management |
| `GET / PUT /settings/secrets`, `POST /settings/secrets/test` | Yes | Per-user encrypted `GITHUB_TOKEN` & `GROQ_API_KEY` (masked previews only) |
| `GET / PUT /settings/preferences` | Yes | Per-user Groq model preference |
| `GET / POST /settings/keys`, `PATCH / DELETE /settings/keys/{id}`, `POST /settings/keys/{id}/test`, `GET /settings/keys/stats` | Yes | Multi-key Groq pool management & cooldown stats |
| `POST /prs/suggest` | Yes | List recent PRs for a repository |
| `POST /paths/suggest` | Yes | List branches and non-junk directories |
| `POST /files/preview` | Yes | Token-aware file list for PR or Full Code mode |
| `POST /review`, `POST /review/stream` | Yes | Trigger PR review (sync or SSE; `dry_run=true` default) |
| `POST /full-review`, `POST /full-review/stream` | Yes | Trigger Full Code review (sync or SSE; never posts to GitHub) |
| `GET /reviews`, `GET /reviews/{id}`, `DELETE /reviews` | Yes | List, inspect, or clear the logged-in user's review history |

---

## Security & Secret Redaction

- **Per-user encrypted storage:** `GITHUB_TOKEN`, `GROQ_API_KEY`, and pooled keys are encrypted with AES-256-GCM (fresh 12-byte nonce, per-user/key AAD) and decrypted only in memory for the duration of a single request.
- **No secret leakage:** `redact_secrets()` and `redact_secrets_deep()` redact `sk-`, `gsk_`, `ghp_`/`gho_`/`ghu_`/`ghs_`/`ghr_`/`github_pat_`, `AKIA`/`ASIA`, `AIza`, `xox*-`, DB URL credentials, auth headers, and literal values assigned to names matching `(key|secret|token|password|passwd|api)` across logs, findings, `evidence`, `code_fix`, summaries, stored MongoDB records, and GitHub payloads.
- **Prompt-injection isolation:** Untrusted code, diffs, `.reviewbot.yml`, and `CONTRIBUTING.md` are wrapped in `<untrusted_*>` delimiters.
- **CSRF & Cookie protection:** `httpOnly` JWT cookies paired with `Origin`/`Referer` validation against `CORS_ALLOWED_ORIGINS` on state-changing requests.
- **Never commit `.env`:** Keep real secrets only in local `backend/.env` or your host's environment variable settings.
