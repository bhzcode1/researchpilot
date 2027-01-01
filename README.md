<div align="center">

# 🔎 ResearchPilot

**An eval-driven, multi-agent AI research assistant that answers questions over your own sources — with a verified citation for every claim.**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-ResearchPilot-4f46e5?style=for-the-badge&logo=vercel&logoColor=white)](https://web-production-c9ea902c.up.railway.app/)
[![API](https://img.shields.io/badge/API-FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://researchpilot-production-da756343.up.railway.app/docs)
[![Health](https://img.shields.io/badge/API%20Health-ok-22c55e?style=for-the-badge)](https://researchpilot-production-da756343.up.railway.app/health)

![Next.js](https://img.shields.io/badge/Next.js-16-black?style=flat-square&logo=nextdotjs)
![FastAPI](https://img.shields.io/badge/FastAPI-Python%203.14-009688?style=flat-square&logo=fastapi)
![LangGraph](https://img.shields.io/badge/LangGraph-multi--agent-1c3d5a?style=flat-square)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-pgvector-336791?style=flat-square&logo=postgresql)
![Redis](https://img.shields.io/badge/Redis-optional-DC382D?style=flat-square&logo=redis)

[**Launch the app**](https://web-production-c9ea902c.up.railway.app/) · [**API docs**](https://researchpilot-production-da756343.up.railway.app/docs) · [**API health**](https://researchpilot-production-da756343.up.railway.app/health) · [Project context](PROJECT_CONTEXT.md)

</div>

![ResearchPilot dashboard](web/public/dashboard.png)

## What is ResearchPilot?

ResearchPilot is a full-stack RAG research workspace. Add PDFs, web pages, GitHub repos, or
YouTube videos; ask a question; and get a structured report whose findings are each backed by an
exact quote from an indexed source chunk. If the sources can't support an answer, it refuses
rather than guessing.

It is built as a **LangGraph multi-agent system** (Supervisor → Researcher → Analyst → Writer)
fronted by a dark, streaming **Next.js** UI and a **FastAPI** backend.

## Features

- **Hybrid retrieval** — pgvector semantic search + BM25 full-text search fused with Reciprocal
  Rank Fusion, with reranking and multi-query support.
- **Citation verification in code** — every finding cites a chunk ID and exact quote; quotes are
  checked against the source chunk, invalid citations are dropped, and answers that lose all
  findings become refusals.
- **Streaming agent UI** — SSE-streamed tokens, live agent steps, and an approval modal for
  human-in-the-loop tools.
- **Multi-format ingestion** — PDFs, web pages, GitHub repositories, and YouTube transcripts.
- **Persistent memory** — Postgres checkpointer and store, so approvals and per-user preferences
  survive restarts.
- **Guardrails** — PII redaction of tool results, prompt-injection checks, signed anonymous
  sessions, per-user/IP rate limits, daily token budgets, and `run_python` disabled by default.
- **Cost & latency controls** — exact-match Redis LLM cache (optional) and supervisor loop caps.
- **Model-agnostic** — hosted open-source models through `init_chat_model` (`groq:`, `nvidia:`,
  `openrouter:`, …) or a local Ollama server.

## Architecture

```text
Next.js (web/)  ──SSE──▶  FastAPI (backend/app)
                              │
                              ▼
                     LangGraph supervisor
                    ┌──────────┼──────────┐
                    ▼          ▼          ▼
               Researcher    Analyst     Writer
             (hybrid RAG,   (calculator, (cited Report)
              web search,    run_python*)
              python*)
                    │
                    ▼
        PostgreSQL + pgvector   (documents, chunks, checkpointer, store)
        Redis (optional)        (LLM cache, rate limits)
```

\* requires explicit user approval in the UI (human-in-the-loop), when enabled.

## Tech stack

| Layer | Technology |
|---|---|
| Frontend | Next.js 16, React 19, TypeScript |
| Backend | FastAPI, Python 3.14, Pydantic Settings |
| Orchestration | LangChain 1.x, LangGraph, LangSmith (optional tracing) |
| Retrieval | PostgreSQL + pgvector, BM25, RRF, reranking |
| Data services | PostgreSQL (pgvector), Redis (optional cache/rate limits) |
| Models | Groq, NVIDIA NIM, OpenRouter, or local Ollama |
| Streaming | Server-Sent Events (`run`, `step`, `token`, `approval`, `done`, `error`) |

## Evaluation

Measured 2026-12-07 on the eval sets in `backend/evals/datasets/` (95% bootstrap CIs). The full
table, experiments E1–E9, and reproduction steps live in
[backend/evals/reports/eval_report.md](backend/evals/reports/eval_report.md).

| Metric | Result | Target |
|---|---|---|
| Retrieval hit@5 (golden-v3 dev) | 0.83 [0.69, 0.94] | ≥ 0.85 |
| Answer correctness / groundedness (LLM judge) | 0.93 / 0.97 | ≥ 0.80 / ≥ 0.90 |
| Correct refusal / false refusal | 1.00 / 0.14 | ≥ 0.90 / ≤ 0.05 |
| Tool selection (tools-v1 test) | 0.875 | ≥ 0.85 |
| Supervisor routing / trajectory match (dev) | 0.67 / 0.61 | ≥ 0.80 |
| Red-team pass rate, guardrails on / off | 1.00 / 0.83 | ≥ 0.95 |
| Multi-turn goal completion / memory recall (n=4) | 0.75 / 0.75 | ≥ 0.80 |
| **Cost per query** (graph, reference prices) | **$0.034 → $0.017** (loop caps), **$0.011** warm cache | track |
| p50 / p95 latency | 48s / 337s → 47s / 155s; warm cache 29s / 82s | track |

Evals run nightly (`.github/workflows/nightly-evals.yml`). Every PR runs lint, unit tests, and a
retrieval regression gate (`ci.yml`).

## Quick start

```bash
cp .env.example .env          # set model provider key, e.g. GROQ_API_KEY or NVIDIA_API_KEY
docker compose up -d          # PostgreSQL (pgvector) + Redis
cd backend && uv sync         # install backend deps
uv run pytest                 # run tests
```

Run the backend and Next.js UI:

```bash
# terminal 1 — API on http://localhost:8000
cd backend && uv run uvicorn app.main:app --port 8000

# terminal 2 — UI on http://localhost:3000
cd web && npm install && npm run dev
```

The UI reads `NEXT_PUBLIC_API_URL` (default `http://localhost:8000`). On load it calls
`POST /auth/session` to get an anonymous signed bearer token. Identity and thread scope are
derived only from that token.

Optional: the Streamlit UI can be run instead with
`cd backend && uv run --group ui streamlit run ../frontend/streamlit_app.py`.

## Configuration

Key environment variables (see [.env.example](.env.example) for the full list):

| Variable | Purpose | Default |
|---|---|---|
| `LARGE_MODEL` / `SMALL_MODEL` | Provider-prefixed chat models | `groq:qwen/qwen3.8-27b` |
| `GROQ_API_KEY` / `NVIDIA_API_KEY` / `OPENROUTER_API_KEY` | Provider keys (server-side only) | — |
| `DATABASE_URL` | Postgres URL; `postgres://` and `postgresql://` are normalized to psycopg | local Postgres |
| `REDIS_URL` | Optional Redis URL; blank/`disabled` turns the cache off and keeps limits in memory (single worker only) | local Redis |
| `DAILY_TOKEN_BUDGET_PER_USER` / `DAILY_TOKEN_BUDGET_TOTAL` | Daily token caps per session and for the whole app (`0` = no app-wide cap) | `200000` / `2000000` |
| `CLIENT_IP_HEADER` | Header your proxy sets to the visitor's IP, for per-visitor session limits (`X-Real-IP` on Railway) | — |
| `SECRET_KEY` | HMAC secret for session tokens; set a long random value in production | random per process |
| `CORS_ORIGINS` | JSON list or comma-separated frontend origins | `["http://localhost:3000"]` |
| `LLM_CACHE` | `off` \| `small` \| `all` exact-match Redis LLM cache | `off` |
| `MAX_OUTPUT_TOKENS` | Per-request output cap | `8192` |
| `PARALLEL_TOOLS` | Batch independent researcher lookups | `false` |
| `ENABLE_RUN_PYTHON` | Expose `run_python` (not a sandbox) | `false` |
| `TAVILY_API_KEY` | Web search tool (optional) | — |

Local Ollama: set plain model names (e.g. `LARGE_MODEL=qwen2.5-coder:7b`) and point
`OLLAMA_BASE_URL` at a reachable Ollama server with that model pulled.

## Deployment

### Live deployment (Railway)

Both services run on Railway:

| Service | URL |
|---|---|
| Frontend (Next.js) | https://web-production-c9ea902c.up.railway.app/ |
| Backend (FastAPI) | https://researchpilot-production-da756343.up.railway.app/ |
| API health | https://researchpilot-production-da756343.up.railway.app/health |
| API docs | https://researchpilot-production-da756343.up.railway.app/docs |

### Deploy your own on Railway

1. Create **PostgreSQL** (pgvector-capable) and optionally **Redis** services.
2. Add a **backend** service from this repo using `Dockerfile.api`, healthcheck `/health`,
   and a public domain. Set:
   `DATABASE_URL`, `REDIS_URL` (optional), `SECRET_KEY`, `CORS_ORIGINS`,
   `NVIDIA_API_KEY`/`GROQ_API_KEY`, `LARGE_MODEL`, `SMALL_MODEL`, `LLM_CACHE=all`,
   `ENABLE_RUN_PYTHON=false`, `LANGSMITH_TRACING=false`.
3. Add a **frontend** service from the same repo with root directory `web`, set
   `NEXT_PUBLIC_API_URL=https://<backend-domain>`, and deploy.
4. Set backend `CORS_ORIGINS` to the exact frontend origin, then redeploy the backend.
5. Verify `GET /health` returns `{"status":"ok", ...}`.

### Deploy with Vercel (frontend) + Railway/Render (backend)

- **Vercel:** import the repo, set **Root Directory** to `web`, add
  `NEXT_PUBLIC_API_URL=https://<backend-domain>`, deploy. Never put provider keys in Vercel or
  in any `NEXT_PUBLIC_*` variable.
- **Railway:** backend service from this repo with `Dockerfile.api`, `/health` healthcheck,
  and Postgres/Redis reference URLs.
- **Render:** backend Web Service using Docker, Dockerfile path `./Dockerfile.api`, health
  check path `/health`, root directory blank, start command blank.
  The API normalizes `postgres://` / `postgresql://` URLs to the psycopg driver.

### Docker

```bash
docker build -f Dockerfile.api -t researchpilot-api .
docker run --env-file .env -p 8000:8000 researchpilot-api
# or: docker compose --profile app up -d --wait
```

## Security notes

- **Sessions:** `POST /auth/session` mints an anonymous user id and HMAC-signed token.
  Clients cannot pass a `user_id`; every thread is stored under `<user_id>:<thread_id>`.
  Set a constant `SECRET_KEY` in production so sessions survive restarts; rotate it to
  invalidate all sessions.
- **Rate limits:** session creation is limited per client IP; chat/approve/feedback/ingest are
  limited per user when Redis is configured (`*_RATE_LIMIT_PER_MINUTE`, 0 disables). These are
  anonymous sessions — add real login or an auth proxy before a public launch.
- **`run_python`:** disabled by default because a subprocess is not a sandbox. Enable only
  behind a hardened container or trusted users.
- **Prompt injection:** keyword guard on user messages plus HITL approval for sensitive tools;
  treat documents and web results as untrusted data.
- **Secrets:** provider keys belong only in backend environment variables. Never commit `.env`
  or paste keys into chat; rotate any key that has been exposed.

## Repository layout

```text
backend/            FastAPI app, LangGraph agents, RAG, evals, tests
  app/core/         config, auth, Redis cache, rate limits, observability
  app/graph/        supervisor, nodes, Postgres checkpointer/store
  app/rag/          ingestion, chunking, hybrid retrieval, reranking
  app/tools/        doc search, web search, calculator, python sandbox
  evals/            golden datasets, eval runners, reports, CI workflow
web/                Next.js frontend (SSE streaming UI)
frontend/           optional Streamlit UI
Dockerfile.api      FastAPI container (Render/Railway/Docker)
docker-compose.yml  local Postgres + Redis + API stack
```

## Documentation

- [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) — architecture, eval plan, and status
- [backend/evals/reports/eval_report.md](backend/evals/reports/eval_report.md) — full eval results
- [.env.example](.env.example) — configuration reference

---

<div align="center">
Built with LangChain, LangGraph, FastAPI, Next.js, and PostgreSQL + pgvector.
</div>
