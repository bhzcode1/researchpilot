---
# Hugging Face Space config (the Space builds the root Dockerfile); GitHub shows this as a table
title: ResearchPilot
emoji: 🔎
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# ResearchPilot

Eval-driven multi-agent research assistant built with LangChain, LangGraph and LangSmith.
Every claim in a report is cited to a source chunk; unanswerable questions are refused.

See [PROJECT_CONTEXT.md](PROJECT_CONTEXT.md) for architecture, eval plan and status.

**Live app and demo video:** not published yet (see [Deploy](#deploy-streamlit-community-cloud--neon--upstash)).

## How it works

```
question → supervisor (small model) → researcher (search_documents, web_search, calculator,
           run_python*, draft_email*) → analyst (calculator, run_python*) → writer → cited Report
* needs the user's approval (human-in-the-loop)
```

- **Retrieval:** hybrid search (pgvector + BM25, reciprocal rank fusion) over the user's PDFs,
  web pages, GitHub repos and YouTube transcripts.
- **Citations:** every finding cites a chunk, and quotes are checked against it in code. Citations
  that don't match are dropped, and an answer that loses all its findings becomes a refusal.
- **Guardrails:** PII redaction of tool results, a prompt-injection guard on sensitive tools,
  per-user daily token budget, signed session tokens, per-user/IP rate limits, `run_python` off
  by default (it is not a sandbox).
- **Memory:** Postgres checkpointer and store, so approvals survive restarts and per-user report
  preferences persist.
- **Cost:** a Redis LLM cache and supervisor loop caps.
- **Models:** hosted open-source models through an API key by default (Groq `qwen/qwen3.8-27b`;
  any `provider:model` name accepted by `init_chat_model`, e.g. `nvidia:...`). A local Ollama
  server is optional (plain, non-prefixed model names).

## Metrics

Measured 2026-12-07 on the eval sets in `backend/evals/datasets/`, 95% bootstrap CIs. The full
table, every experiment (E1–E9) and how to reproduce them are in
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
| **Cost per query** (graph, reference prices) | **$0.034 → $0.017** (loop caps), **$0.011** on a warm cache | track |
| p50 / p95 latency | 48s / 337s → 47s / 155s; warm cache 29s / 82s | track |

Evals run nightly (`.github/workflows/nightly-evals.yml`). Every PR runs lint, the unit tests and
a retrieval regression gate (`ci.yml`).

## Quick start

```bash
cp .env.example .env              # set GROQ_API_KEY (and TAVILY/LANGSMITH keys as needed)
docker compose up -d              # Postgres (pgvector) + Redis
cd backend && uv sync             # install deps
uv run pytest                     # run tests
```

The default model config uses Groq's OpenAI-compatible API with open-source models:
`LARGE_MODEL=groq:qwen/qwen3.8-27b`, `SMALL_MODEL=...`, `JUDGE_MODEL=...` and `GROQ_API_KEY`.
To self-host instead, set a plain model name (for example `LARGE_MODEL=qwen2.5-coder:7b`,
`SMALL_MODEL=qwen2.5-coder:7b`, `JUDGE_MODEL=qwen2.5-coder:7b`) and point `OLLAMA_BASE_URL` at a
reachable Ollama server with that model pulled.

`ENABLE_RUN_PYTHON=false` is the default: the `run_python` tool is not exposed to agents because
a child process is not a real sandbox. Set `ENABLE_RUN_PYTHON=true` only for trusted users or
inside a hardened container.

## Run the UI locally

```bash
cd backend && uv run --group ui streamlit run ../frontend/streamlit_app.py
```

Or the Next.js UI (live agent steps, approval modal) on the FastAPI backend:

```bash
cd backend && uv run uvicorn app.main:app --port 8000   # terminal 1
cd web && npm install && npm run dev                    # terminal 2, http://localhost:3000
```

The UI calls `NEXT_PUBLIC_API_URL` (default `http://localhost:8000`); the backend allows the
origins in `CORS_ORIGINS`. On load the UI calls `POST /auth/session` to get an anonymous signed
session token, then sends it as `Authorization: Bearer <token>` on all user-scoped requests; the
API derives the user and thread scope from the token, never from the request body. To deploy the
UI on Vercel, set the project's root directory to `web/` and set `NEXT_PUBLIC_API_URL` to the
public backend URL.

The FastAPI backend can be containerised with `Dockerfile.api` (port 8000, healthcheck on
`GET /health`):

```bash
docker build -f Dockerfile.api -t researchpilot-api .
docker run --env-file .env -p 8000:8000 researchpilot-api
# or: docker compose --profile app up -d   # starts the api next to compose Postgres + Redis
```

Set `CORS_ORIGINS='["https://your-vercel-domain"]'` and a long random `SECRET_KEY` in the API
environment. `GET /health` returns 200 when Postgres, Redis and the LLM provider (API key or
Ollama model) are reachable and 503 otherwise.

## Deploy Next.js + FastAPI with Vercel and Render

1. **Vercel frontend:** import this GitHub repo, set **Root Directory** to `web/`, keep the
   Next.js preset/default build command, and deploy once to get the production domain.
2. **Render data services:** create a PostgreSQL database with the `pgvector` extension available
   (or run `CREATE EXTENSION IF NOT EXISTS vector;` once). Redis is optional (used for LLM cache
   and rate limiting); if you don't provision Redis, set `REDIS_URL=` (empty).
   The API normalizes `postgres://` / `postgresql://` URLs to the psycopg 3 SQLAlchemy driver.
3. **Render API:** create a new **Web Service** from this GitHub repo using **Docker**.
   - Dockerfile path: `./Dockerfile.api`
   - Health check path: `/health`
   - Add environment variables (use Render internal connection URLs where available):

   ```text
   DATABASE_URL=<Render Postgres internal/external URL>
   REDIS_URL=<Render Redis internal URL>
   SECRET_KEY=<new random value, unique to this deployment>
   CORS_ORIGINS=["https://<your-vercel-production-domain>"]
   LARGE_MODEL=nvidia:nvidia/nemotron-3-ultra-550b-a55b
   SMALL_MODEL=nvidia:nvidia/nemotron-3.5-super-vl-120b-a12b
   NVIDIA_API_KEY=<backend secret>
   TAVILY_API_KEY=<optional backend secret for web search>
   LLM_CACHE=all
   MAX_OUTPUT_TOKENS=8192
   PARALLEL_TOOLS=false
   ENABLE_RUN_PYTHON=false
   LANGSMITH_TRACING=false
   ```

   Generate `SECRET_KEY` locally with `python -c "import secrets; print(secrets.token_urlsafe(48))"`;
   paste the value into Render only. Do **not** put API keys in Vercel or any `NEXT_PUBLIC_*`
   variable. Add `OPENROUTER_API_KEY` + `JUDGE_MODEL=openrouter:openrouter/free` only if you want
   to run evaluation judging.
4. **Connect frontend:** in Vercel add `NEXT_PUBLIC_API_URL=https://<your-render-api-domain>` and
   redeploy. Make sure Render `CORS_ORIGINS` matches the exact Vercel origin (no trailing slash).
5. **Verify:** open `https://<render-api-domain>/health` (expect `{"status":"ok"...}`), then test
   ingest + chat in the deployed Vercel UI and confirm citations appear.

## Deploy Next.js + FastAPI with Vercel and Railway

Same as above, but on Railway: create PostgreSQL + Redis, deploy the API from this repo with
`RAILWAY_DOCKERFILE_PATH=Dockerfile.api`, set `/health` as healthcheck, and use Railway service
reference variables for `DATABASE_URL`/`REDIS_URL`.

## Security model (read before a public launch)

- **Sessions:** `POST /auth/session` mints an anonymous user id + HMAC-signed token
  (`<user_id>.<exp>.<sig>`). The token is the only source of identity; clients cannot pass a
  `user_id`, and every thread is stored under `<user_id>:<thread_id>`. Set `SECRET_KEY` so tokens
  survive restarts and work across multiple workers. Rotate it to invalidate all sessions.
- **Rate limits:** session creation is limited per client IP; chat/approve/feedback/ingest are
  limited per user (Redis fixed window; set the `*_RATE_LIMIT_PER_MINUTE` values, 0 disables).
  These are anonymous sessions, so add real login (or an upstream auth proxy) for accountability.
- **`run_python`:** disabled by default (`ENABLE_RUN_PYTHON=false`) because a subprocess can read
  files and reach the network on the host. Enable only behind a real sandbox/container.
- **Prompt injection guard** is a keyword check on the user's own message plus HITL approval for
  sensitive tools; treat documents and web results as untrusted data.

## Deploy (Streamlit Community Cloud + Neon + Upstash)

Free hosting. Postgres and Redis are external, and the default model provider is a hosted
open-source API key (Groq). No Ollama host is required unless you choose local models.

1. **Neon**: create a project and copy its connection string. Use it as
   `postgresql+psycopg://USER:PASSWORD@HOST/DB?sslmode=require`. The app creates the pgvector
   extension and tables on first use.
2. **Upstash**: create a Redis database and copy its `rediss://...` URL.
3. **Groq**: create an API key at console.groq.com (free tier) and set `GROQ_API_KEY`.
4. **Streamlit Community Cloud** (share.streamlit.io, sign in with GitHub): Create app, choose
   this repo, branch `main`, main file `frontend/streamlit_app.py`. In Advanced settings pick
   Python 3.13 and paste the secrets as TOML (top-level keys become environment variables):

   ```toml
   GROQ_API_KEY = "..."
   LARGE_MODEL = "groq:qwen/qwen3.8-27b"
   SMALL_MODEL = "groq:qwen/qwen3.8-27b"
   JUDGE_MODEL = "groq:qwen/qwen3.8-27b"
   TAVILY_API_KEY = "..."
   LANGSMITH_API_KEY = "..."
   DATABASE_URL = "postgresql+psycopg://...?sslmode=require"
   REDIS_URL = "rediss://..."
   LLM_CACHE = "all"          # Redis LLM cache (E9); "off" to disable
   LANGSMITH_TRACING = "true"
   LANGSMITH_PROJECT = "researchpilot-prod"
   # Keep run_python off unless the host is sandboxed:
   ENABLE_RUN_PYTHON = "false"
   ```

   Optional local Ollama instead of Groq: set plain model names (`LARGE_MODEL = "qwen2.5-coder:7b"`,
   etc.) and `OLLAMA_BASE_URL` / `OLLAMA_MODEL` pointing at a reachable Ollama host.

   Keep the app private unless you accept that any visitor can spend your API quota; the
   Streamlit UI has no login (each browser session is a server-generated user id). It redeploys
   on every push to `main`.

Dependencies come from `frontend/requirements.txt`, exported from `backend/uv.lock` with CPU-only
torch pinned by wheel URL. After changing dependencies, re-export it (`uv export --no-dev --group ui
--no-hashes --no-emit-project`) and swap the `torch==...+cpu` line for the wheel-URL lines.

The root `Dockerfile` (port 7860) runs the same app on any Docker host, e.g. a Hugging Face Docker
Space (needs HF PRO).
