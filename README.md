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
  per-user daily token budget.
- **Memory:** Postgres checkpointer and store, so approvals survive restarts and per-user report
  preferences persist.
- **Cost:** a Redis LLM cache and supervisor loop caps.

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
cp .env.example .env              # set Ollama URL/model and tool/API keys
docker compose up -d              # Postgres (pgvector) + Redis
cd backend && uv sync             # install deps
uv run pytest                     # run tests
```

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
origins in `CORS_ORIGINS`. To deploy it on Vercel, set the project's root directory to `web/`.

## Deploy (Streamlit Community Cloud + Neon + Upstash)

Free hosting. Postgres and Redis are external.

1. **Neon**: create a project and copy its connection string. Use it as
   `postgresql+psycopg://USER:PASSWORD@HOST/DB?sslmode=require`. The app creates the pgvector
   extension and tables on first use.
2. **Upstash**: create a Redis database and copy its `rediss://...` URL.
3. **Streamlit Community Cloud** (share.streamlit.io, sign in with GitHub): Create app, choose
   this repo, branch `main`, main file `frontend/streamlit_app.py`. In Advanced settings pick
   Python 3.13 and paste the secrets as TOML (top-level keys become environment variables):

   ```toml
   TAVILY_API_KEY = "..."
   LANGSMITH_API_KEY = "..."
   DATABASE_URL = "postgresql+psycopg://...?sslmode=require"
   REDIS_URL = "rediss://..."
   OLLAMA_BASE_URL = "http://<ollama-host>:11434" # must be reachable from the app host
   OLLAMA_MODEL = "qwen2.5-coder:7b"
   LLM_CACHE = "all"          # Redis LLM cache (E9); "off" to disable
   LANGSMITH_TRACING = "true"
   LANGSMITH_PROJECT = "researchpilot-prod"
   ```

   Keep the app **private** until there is a login (anyone with the URL can spend your API
   quota). It redeploys on every push to `main`.

Dependencies come from `frontend/requirements.txt`, exported from `backend/uv.lock` with CPU-only
torch pinned by wheel URL. After changing dependencies, re-export it (`uv export --no-dev --group ui
--no-hashes --no-emit-project`) and swap the `torch==...+cpu` line for the wheel-URL lines.

The root `Dockerfile` (port 7860) runs the same app on any Docker host, e.g. a Hugging Face Docker
Space (needs HF PRO).
