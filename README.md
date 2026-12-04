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

## Quick start

```bash
cp .env.example .env              # fill in keys and model names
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
   GROQ_API_KEY = "..."
   GOOGLE_API_KEY = "..."
   TAVILY_API_KEY = "..."
   LANGSMITH_API_KEY = "..."
   DATABASE_URL = "postgresql+psycopg://...?sslmode=require"
   REDIS_URL = "rediss://..."
   LARGE_MODEL = "..."        # same values as .env
   SMALL_MODEL = "..."
   BACKUP_MODEL = "..."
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
