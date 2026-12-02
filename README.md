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

## Deploy (Hugging Face Space + Neon + Upstash)

The root `Dockerfile` builds the Streamlit UI and backend into one image; Postgres and Redis are
external.

1. **Neon**: create a project and copy its connection string. Use it as
   `postgresql+psycopg://USER:PASSWORD@HOST/DB?sslmode=require`. The app creates the pgvector
   extension and tables on first use.
2. **Upstash**: create a Redis database and copy its `rediss://...` URL.
3. **Hugging Face**: create a Space with SDK "Docker" (blank template); keep it **private** until
   there is a login (anyone with the URL can spend your API quota). In Settings, add:
   - Secrets: `GROQ_API_KEY`, `GOOGLE_API_KEY`, `TAVILY_API_KEY`, `LANGSMITH_API_KEY`,
     `DATABASE_URL`, `REDIS_URL`
   - Variables: `LARGE_MODEL`, `SMALL_MODEL`, `BACKUP_MODEL` (same values as `.env`),
     `LANGSMITH_TRACING=true`, `LANGSMITH_PROJECT=researchpilot-prod`
4. Push this repo to the Space (the first push replaces the Space's placeholder commit):

   ```bash
   git remote add space https://huggingface.co/spaces/<hf-user>/researchpilot
   git push --force space main
   ```

   Later deploys: `git push space main`. The Space rebuilds on every push.
