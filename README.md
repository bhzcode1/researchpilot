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
