# ResearchPilot MVP: Streamlit UI + backend in one image (Hugging Face Docker Space, port 7860).
# Postgres (pgvector) and Redis are external: set DATABASE_URL, REDIS_URL and the API keys
# (GROQ_API_KEY, GOOGLE_API_KEY, TAVILY_API_KEY, LANGSMITH_API_KEY) plus LARGE_MODEL,
# SMALL_MODEL, BACKUP_MODEL as Space secrets/variables.
FROM python:3.14-slim

COPY --from=ghcr.io/astral-sh/uv:0.12.5 /uv /bin/uv

# HF Spaces run the container as uid 1000
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    PATH=/home/user/app/backend/.venv/bin:$PATH
WORKDIR /home/user/app

# deps first so code edits don't reinstall them
COPY --chown=user backend/pyproject.toml backend/uv.lock backend/
RUN cd backend && uv sync --frozen --no-dev --group ui --no-install-project
COPY --chown=user backend backend
COPY --chown=user frontend frontend
RUN cd backend && uv sync --frozen --no-dev --group ui
# bake the embedding model in: no 130 MB download on every cold start
RUN python -c "from sentence_transformers import SentenceTransformer as S; S('BAAI/bge-small-en-v1.5')"

WORKDIR /home/user/app/backend
EXPOSE 7860
CMD ["streamlit", "run", "../frontend/streamlit_app.py", "--server.port=7860", "--server.address=0.0.0.0", "--server.maxUploadSize=20"]
