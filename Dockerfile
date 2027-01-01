# ResearchPilot MVP: Streamlit UI + backend in one image (Hugging Face Docker Space, port 7860).
# Postgres (pgvector) and Redis are external. Set DATABASE_URL, REDIS_URL, GROQ_API_KEY (hosted
# open-source models, default) or a plain model name + OLLAMA_BASE_URL/OLLAMA_MODEL for local
# Ollama, plus TAVILY_API_KEY / LANGSMITH_API_KEY as needed. See .env.example.
FROM python:3.14-slim

COPY --from=ghcr.io/astral-sh/uv:0.12.5 /uv /bin/uv

# HF Spaces run the container as uid 1000
RUN useradd -m -u 1000 user
USER user
# OMP_NUM_THREADS: PyTorch starts one thread per core of the host, not of the container's share;
# 32 threads on 1 CPU embedded a paper 2x slower than 1. Raise it if the container has more CPUs.
ENV HOME=/home/user \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1 \
    OMP_NUM_THREADS=2 \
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
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/_stcore/health', timeout=4)" || exit 1
CMD ["streamlit", "run", "../frontend/streamlit_app.py", "--server.port=7860", "--server.address=0.0.0.0", "--server.maxUploadSize=20"]
