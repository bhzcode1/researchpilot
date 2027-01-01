"""App settings, loaded once from environment variables (and the repo-root .env)."""

import json
from functools import lru_cache
from typing import Annotated, Literal

from dotenv import load_dotenv
from pydantic import field_validator
from pydantic_settings import BaseSettings, NoDecode

# Export .env into os.environ so provider SDKs and LangSmith find their API keys too.
load_dotenv()


class Settings(BaseSettings):
    """Non-secret config. API keys stay in the environment; provider SDKs read them directly."""

    # Model names: a provider-prefixed name such as "groq:qwen/qwen3.8-27b" (default: hosted
    # open-source models via an API key) is routed through init_chat_model. A plain model name
    # such as "qwen2.5-coder:7b" uses a local Ollama server instead (optional, dev/self-hosted).
    large_model: str = "groq:qwen/qwen3.8-27b"
    small_model: str = "groq:qwen/qwen3.8-27b"
    backup_model: str | None = None
    ollama_model: str = "qwen2.5-coder:7b"
    ollama_base_url: str = "http://localhost:11434"
    embedding_model: str = "huggingface:BAAI/bge-small-en-v1.5"
    # chunks embedded at once by a local model. Peak memory grows with it: at 32 (the library
    # default) one 26-page paper needed 1.3 GB and got a 1 GB server killed; at 4, 0.85 GB.
    embedding_batch_size: int = 4
    # evals only: use a different model family than the app for the judge when reporting results
    # (e.g. "nvidia:..." or "groq:qwen/qwen3.8-27b" while the app runs on Ollama)
    judge_model: str | None = "groq:qwen/qwen3.8-27b"
    # tiering: the writer only formats findings into a Report; None = large_model
    writer_model: str | None = None

    # run_python executes arbitrary code in the API/Streamlit host process tree. Off by default:
    # set ENABLE_RUN_PYTHON=true only behind a real sandbox/container (see tools/python_sandbox.py).
    enable_run_python: bool = False

    # researcher batches independent lookups in one turn (they run in parallel); the cap holds
    # for every agent either way
    parallel_tools: bool = False
    max_tool_calls_per_turn: int = 4

    # Redis LLM cache (app.core.cache): off | small (router, grading, rewrites) | all
    # Output cap per model request; enough room for the researcher's structured Report.
    max_output_tokens: int = 8192
    llm_cache: Literal["off", "small", "all"] = "off"
    llm_cache_ttl_s: int = 24 * 3600
    # USD per 1M tokens for cost tracking: {"model-name": {"input": 0.1, "output": 0.2}}.
    # Empty = cost reported as 0 (local Ollama or free tiers).
    model_prices: dict[str, dict[str, float]] = {}

    database_url: str = "postgresql+psycopg://postgres:postgres@localhost:5432/researchpilot"
    # Optional: leave empty to disable Redis-backed caching/rate limiting.
    redis_url: str = "redis://localhost:6379/0"

    @field_validator("database_url", mode="before")
    @classmethod
    def use_psycopg_driver(cls, value: str) -> str:
        """Normalize standard Railway/Postgres URLs to the psycopg 3 SQLAlchemy driver."""
        for scheme in ("postgres://", "postgresql://"):
            if value.startswith(scheme):
                return "postgresql+psycopg://" + value[len(scheme) :]
        return value

    daily_token_budget_per_user: int = 200_000
    # all users together, so new anonymous sessions can't run up the bill; 0 = no cap
    daily_token_budget_total: int = 2_000_000
    # API auth: HMAC secret for anonymous signed session tokens. Set SECRET_KEY in production;
    # empty = random per-process key (tokens invalidate on restart, fine for local dev).
    secret_key: str = ""
    auth_token_ttl_s: int = 30 * 24 * 3600
    # Per-identity fixed-window limits (Redis). 0 disables a limiter.
    session_rate_limit_per_minute: int = 10
    # header your proxy sets to the visitor's IP (e.g. "X-Real-IP"). Empty = the connection's IP,
    # which behind a proxy is the proxy's. Only set it if clients can't reach the app directly:
    # they could fake the header.
    client_ip_header: str = ""
    chat_rate_limit_per_minute: int = 30
    ingest_rate_limit_per_minute: int = 10
    # injection guard + PII redaction of tool results (E8 compares off vs on)
    guardrails: bool = True
    # MultiServerMCPClient config as JSON (see app.tools.mcp); its tools go to the researcher
    mcp_servers: dict[str, dict] = {}
    # origins the Next.js frontend is served from: JSON list, comma-separated URLs, or empty
    cors_origins: Annotated[list[str], NoDecode] = ["http://localhost:3000"]

    @field_validator("cors_origins", mode="before")
    @classmethod
    def parse_cors_origins(cls, value: object) -> object:
        if value is None or value == "":
            return ["http://localhost:3000"]
        if isinstance(value, list):
            return value
        if isinstance(value, str):
            raw = value.strip()
            if not raw:
                return ["http://localhost:3000"]
            if raw.startswith("["):
                return json.loads(raw)
            return [origin.strip() for origin in raw.split(",") if origin.strip()]
        return value


@lru_cache
def get_settings() -> Settings:
    return Settings()
