"""App settings, loaded once from environment variables (and the repo-root .env)."""

from functools import lru_cache
from typing import Literal

from dotenv import load_dotenv
from pydantic_settings import BaseSettings

# Export .env into os.environ so provider SDKs and LangSmith find their API keys too.
load_dotenv()


class Settings(BaseSettings):
    """Non-secret config. API keys stay in the environment; provider SDKs read them directly."""

    # Large/small names remain as tier labels for cache and eval metadata. All chat requests use
    # the single locally configured Ollama model below.
    large_model: str = "qwen2.5-coder:7b"
    small_model: str = "qwen2.5-coder:7b"
    ollama_model: str = "qwen2.5-coder:7b"
    ollama_base_url: str = "http://localhost:11434"
    embedding_model: str = "huggingface:BAAI/bge-small-en-v1.5"
    judge_model: str | None = None
    # tiering: the writer only formats findings into a Report; None = large_model
    writer_model: str | None = None

    # researcher batches independent lookups in one turn (they run in parallel); the cap holds
    # for every agent either way
    parallel_tools: bool = False
    max_tool_calls_per_turn: int = 4

    # Redis LLM cache (app.core.cache): off | small (router, grading, rewrites) | all
    # Output cap per Ollama request; enough room for the researcher's structured Report.
    max_output_tokens: int = 8192
    llm_cache: Literal["off", "small", "all"] = "off"
    llm_cache_ttl_s: int = 24 * 3600
    # Ollama runs locally, so model inference has no per-token provider charge.
    model_prices: dict[str, dict[str, float]] = {}

    database_url: str = "postgresql+psycopg://postgres:postgres@localhost:5432/researchpilot"
    redis_url: str = "redis://localhost:6379/0"
    daily_token_budget_per_user: int = 200_000
    # injection guard + PII redaction of tool results (E8 compares off vs on)
    guardrails: bool = True
    # MultiServerMCPClient config as JSON (see app.tools.mcp); its tools go to the researcher
    mcp_servers: dict[str, dict] = {}
    # origins the Next.js frontend is served from, as a JSON list
    cors_origins: list[str] = ["http://localhost:3000"]


@lru_cache
def get_settings() -> Settings:
    return Settings()
