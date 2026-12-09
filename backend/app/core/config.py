"""App settings, loaded once from environment variables (and the repo-root .env)."""

from functools import lru_cache
from typing import Literal

from dotenv import load_dotenv
from pydantic_settings import BaseSettings

# Export .env into os.environ so provider SDKs and LangSmith find their API keys too.
load_dotenv()


class Settings(BaseSettings):
    """Non-secret config. API keys stay in the environment; provider SDKs read them directly."""

    large_model: str
    small_model: str
    backup_model: str | None = None
    embedding_model: str = "huggingface:BAAI/bge-small-en-v1.5"
    judge_model: str | None = None
    # tiering: the writer only formats findings into a Report; None = large_model
    writer_model: str | None = None

    # researcher batches independent lookups in one turn (they run in parallel); the cap holds
    # for every agent either way
    parallel_tools: bool = False
    max_tool_calls_per_turn: int = 4

    # Redis LLM cache (app.core.cache): off | small (router, grading, rewrites) | all
    # output cap per model call. ChatNVIDIA defaults to 1024, which cut the researcher's Report off
    # mid-JSON (finish_reason=length): no findings, so the supervisor re-sent the researcher
    max_output_tokens: int = 8192
    llm_cache: Literal["off", "small", "all"] = "off"
    llm_cache_ttl_s: int = 24 * 3600
    # USD per 1M tokens, for cost/query (app.core.observability). Reference list prices
    # (OpenRouter / aggregators, 2026-12): the NVIDIA build endpoints the app uses are free.
    model_prices: dict[str, dict[str, float]] = {
        "nvidia/nemotron-3-ultra-550b-a55b": {"input": 0.60, "output": 3.60, "cached_input": 0.20},
        "nvidia/nemotron-3.5-super-vl-120b-a12b": {"input": 0.20, "output": 0.50},
    }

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
