"""App settings, loaded once from environment variables (and the repo-root .env)."""

from functools import lru_cache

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
