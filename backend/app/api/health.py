"""Readiness checks for GET /health: database, Redis and the configured LLM provider."""

import os

import httpx

from app.core.config import get_settings
from app.core.llm import is_provider_model

# provider prefix -> env var that must be set for a hosted model call to work
_PROVIDER_KEYS = {
    "groq": ("GROQ_API_KEY",),
    "nvidia": ("NVIDIA_API_KEY",),
    "openrouter": ("OPENROUTER_API_KEY",),
    "google_genai": ("GOOGLE_API_KEY", "GEMINI_API_KEY"),
    "google": ("GOOGLE_API_KEY", "GEMINI_API_KEY"),
    "gemini": ("GOOGLE_API_KEY", "GEMINI_API_KEY"),
    "openai": ("OPENAI_API_KEY",),
    "anthropic": ("ANTHROPIC_API_KEY",),
}


def check_database() -> bool:
    try:
        import sqlalchemy as sa

        from app.rag.store import sql_engine

        with sql_engine().connect() as conn:
            conn.execute(sa.text("SELECT 1"))
        return True
    except Exception:
        return False


def check_redis() -> bool:
    try:
        import redis

        s = get_settings()
        redis_url = s.redis_url.strip()
        if redis_url.lower() in {"", "none", "disabled", "false", "off", "0"}:
            return True  # Redis is optional (caching/rate limiting disabled)
        client = redis.Redis.from_url(s.redis_url, socket_timeout=1, socket_connect_timeout=1)
        return bool(client.ping())
    except Exception:
        return False


def check_llm() -> bool:
    """Ollama: reachable and the configured model is pulled. Hosted: its API key is set."""
    s = get_settings()
    # judge_model is only used by evals, so it does not gate app readiness
    names = [s.large_model, s.small_model, s.writer_model, s.backup_model]
    hosted = [n for n in names if n and is_provider_model(n)]
    if hosted:
        for name in hosted:
            provider = name.partition(":")[0]
            env_vars = _PROVIDER_KEYS.get(provider)
            if env_vars and not any(os.environ.get(v) for v in env_vars):
                return False
        if not any(n and not is_provider_model(n) for n in names):
            return True
    try:
        r = httpx.get(f"{s.ollama_base_url.rstrip('/')}/api/tags", timeout=2.0)
        r.raise_for_status()
        models = {m.get("name", "") for m in r.json().get("models", [])}
    except Exception:
        return False
    want = s.ollama_model
    return want in models or f"{want}:latest" in models


def snapshot() -> dict:
    checks = {
        "database": check_database(),
        "redis": check_redis(),
        "llm": check_llm(),
    }
    return {"status": "ok" if all(checks.values()) else "degraded", "checks": checks}
