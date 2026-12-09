"""Chat model factory: one call site for every LLM the app uses."""

from typing import Literal

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable

from app.core.cache import llm_cache
from app.core.config import Settings, get_settings


def chat_model(name: str, settings: Settings | None = None) -> BaseChatModel:
    """One configured model, with the Redis LLM cache if LLM_CACHE covers its tier."""
    s = settings or get_settings()
    tier = "small" if name == s.small_model else "large"
    return init_chat_model(name, cache=llm_cache(tier, s), max_tokens=s.max_output_tokens)


def get_llm(
    tier: Literal["large", "small"] = "large", settings: Settings | None = None
) -> Runnable:
    """Return the configured model for `tier`, falling back to BACKUP_MODEL on errors.

    The fallback wrapper forwards `.with_structured_output()` / `.bind_tools()` to both models.
    """
    s = settings or get_settings()
    model = chat_model(s.large_model if tier == "large" else s.small_model, s)
    if s.backup_model:
        return model.with_fallbacks([chat_model(s.backup_model, s)])
    return model
