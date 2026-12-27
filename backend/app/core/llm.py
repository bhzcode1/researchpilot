"""Chat model factory: one call site for every LLM the app uses."""

from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable

from app.core.cache import llm_cache
from app.core.config import Settings, get_settings
from app.core.ollama import ToolCallingChatOllama


def chat_model(name: str, settings: Settings | None = None) -> BaseChatModel:
    """Build the configured local Ollama model, with the Redis cache for its tier."""
    s = settings or get_settings()
    tier = "small" if name == s.small_model else "large"
    return ToolCallingChatOllama(
        model=s.ollama_model,
        base_url=s.ollama_base_url,
        cache=llm_cache(tier, s),
        num_predict=s.max_output_tokens,
    )


def get_llm(
    tier: Literal["large", "small"] = "large", settings: Settings | None = None
) -> Runnable:
    """Return the configured local Ollama model for `tier`."""
    s = settings or get_settings()
    return chat_model(s.large_model if tier == "large" else s.small_model, s)
