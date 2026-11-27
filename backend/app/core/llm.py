"""Chat model factory: one call site for every LLM the app uses."""

from typing import Literal

from langchain.chat_models import init_chat_model
from langchain_core.runnables import Runnable

from app.core.config import Settings, get_settings


def get_llm(
    tier: Literal["large", "small"] = "large", settings: Settings | None = None
) -> Runnable:
    """Return the configured model for `tier`, falling back to BACKUP_MODEL on errors.

    The fallback wrapper forwards `.with_structured_output()` / `.bind_tools()` to both models.
    """
    s = settings or get_settings()
    model = init_chat_model(s.large_model if tier == "large" else s.small_model)
    if s.backup_model:
        return model.with_fallbacks([init_chat_model(s.backup_model)])
    return model
