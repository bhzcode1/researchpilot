"""Chat model factory: one call site for every LLM the app uses.

Default: hosted open-source models through a provider API key, e.g. ``groq:qwen/qwen3.8-27b``
(``GROQ_API_KEY``), ``nvidia:...`` (``NVIDIA_API_KEY``) or ``gemini:...`` (``GOOGLE_API_KEY``).
Provider-prefixed names are routed through ``init_chat_model``.

Optional self-hosted mode: a plain model name (``qwen2.5-coder:7b``) is served by the configured
local Ollama server via ``ToolCallingChatOllama`` (with the Qwen JSON tool-call normalizer).
"""

from typing import Literal

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable

from app.core.cache import llm_cache
from app.core.config import Settings, get_settings
from app.core.ollama import ToolCallingChatOllama

# prefixes accepted by langchain.chat_models.init_chat_model (and used across the evals)
PROVIDERS = {
    "anthropic",
    "azure_ai",
    "azure_openai",
    "bedrock",
    "cohere",
    "deepseek",
    "fireworks",
    "google_genai",
    "google_vertexai",
    "groq",
    "huggingface",
    "mistralai",
    "nvidia",
    "ollama",
    "openai",
    "openrouter",
    "together",
    "xai",
}


def is_provider_model(name: str | None) -> bool:
    """True for ``provider:model`` names; plain Ollama names/tags (``qwen2.5-coder:7b``) are not."""
    if not name:
        return False
    return name.partition(":")[0] in PROVIDERS


def chat_model(name: str, settings: Settings | None = None) -> BaseChatModel:
    """Build the model named by ``name``, with the Redis cache for its tier."""
    s = settings or get_settings()
    tier = "small" if name == s.small_model else "large"
    cache = llm_cache(tier, s)
    if is_provider_model(name):
        return init_chat_model(name, cache=cache, max_tokens=s.max_output_tokens)
    return ToolCallingChatOllama(
        model=s.ollama_model,
        base_url=s.ollama_base_url,
        cache=cache,
        num_predict=s.max_output_tokens,
    )


def get_llm(
    tier: Literal["large", "small"] = "large", settings: Settings | None = None
) -> Runnable:
    """Return the configured model for ``tier``, falling back to BACKUP_MODEL on errors."""
    s = settings or get_settings()
    model = chat_model(s.large_model if tier == "large" else s.small_model, s)
    if s.backup_model:
        return model.with_fallbacks([chat_model(s.backup_model, s)])
    return model
