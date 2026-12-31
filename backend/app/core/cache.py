"""Redis LLM cache: an identical prompt to the same model with the same params is answered
from Redis instead of the provider.

Keyed on (model + params, messages without ids), so it is exact-match only. Agent runs replay
whole trajectories: a cached tool call keeps its ids, so the next prompt matches too. Entries
expire after LLM_CACHE_TTL_S so web-backed answers don't go stale forever.
"""

import hashlib
import warnings

import redis
from langchain_core.caches import RETURN_VAL_TYPE, BaseCache
from langchain_core.load import dumps, loads
from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk

from app.core.config import Settings, get_settings

PREFIX = "llmcache:"
# only what a chat model call returns: Redis content must never build anything else
ALLOWED = [ChatGeneration, ChatGenerationChunk, AIMessage, AIMessageChunk]


class RedisLLMCache(BaseCache):
    def __init__(self, client: redis.Redis, ttl_s: int):
        self.client, self.ttl_s = client, ttl_s

    @staticmethod
    def key(prompt: str, llm_string: str) -> str:
        return PREFIX + hashlib.sha256(f"{llm_string}\x00{prompt}".encode()).hexdigest()

    def lookup(self, prompt: str, llm_string: str) -> RETURN_VAL_TYPE | None:
        try:
            raw = self.client.get(self.key(prompt, llm_string))
        except Exception:
            return None  # the cache is an optimisation: never fail a call over it
        if raw is None:
            return None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # loads is beta
            gens = loads(raw.decode(), allowed_objects=ALLOWED)
        for g in gens:  # lets Usage count hits apart from paid calls
            if hasattr(g, "message"):
                g.message.response_metadata = {**g.message.response_metadata, "cache_hit": True}
        return gens

    def update(self, prompt: str, llm_string: str, return_val: RETURN_VAL_TYPE) -> None:
        try:
            self.client.set(self.key(prompt, llm_string), dumps(return_val), ex=self.ttl_s)
        except Exception:
            pass

    def clear(self, **kwargs) -> None:
        for k in self.client.scan_iter(PREFIX + "*"):
            self.client.delete(k)


def llm_cache(tier: str, settings: Settings | None = None) -> RedisLLMCache | bool:
    """Cache for a model of `tier` ('large' | 'small'), or False (also disables a global one)."""
    s = settings or get_settings()
    if s.llm_cache == "off" or (s.llm_cache == "small" and tier != "small"):
        return False
    redis_url = s.redis_url.strip()
    if redis_url.lower() in {"", "none", "disabled", "false", "off", "0"}:
        return False
    return RedisLLMCache(redis.Redis.from_url(redis_url), s.llm_cache_ttl_s)
