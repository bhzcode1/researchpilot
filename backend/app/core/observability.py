"""Usage accounting: model calls, tokens per model, cache hits and cost per query."""

from collections import defaultdict

from langchain_core.callbacks import BaseCallbackHandler

from app.core.config import get_settings


def model_key(name: str) -> str:
    """'nvidia:nvidia/x' and 'nvidia/x' both -> 'nvidia/x' (price-table key)."""
    head, _, rest = name.partition(":")
    return rest if rest and "/" not in head else name


class Usage(BaseCallbackHandler):
    """Counts chat model calls, tokens per model and LLM-cache hits across nested agents.

    Cache hits (tagged by app.core.cache) are counted apart and cost nothing.
    """

    def __init__(self):
        self.calls = self.cache_hits = 0
        self.by_model = defaultdict(lambda: {"input": 0, "output": 0, "cached_input": 0})
        self._models = {}

    def on_chat_model_start(self, serialized, messages, *, run_id, **kw):
        p, meta = kw.get("invocation_params") or {}, kw.get("metadata") or {}
        self._models[run_id] = (
            meta.get("ls_model_name") or p.get("model") or p.get("model_name") or "unknown"
        )

    def on_llm_end(self, response, *, run_id, **kw):
        model = self._models.pop(run_id, "unknown")
        for gens in response.generations:
            for g in gens:
                msg = getattr(g, "message", None)
                if msg is not None and msg.response_metadata.get("cache_hit"):
                    self.cache_hits += 1
                    continue
                self.calls += 1
                um = getattr(msg, "usage_metadata", None) or {}
                m = self.by_model[model_key(model)]
                m["input"] += um.get("input_tokens", 0)
                m["output"] += um.get("output_tokens", 0)
                m["cached_input"] += (um.get("input_token_details") or {}).get("cache_read", 0)

    @property
    def tokens(self) -> int:
        return sum(m["input"] + m["output"] for m in self.by_model.values())

    def cost(self, prices: dict | None = None) -> float:
        """USD from the price table ($ per 1M tokens: input, output, cached_input)."""
        prices = get_settings().model_prices if prices is None else prices
        usd = 0.0
        for model, m in self.by_model.items():
            p = prices.get(model, {})
            cached = m["cached_input"]
            usd += (m["input"] - cached) * p.get("input", 0) + m["output"] * p.get("output", 0)
            usd += cached * p.get("cached_input", p.get("input", 0))
        return usd / 1e6

    def summary(self) -> dict:
        return {
            "model_calls": self.calls,
            "cache_hits": self.cache_hits,
            "total_tokens": self.tokens,
            "cost_usd": self.cost(),
            "tokens_by_model": {k: dict(v) for k, v in self.by_model.items()},
        }
