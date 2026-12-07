from uuid import uuid4

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from app.core.cache import RedisLLMCache, llm_cache
from app.core.config import Settings
from app.core.observability import Usage, model_key


class DictRedis:
    def __init__(self):
        self.d = {}

    def get(self, k):
        return self.d.get(k)

    def set(self, k, v, ex=None):
        self.d[k] = v.encode()


def fake(*texts, cache):
    msgs = [
        AIMessage(t, usage_metadata={"input_tokens": 10, "output_tokens": 2, "total_tokens": 12})
        for t in texts
    ]
    return GenericFakeChatModel(messages=iter(msgs), cache=cache)


def test_identical_prompt_is_served_from_the_cache():
    cache = RedisLLMCache(DictRedis(), ttl_s=60)
    m = fake("first", "second", cache=cache)
    usage = Usage()
    cfg = {"callbacks": [usage]}
    assert m.invoke("q", cfg).content == "first"
    hit = m.invoke("q", cfg)
    assert hit.content == "first" and hit.response_metadata["cache_hit"]
    assert m.invoke("other q", cfg).content == "second"
    assert (usage.calls, usage.cache_hits, usage.tokens) == (2, 1, 24)


def test_cache_tiers():
    s = Settings(large_model="p:l", small_model="p:s", llm_cache="small")
    assert llm_cache("large", s) is False
    assert isinstance(llm_cache("small", s), RedisLLMCache)
    assert llm_cache("small", s.model_copy(update={"llm_cache": "off"})) is False


def test_cost_uses_the_price_table_per_model():
    u = Usage()
    run = uuid4()
    u.on_chat_model_start({}, [], run_id=run, invocation_params={"model": "nvidia/big"})
    msg = AIMessage(
        "x",
        usage_metadata={
            "input_tokens": 1000,
            "output_tokens": 100,
            "total_tokens": 1100,
            "input_token_details": {"cache_read": 400},
        },
    )
    u.on_llm_end(LLMResult(generations=[[ChatGeneration(message=msg)]]), run_id=run)
    prices = {"nvidia/big": {"input": 1.0, "output": 10.0, "cached_input": 0.5}}
    assert abs(u.cost(prices) - (600 * 1 + 100 * 10 + 400 * 0.5) / 1e6) < 1e-12
    assert model_key("nvidia:nvidia/big") == "nvidia/big" == model_key("nvidia/big")


def test_fanout_cap_answers_extra_and_duplicate_calls():
    from langchain_core.messages import ToolMessage

    from app.agents.middleware import ToolFanoutCap

    calls = [
        {"name": "search_documents", "args": {"query": q}, "id": f"c{i}"}
        for i, q in enumerate(["a", "a", "b", "c", "d"])
    ]
    out = ToolFanoutCap(2).after_model({"messages": [AIMessage("", tool_calls=calls)]}, None)
    notes = out["messages"]
    assert all(isinstance(m, ToolMessage) and m.status == "error" for m in notes)
    assert [m.tool_call_id for m in notes] == ["c1", "c3", "c4"]  # c0 and c2 run
    assert (
        ToolFanoutCap(5).after_model({"messages": [AIMessage("", tool_calls=calls)]}, None) is None
    )
