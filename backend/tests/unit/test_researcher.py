from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langgraph.types import Command

import app.tools.doc_search as doc_search
from app.agents.middleware import (
    BUDGET_REACHED,
    TOTAL_BUDGET_REACHED,
    TokenBudgetMiddleware,
)
from app.agents.researcher import build_researcher, researcher_tools
from app.core import ratelimit
from app.core.config import Settings
from app.core.schemas import Report, UserContext

SETTINGS = Settings(
    large_model="p:large",
    small_model="p:small",
    daily_token_budget_per_user=100,
    enable_run_python=True,  # graph/approval tests exercise run_python
)
CTX = UserContext(user_id="u1")
DOC = Document(
    page_content="LoRA freezes weights.", metadata={"chunk_id": "d1_c3", "source": "lora.pdf"}
)
REPORT = {
    "title": "LoRA",
    "summary": "LoRA freezes the pretrained weights.",
    "findings": [
        {
            "claim": "Weights are frozen.",
            "citations": [
                {"source": "lora.pdf", "chunk_id": "d1_c3", "quote": "LoRA freezes weights."}
            ],
        }
    ],
    "answerable": True,
    "confidence": 0.9,
}


class FakeRedis(dict):
    def incrby(self, k, n):
        self[k] = self.get(k, 0) + n

    def expire(self, k, s):
        pass


class FakeModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kw):
        return self


def call(name, args, i, tokens=10):
    return AIMessage(
        "",
        tool_calls=[{"name": name, "args": args, "id": f"c{i}"}],
        usage_metadata={"input_tokens": tokens, "output_tokens": 0, "total_tokens": tokens},
    )


def agent(*msgs, redis=None):
    return build_researcher(
        FakeModel(messages=iter(msgs)),
        settings=SETTINGS,
        redis_client=FakeRedis() if redis is None else redis,
    )


CFG = {"configurable": {"thread_id": "t1"}}


def test_run_python_tool_is_off_by_default():
    off = Settings(large_model="p:large", small_model="p:small")
    assert off.enable_run_python is False
    assert "run_python" not in [t.name for t in researcher_tools(off)]
    assert "run_python" in [t.name for t in researcher_tools(SETTINGS)]


def test_searches_documents_then_returns_cited_report(monkeypatch):
    seen = []
    monkeypatch.setattr(
        doc_search,
        "get_hybrid_retriever",
        lambda uid, k: seen.append(uid) or RunnableLambda(lambda q: [DOC]),
    )
    redis = FakeRedis()
    a = agent(
        call("search_documents", {"query": "lora"}, 1), call("Report", REPORT, 2), redis=redis
    )
    out = a.invoke({"messages": [("user", "What does LoRA freeze?")]}, CFG, context=CTX)
    assert seen == ["u1"]
    assert out["structured_response"] == Report.model_validate(REPORT)
    assert redis[TokenBudgetMiddleware.key("u1")] == 20  # both model calls counted against u1


def test_budget_exhausted_stops_before_model_call():
    redis = FakeRedis({TokenBudgetMiddleware.key("u1"): 100})
    a = agent(redis=redis)  # no scripted messages: a model call would raise
    out = a.invoke({"messages": [("user", "hi")]}, CFG, context=CTX)
    assert out["messages"][-1].content == BUDGET_REACHED


def test_app_wide_budget_stops_a_fresh_user():
    redis = FakeRedis({TokenBudgetMiddleware.total_key(): SETTINGS.daily_token_budget_total})
    a = agent(redis=redis)  # u1 has used nothing today
    out = a.invoke({"messages": [("user", "hi")]}, CFG, context=CTX)
    assert out["messages"][-1].content == TOTAL_BUDGET_REACHED


def test_usage_counts_towards_both_budgets():
    redis = FakeRedis()
    agent(call("Report", {**REPORT, "findings": []}, 1), redis=redis).invoke(
        {"messages": [("user", "hi")]}, CFG, context=CTX
    )
    assert redis[TokenBudgetMiddleware.key("u1")] == redis[TokenBudgetMiddleware.total_key()] == 10


def test_budget_holds_when_redis_is_disabled(monkeypatch):
    monkeypatch.setattr(ratelimit, "_client", lambda: None)
    monkeypatch.setattr(ratelimit, "_memory", ratelimit._Memory())
    a = build_researcher(
        FakeModel(messages=iter([call("Report", {**REPORT, "findings": []}, 1, tokens=100)])),
        settings=SETTINGS,
    )
    first = a.invoke({"messages": [("user", "hi")]}, CFG, context=CTX)
    assert first["structured_response"].summary == REPORT["summary"]  # chat works
    again = a.invoke({"messages": [("user", "hi")]}, CFG, context=CTX)
    assert again["messages"][-1].content == BUDGET_REACHED


def test_draft_email_waits_for_human_approval():
    args = {"to": "a@b.c", "subject": "Hi", "body": "Text"}
    a = agent(call("draft_email", args, 1), call("Report", {**REPORT, "findings": []}, 2))
    out = a.invoke({"messages": [("user", "Draft an email to my team")]}, CFG, context=CTX)
    assert "__interrupt__" in out
    assert not any(m.type == "tool" for m in out["messages"])  # nothing ran yet
    out = a.invoke(Command(resume={"decisions": [{"type": "approve"}]}), CFG, context=CTX)
    (tool_msg,) = [m for m in out["messages"] if m.type == "tool" and m.name == "draft_email"]
    assert tool_msg.content.startswith("DRAFT (not sent)")
