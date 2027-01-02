from types import SimpleNamespace

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableLambda
from langgraph.graph import END, START, StateGraph
from langgraph.store.memory import InMemoryStore
from test_researcher import CTX, REPORT, SETTINGS, FakeModel, FakeRedis, call

import app.tools.doc_search as doc_search
from app.agents.analyst import build_analyst
from app.agents.middleware import BUDGET_REACHED, TokenBudgetMiddleware
from app.agents.researcher import build_researcher
from app.agents.writer import build_writer
from app.core.schemas import Report, UserContext
from app.graph.memory import set_prefs
from app.graph.nodes import make_analyst_node, make_researcher_node, make_writer_node
from app.graph.state import ResearchState

QUESTION = "What does LoRA freeze?"


def run(node, store=None, **state):
    """Run one node in a one-node graph, so runtime context is injected the real way."""
    g = StateGraph(ResearchState, context_schema=UserContext)
    g.add_node("n", node)
    g.add_edge(START, "n")
    g.add_edge("n", END)
    return g.compile(store=store).invoke({"question": QUESTION, **state}, context=CTX)


def fake(*msgs, redis=None):
    return {
        "model": FakeModel(messages=iter(msgs)),
        "settings": SETTINGS,
        "redis_client": FakeRedis() if redis is None else redis,
    }


def test_researcher_node_writes_findings(monkeypatch):
    seen = []
    doc = Document("LoRA freezes weights.", metadata={"chunk_id": "d1_c3", "source": "lora.pdf"})
    monkeypatch.setattr(
        doc_search,
        "get_hybrid_retriever",
        lambda uid, k: seen.append(uid) or RunnableLambda(lambda q: [doc]),
    )
    agent = build_researcher(
        **fake(call("search_documents", {"query": "lora"}, 1), call("Report", REPORT, 2)),
        subgraph=True,
    )
    out = run(make_researcher_node(agent))
    assert seen == ["u1"]  # graph context reached the tool
    (finding,) = out["findings"]
    assert finding["claim"] == "Weights are frozen."
    assert finding["citations"][0]["chunk_id"] == "d1_c3"
    assert [m.name for m in out["messages"]] == ["researcher"]  # agent internals stay inside


def test_researcher_node_passes_the_email_draft_itself_to_the_writer():
    draft = "DRAFT (not sent)\nTo: group\nSubject: Friday\n\nWe move to Friday at 3pm."
    out = {
        "messages": [ToolMessage(draft, name="draft_email", tool_call_id="1")],
        "structured_response": Report.model_validate(REPORT),
    }
    agent = SimpleNamespace(invoke=lambda inp, context, config: out)
    (msg,) = run(make_researcher_node(agent))["messages"]
    assert msg.content.startswith(REPORT["summary"]) and draft in msg.content


def test_researcher_node_over_budget_gives_no_findings():
    redis = FakeRedis({TokenBudgetMiddleware.key("u1"): 100})
    agent = build_researcher(**fake(redis=redis), subgraph=True)  # a model call would raise
    out = run(make_researcher_node(agent))
    assert out["findings"] == []
    assert out["messages"][-1].content == BUDGET_REACHED


def test_analyst_node_uses_calculator_and_writes_analysis():
    table = "| model | params |\n|---|---|\n| A | 0.5% |"
    agent = build_analyst(
        **fake(call("calculator", {"expression": "1/200*100"}, 1), AIMessage(table))
    )
    out = run(make_analyst_node(agent), findings=REPORT["findings"])
    assert out["analysis"] == table
    assert [m.name for m in out["messages"]] == ["analyst"]


def test_writer_node_drops_citations_the_researcher_never_made():
    invented = {"source": "x.pdf", "chunk_id": "zz_c9", "quote": "made up words here"}
    report = {
        **REPORT,
        "comparison_table_markdown": "| a |",
        "findings": [
            REPORT["findings"][0],
            {"claim": "Invented.", "citations": [invented]},
        ],
    }
    agent = build_writer(**fake(call("Report", report, 1)))
    out = run(make_writer_node(agent), findings=REPORT["findings"], analysis="| a |")
    assert [f["claim"] for f in out["report"]["findings"]] == ["Weights are frozen."]
    assert out["report"]["comparison_table_markdown"] == "| a |"
    assert out["messages"][-1].name == "writer"


def test_writer_gets_the_users_saved_preferences():
    prompts = []

    def stub(inp, **kw):
        prompts.append(inp["messages"][0].content)
        return {"structured_response": Report.model_validate({**REPORT, "findings": []})}

    store = InMemoryStore()
    set_prefs(store, "u1", "  short, bullet points ")
    set_prefs(store, "u2", "very long")
    run(make_writer_node(RunnableLambda(stub)), store=store)
    assert "<preferences>\nshort, bullet points\n</preferences>" in prompts[0]
    assert "very long" not in prompts[0]  # another user's preferences never leak in
    run(make_writer_node(RunnableLambda(stub)))  # no store: no preferences block
    assert "<preferences>" not in prompts[1]


def test_writer_gets_this_turns_researcher_summary():
    from langchain_core.messages import HumanMessage

    prompts = []

    def stub(inp, **kw):
        prompts.append(inp["messages"][0].content)
        return {"structured_response": Report.model_validate({**REPORT, "findings": []})}

    messages = [
        HumanMessage("old question"),
        AIMessage("Old answer.", name="researcher"),
        HumanMessage("Draft an email to Bob"),
        AIMessage("Draft: Hi Bob, LoRA freezes weights.", name="researcher"),
    ]
    run(make_writer_node(RunnableLambda(stub)), messages=messages)
    assert (
        "<researcher_summary>\nDraft: Hi Bob, LoRA freezes weights.\n</researcher_summary>"
        in (prompts[0])
    )
    assert "Old answer." not in prompts[0]  # an earlier turn's summary stays out
    run(make_writer_node(RunnableLambda(stub)), messages=messages[:3])
    assert "<researcher_summary>" not in prompts[1]  # researcher didn't run this turn
