from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda
from langgraph.types import Command
from test_researcher import CTX, REPORT, SETTINGS, FakeModel, FakeRedis, call

import app.tools.doc_search as doc_search
from app.core.schemas import Route
from app.graph.build import build_graph, new_turn
from app.graph.supervisor import MAX_ITERATIONS, make_supervisor_node, progress

CFG = {"configurable": {"thread_id": "g1"}}


def router(*routes):
    """Scripted supervisor model; records what it was shown."""
    seen, it = [], iter(routes)

    def route(msgs):
        seen.append(msgs[-1][1])
        return Route(next=next(it), reason="test")

    return RunnableLambda(route), seen


def graph(routes, *msgs):
    r, seen = router(*routes)
    g = build_graph(FakeModel(messages=iter(msgs)), r, settings=SETTINGS, redis_client=FakeRedis())
    return g, seen


def test_routes_researcher_analyst_writer_then_finishes(monkeypatch):
    doc = Document("LoRA freezes weights.", metadata={"chunk_id": "d1_c3", "source": "lora.pdf"})
    monkeypatch.setattr(
        doc_search, "get_hybrid_retriever", lambda uid: RunnableLambda(lambda q: [doc])
    )
    table = "| model | frozen |\n|---|---|\n| LoRA | yes |"
    g, seen = graph(
        ["researcher", "analyst", "writer"],  # FINISH comes from code once a report exists
        call("search_documents", {"query": "lora"}, 1),
        call("Report", REPORT, 2),  # researcher
        AIMessage(table),  # analyst
        call("Report", {**REPORT, "comparison_table_markdown": table}, 3),  # writer
    )
    out = g.invoke(new_turn("What does LoRA freeze?"), CFG, context=CTX)
    assert [m.name for m in out["messages"][1:]] == ["researcher", "analyst", "writer"]
    assert out["report"]["comparison_table_markdown"] == table
    assert out["report"]["findings"][0]["citations"][0]["chunk_id"] == "d1_c3"
    assert len(seen) == 3 and "[analyst]" in seen[2]  # the router saw each report
    assert out["iterations"] == 4


def test_new_turn_clears_last_report():
    g, _ = graph(
        ["writer", "writer"],
        call("Report", {**REPORT, "findings": [], "summary": "first"}, 1),
        call("Report", {**REPORT, "findings": [], "summary": "second"}, 2),
    )
    g.invoke(new_turn("hi"), CFG, context=CTX)
    out = g.invoke(new_turn("thanks"), CFG, context=CTX)
    assert out["report"]["summary"] == "second"
    assert len(out["messages"]) == 4  # thread memory: both turns kept


def test_guard_bounds_the_loop():
    r, seen = router("researcher")
    sup = make_supervisor_node(r)
    q = {"question": "q", "messages": []}
    assert sup({**q, "iterations": MAX_ITERATIONS - 1})["next_agent"] == "writer"
    assert sup({**q, "iterations": MAX_ITERATIONS})["next_agent"] == "FINISH"
    assert sup({**q, "iterations": 0, "report": {"title": "x"}})["next_agent"] == "FINISH"
    assert seen == []  # none of these asked the model
    assert sup({**q, "iterations": 0}) == {"next_agent": "researcher", "iterations": 1}


def test_progress_shows_only_this_turn():
    state = {
        "question": "second",
        "messages": [
            HumanMessage("first"),
            AIMessage("old report", name="writer"),
            HumanMessage("second"),
            AIMessage("new findings", name="researcher"),
        ],
    }
    text = progress(state)
    assert "new findings" in text and "old report" not in text


def test_approval_inside_a_specialist_pauses_and_resumes_the_graph():
    g, _ = graph(
        ["analyst", "writer"],
        call("run_python", {"code": "print(1)"}, 1),
        AIMessage("No analysis: Python was not approved."),
        call("Report", {**REPORT, "findings": []}, 2),
    )
    out = g.invoke(new_turn("Simulate it"), CFG, context=CTX)
    (req,) = out["__interrupt__"][0].value["action_requests"]
    assert req["name"] == "run_python"
    out = g.invoke(Command(resume={"decisions": [{"type": "reject"}]}), CFG, context=CTX)
    assert out["analysis"] == "No analysis: Python was not approved."
    assert out["report"] is not None
