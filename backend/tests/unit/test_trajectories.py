import json
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from test_graph import graph
from test_researcher import CTX, REPORT, agent, call

import app.tools.doc_search as doc_search
from evals.evaluators.agent import cost, routing_accuracy, trajectory_match
from evals.offline.run_trajectories import trace_graph, trace_researcher

DATASET = Path(__file__).parents[2] / "evals/datasets/trajectories.jsonl"
TOKENS = 10  # per scripted call (see test_researcher.call)


def test_dataset_shape():
    rows = [json.loads(line) for line in DATASET.read_text("utf-8").splitlines()]
    assert 20 <= len(rows) <= 30
    assert len({r["id"] for r in rows}) == len(rows)
    for r in rows:
        assert r["match_mode"] in ("exact", "superset")
        assert r["split"] in ("dev", "test")
        assert r["expected_route"] and set(r["expected_route"]) <= {
            "researcher",
            "analyst",
            "writer",
        }
        # approval tools pause the run in the researcher, so the route ends there
        if {"draft_email", "run_python"} & set(r["expected_tools"]):
            assert r["expected_route"] == ["researcher"], r["id"]


def test_trace_graph_sees_tools_inside_the_specialists(monkeypatch):
    doc = Document("LoRA freezes weights.", metadata={"chunk_id": "d1_c3", "source": "lora.pdf"})
    monkeypatch.setattr(
        doc_search, "get_hybrid_retriever", lambda uid, k: RunnableLambda(lambda q: [doc])
    )
    g, _ = graph(
        ["researcher", "analyst", "writer"],
        call("search_documents", {"query": "lora"}, 1),
        call("Report", REPORT, 2),
        call("calculator", {"expression": "2*3"}, 3),
        AIMessage(
            "| a |", usage_metadata={"input_tokens": 5, "output_tokens": 5, "total_tokens": TOKENS}
        ),
        call("Report", REPORT, 4),
    )
    out = trace_graph(g, "q", CTX)
    assert out["route"] == ["researcher", "analyst", "writer"]
    assert out["tools_called"] == ["search_documents", "calculator"]  # Report calls excluded
    assert out["interrupted"] is False
    # 5 agent calls; the router is a plain function here, so it isn't a model call
    assert out["model_calls"] == 5 and out["total_tokens"] == 5 * TOKENS


def test_trace_graph_stops_at_an_approval():
    g, _ = graph(
        ["researcher"], call("draft_email", {"to": "a@b.c", "subject": "s", "body": "b"}, 1)
    )
    out = trace_graph(g, "email the team", CTX)
    assert out["route"] == ["researcher"]
    assert out["tools_called"] == ["draft_email"]
    assert out["interrupted"] is True


def test_trace_researcher_counts_calls():
    a = agent(call("calculator", {"expression": "1+1"}, 1), call("Report", REPORT, 2))
    out = trace_researcher(a, "1+1?", CTX)
    assert out["tools_called"] == ["calculator"]
    assert (out["model_calls"], out["total_tokens"]) == (2, 2 * TOKENS)


def test_trajectory_needs_route_and_tools():
    ref = {
        "expected_tools": ["search_documents"],
        "match_mode": "superset",
        "expected_route": ["researcher", "writer"],
    }
    good = {"tools_called": ["search_documents", "web_search"], "route": ["researcher", "writer"]}
    assert trajectory_match(good, ref)["score"] == 1.0
    assert (
        routing_accuracy({**good, "route": ["researcher", "analyst", "writer"]}, ref)["score"]
        == 0.0
    )
    assert trajectory_match({**good, "route": ["writer"]}, ref)["score"] == 0.0
    assert trajectory_match({**good, "tools_called": ["web_search"]}, ref)["score"] == 0.0
    assert [r["score"] for r in cost({"model_calls": 3, "total_tokens": 9000})["results"]] == [3, 9]
