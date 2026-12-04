import json
from pathlib import Path

from openevals.simulators import run_multiturn_simulation
from test_graph import graph
from test_researcher import CTX, REPORT, call

from evals.evaluators.multiturn import transcript
from evals.offline.run_multiturn import DONE, INPUTS, make_app, user_done


def test_conversation_keeps_one_thread_and_stops_at_done():
    g, _ = graph(
        ["writer", "writer"],
        call("Report", {**REPORT, "findings": [], "summary": "LoRA adds low-rank adapters."}, 1),
        call("Report", {**REPORT, "findings": [], "summary": "Table: LoRA vs full."}, 2),
    )
    result = run_multiturn_simulation(
        app=make_app(g, CTX),
        user=["What is LoRA?", "Compare it with full fine-tuning", DONE, "never sent"],
        max_turns=4,
        stopping_condition=user_done,
        thread_id="mt1",
    )
    roles = [(m["role"], m["content"]) for m in result["trajectory"]]
    assert roles[:4] == [
        ("user", "What is LoRA?"),
        ("assistant", "LoRA adds low-rank adapters."),
        ("user", "Compare it with full fine-tuning"),
        ("assistant", "Table: LoRA vs full."),
    ]
    assert roles[4:] == [("user", DONE), ("assistant", "")]  # stopped; DONE cost no graph run
    # both turns landed on one thread: user, writer, user, writer
    state = g.get_state({"configurable": {"thread_id": "mt1"}}).values
    assert [m.type for m in state["messages"]] == ["human", "ai", "human", "ai"]
    assert transcript(result["trajectory"][:2]).startswith("USER: What is LoRA?\n\nASSISTANT:")


def test_multiturn_dataset_shape():
    path = Path(__file__).parents[2] / "evals/datasets/multiturn.jsonl"
    rows = [json.loads(line) for line in path.open(encoding="utf-8")]
    assert len({r["id"] for r in rows}) == len(rows) >= 8
    for r in rows:
        assert all(r[k] for k in INPUTS), r["id"]
        assert r["success_criteria"] and r["memory_check"] and r["split"] in ("dev", "test")
