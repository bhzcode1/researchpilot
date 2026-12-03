from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import uuid4

from evals.online.curate_from_traces import question_of, to_row
from evals.online.score_traces import evidence, needs_review, sampled, score_run

T0 = datetime(2026, 12, 4, tzinfo=UTC)
CIT = {"source": "lora.pdf", "page": 2, "chunk_id": "d1_c3", "quote": "LoRA freezes weights."}
REPORT = {
    "title": "LoRA",
    "summary": "LoRA freezes the pretrained weights.",
    "findings": [{"claim": "Weights are frozen.", "citations": [CIT]}],
    "answerable": True,
    "confidence": 0.9,
}


def run(outputs, inputs=None, secs=3.0):
    return SimpleNamespace(
        id=uuid4(), outputs=outputs, inputs=inputs or {}, start_time=T0,
        end_time=T0 + timedelta(seconds=secs),
    )  # fmt: skip


def test_sampled_is_deterministic_and_close_to_rate():
    ids = [uuid4() for _ in range(2000)]
    assert [sampled(i) for i in ids] == [sampled(i) for i in ids]
    assert 0.15 < sum(map(sampled, ids)) / len(ids) < 0.25
    assert not any(sampled(i, 0) for i in ids) and all(sampled(i, 1) for i in ids)


def test_evidence_prefers_researcher_findings():
    other = {**CIT, "chunk_id": "d9_c1", "quote": "Other quote."}
    graph_out = {"report": REPORT, "findings": [{"claim": "x", "citations": [other, other]}]}
    assert evidence(graph_out, REPORT) == "[d9_c1] Other quote."  # deduped
    assert evidence({}, REPORT) == "[d1_c3] LoRA freezes weights."


def test_score_run_code_and_judge_rules():
    calls = []

    def judge(**kw):
        calls.append(kw)
        return {"score": False}

    s = score_run(run({"report": REPORT}, secs=4.5), judge)
    assert s == {"schema_valid": 1.0, "latency_s": 4.5, "groundedness": 0.0}
    assert calls[0]["context"] == "[d1_c3] LoRA freezes weights."
    # researcher-only run, no evidence (calculator answer): no judge call
    calc = {**REPORT, "findings": []}
    assert "groundedness" not in score_run(run({"structured_response": calc}), judge)
    # abstention: no judge call; broken report: schema 0, no judge call
    assert "groundedness" not in score_run(run({"report": {**REPORT, "answerable": False}}), judge)
    assert score_run(run({"report": {"title": "x"}}), judge)["schema_valid"] == 0.0
    assert len(calls) == 1
    assert score_run(run({"messages": []}), judge) == {}  # interrupted: nothing to score


def test_needs_review():
    assert needs_review({"user_rating": 0})
    assert needs_review({"schema_valid": 0.0}) and needs_review({"groundedness": 0.0})
    assert not needs_review({"user_rating": 1, "schema_valid": 1.0, "groundedness": 1.0})
    assert not needs_review({})


def test_question_of_graph_and_researcher_runs():
    assert question_of(run({"question": "q1"})) == "q1"
    lc = {"messages": [{"lc": 1, "kwargs": {"type": "human", "content": "q2"}}]}
    assert question_of(run({}, lc)) == "q2"
    oa = {"messages": [{"role": "user", "content": "q3"}, {"role": "assistant", "content": "a"}]}
    assert question_of(run({}, oa)) == "q3"
    assert question_of(run({}, {"messages": ["q4"]})) == "q4"
    assert question_of(run({}, {})) is None


def test_to_row():
    r = run({"question": "What does LoRA freeze?", "report": REPORT})
    row = to_row(r, SimpleNamespace(comment=" The pretrained weights. "), 7)
    assert row["id"] == "c007" and row["reference_answer"] == "The pretrained weights."
    assert row["answerable"] and row["evidence"] and row["source_run_id"] == str(r.id)
    assert row["tags"] == ["curated"] and row["split"] == "dev"
    un = to_row(r, SimpleNamespace(comment="unanswerable"), 8)
    assert un["reference_answer"] is None and not un["answerable"] and "unanswerable" in un["tags"]
    assert to_row(r, SimpleNamespace(comment=""), 9) is None
