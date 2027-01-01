import json
from datetime import datetime, timedelta
from types import SimpleNamespace as NS

import evals.offline.run_experiment as run_experiment

T0 = datetime(2026, 12, 7)


def _run(rid, example, start_s, secs, error=None):
    start = T0 + timedelta(seconds=start_s)
    end = None if secs is None else start + timedelta(seconds=secs)
    return NS(
        id=rid,
        reference_example_id=example,
        start_time=start,
        end_time=end,
        error=error,
        outputs={},
    )


class FakeClient:
    """An experiment with an answerable question run twice, a refusal question and a crash."""

    runs = [  # newest first, as LangSmith returns them
        _run("crash", "ex3", 30, None, error="429"),
        _run("refusal", "ex2", 20, 3),
        _run("second", "ex1", 10, 4),
        _run("first", "ex1", 0, 2),
    ]
    scores = {
        "first": {"hit@5": 1, "false_refusal": 0, "correctness": 1, "groundedness": 1, "mrr": 0.5},
        "second": {"hit@5": 1, "false_refusal": 1, "correctness": None, "groundedness": None},
        "refusal": {"hit@5": None, "false_refusal": None, "correct_refusal": 1},
    }

    def list_runs(self, **_):
        return iter(self.runs)

    def list_feedback(self, run_ids):
        return iter(
            NS(run_id=r, key=k, score=s) for r in run_ids for k, s in self.scores[r].items()
        )

    def list_examples(self, example_ids):
        golden = {"ex1": "g001", "ex2": "g002", "ex3": "g003"}
        return iter(NS(id=e, metadata={"golden_id": golden[e]}) for e in set(example_ids))


def _summarize(tmp_path, monkeypatch):
    monkeypatch.setattr(run_experiment, "REPORTS", tmp_path)
    run_experiment.summarize(FakeClient(), "exp", "judge")
    return json.loads((tmp_path / "exp.json").read_text())


def test_report_saves_each_question_and_repetition(tmp_path, monkeypatch):
    def row(golden_id, repetition, hit, refusal, correct, grounded, latency, failed=False):
        return {
            "golden_id": golden_id,
            "repetition": repetition,
            "failed": failed,
            "hit@5": hit,
            "false_refusal": refusal,
            "correctness": correct,
            "groundedness": grounded,
            "latency_s": latency,
        }

    assert _summarize(tmp_path, monkeypatch)["per_question"] == [
        row("g001", 1, 1.0, 0.0, 1.0, 1.0, 2.0),
        row("g001", 2, 1.0, 1.0, None, None, 4.0),
        row("g002", 1, None, None, None, None, 3.0),
        row("g003", 1, None, None, None, None, None, failed=True),
    ]


def test_report_keeps_the_summary_format(tmp_path, monkeypatch):
    report = _summarize(tmp_path, monkeypatch)
    report.pop("per_question", None)
    metrics = report.pop("metrics")
    assert report == {
        "latency_s_p50": 3.0,
        "experiment": "exp",
        "judge": "judge",
        "runs_ok": 3,
        "runs_failed": 1,
        "examples": 2,
        "reps_per_example": {"2": 1, "1": 1},
    }
    assert metrics["false_refusal"] == {"mean": 0.5, "ci95": [0.5, 0.5], "n": 1}
