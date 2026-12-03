import csv
import json

from evals.judges import calibration as cal
from evals.judges.calibration import (
    agreement,
    as_example,
    assign_splits,
    cohen_kappa,
    few_shot,
    kappa_diff_ci,
)


def test_cohen_kappa():
    assert cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert cohen_kappa([1, 0, 1, 0], [0, 1, 0, 1]) == -1.0
    # textbook case: po = 0.7, pe = 0.5 -> 0.4
    assert abs(cohen_kappa([1] * 5 + [0] * 5, [1, 1, 1, 1, 0, 1, 0, 0, 0, 1]) - 0.4) < 1e-9
    assert cohen_kappa([1, 1], [1, 1]) is None


def test_agreement_counts_direction_and_length():
    m = agreement([1, 1, 0, 0, 1, 0], [1, 1, 1, 0, 1, 0], [10, 20, 90, 15, 25, 12])
    assert m["n"] == 6 and m["judge_lenient"] == 1 and m["judge_strict"] == 0
    assert abs(m["agreement"] - 5 / 6) < 1e-9
    assert m["kappa_ci95"][0] <= m["kappa"] <= m["kappa_ci95"][1]
    assert m["length_corr_judge"] > m["length_corr_human"]  # judge passed the long wrong answer


def test_splits_keep_questions_whole_and_balance_rows():
    rows = [{"golden_id": g} for g in ["a"] * 5 + ["b"] * 3 + ["c"] * 2 + ["d"] * 2]
    assign_splits(rows)
    split_of = {}
    for r in rows:
        assert split_of.setdefault(r["golden_id"], r["split"]) == r["split"]
    assert split_of == {"a": "dev", "b": "test", "c": "test", "d": "dev"}  # 7 vs 5 rows


def _row(i, split, c, g, notes="", answer="a"):
    return {"row_id": f"r{i}", "split": split, "golden_id": f"g{i}", "question": f"q{i}",
            "reference_answer": "ref", "answer": answer * (i + 1), "human_correctness": c,
            "human_groundedness": g, "notes": notes, "run_id": f"run{i}", "experiment": "e",
            "context": "ctx"}  # fmt: skip


def test_few_shot_takes_dev_passes_and_fails_annotated_first():
    rows = [
        _row(0, "dev", "1", "1"),
        _row(1, "dev", "1", "1", notes="why"),
        _row(2, "dev", "0", "0"),
        _row(3, "test", "0", "0"),
        _row(4, "dev", "", ""),
    ]
    shots = few_shot(rows, "correctness", per_class=1)
    assert [r["row_id"] for r in shots] == ["r1", "r2"]
    ex = as_example(shots[0], "correctness")
    assert ex["score"] is True and ex["reasoning"] == "why" and "ref" in ex["inputs"]
    assert "reasoning" not in as_example(shots[1], "groundedness")


def test_kappa_diff_ci_brackets_a_clear_win():
    human = [1, 0] * 10
    lo, hi = kappa_diff_ci(human, human, [1] * 20)  # perfect judge vs always-pass judge
    assert 0 < lo <= hi <= 1.0 + 1e-9


def test_score_offline(tmp_path, monkeypatch):
    rows = [_row(i, "dev" if i < 4 else "test", str(i % 2), str(i % 2)) for i in range(10)]
    labels = tmp_path / "labels.csv"
    with labels.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, cal.COLUMNS)
        w.writeheader()
        w.writerows(rows)
    calls = []

    def fake_judge(*, prompt, judge, few_shot_examples=None):
        def run(**kw):
            calls.append(few_shot_examples)
            return {"score": "a" * 6 in kw["outputs"]}  # passes answers of length >= 6

        return run

    monkeypatch.setattr(cal, "LABELS", labels)
    monkeypatch.setattr(cal, "CACHE", tmp_path / "cache.jsonl")
    monkeypatch.setattr(cal, "HERE", tmp_path)
    monkeypatch.setattr(cal, "init_chat_model", lambda *a, **k: None)
    monkeypatch.setattr(cal, "create_llm_as_judge", fake_judge)

    cal.score("fake:judge", ["base", "rubric"], "test")
    # test rows only (few-shot rows are dev), 6 rows x 2 keys x 2 prompts
    assert len(calls) == 24 and any(calls) and not all(calls)
    report = json.loads(next((tmp_path / "reports").glob("*.json")).read_text())
    assert report["prompts"]["rubric"].startswith("rubric-")  # examples are hashed into the tag
    rubric = report["prompts"]["rubric"]
    assert set(report["metrics"]["correctness"]) == {"base", rubric, f"diff base - {rubric}"}
    cal.score("fake:judge", ["base", "rubric"], "test")
    assert len(calls) == 24  # all cached
