from evals.judges.calibration import agreement, assign_splits, cohen_kappa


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
