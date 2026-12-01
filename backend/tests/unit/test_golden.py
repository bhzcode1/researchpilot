import json
from pathlib import Path

from app.ingest.pipeline import _hash
from evals.corpus import EVAL_USER, SOURCES

GOLDEN = Path(__file__).parents[2] / "evals/datasets/golden.jsonl"
ROWS = [json.loads(line) for line in GOLDEN.read_text("utf-8").splitlines()]


def test_golden_shape():
    assert len(ROWS) == 62 and len({r["id"] for r in ROWS}) == 62
    assert sum(not r["answerable"] for r in ROWS) == 10
    assert {r["split"] for r in ROWS} == {"dev", "test"}
    tags = {"factual", "comparison", "multi_hop", "unanswerable", "code", "video"}
    assert all(r["tags"] and set(r["tags"]) <= tags for r in ROWS)


def test_gold_chunks_match_answerability_and_corpus():
    doc_ids = {_hash(f"{EVAL_USER}:{s}") for s in SOURCES}
    for r in ROWS:
        assert bool(r["gold_chunk_ids"]) == r["answerable"] == (r["reference_answer"] is not None)
        assert all(g.split("_c")[0] in doc_ids for g in r["gold_chunk_ids"]), r["id"]


def test_gold_evidence_is_short_and_matches_answerability():
    for r in ROWS:
        assert bool(r["gold_evidence"]) == r["answerable"], r["id"]
        # <= 100 chars: fits inside a single chunk even at 500/100 overlap
        assert all(0 < len(q) <= 100 for q in r["gold_evidence"]), r["id"]
