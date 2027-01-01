"""Retrieval gate (no LLM calls, no API keys): hybrid on golden-v3 dev, scored by evidence quotes.

Needs Postgres + Redis. Ingests the corpus under its own user (idempotent; embeddings cached).
"""

import json
import statistics
from pathlib import Path

from app.ingest.pipeline import _hash, ingest
from app.rag.retrievers import CONTEXT_K, get_hybrid_retriever
from evals.corpus import EVAL_USER, SOURCES
from evals.evaluators.retrieval import evidence_metrics

GOLDEN = Path(__file__).parents[2] / "evals/datasets/golden.jsonl"
# shortcut: YouTube blocks transcript requests from cloud IPs (CI runners), so the gate skips the
# video source and its questions; run_experiment covers them locally.
CI_SOURCES = [s for s in SOURCES if "youtube.com" not in s]
CI_USER = "eval-ci"  # same corpus locally and in CI (the "eval" user also holds the video)
# floors: baseline at k=8 (this corpus, 2027-01-01) minus ~1 question, for embedding drift on CI
# baseline hit 0.857 / recall 0.839 / MRR 0.621 on 28 questions; one question is ~0.036 hit
FLOOR = {"hit": 0.82, "recall": 0.80, "mrr": 0.58}


def gate_rows() -> list[dict]:
    rows = [json.loads(line) for line in GOLDEN.read_text("utf-8").splitlines()]
    docs = {_hash(f"{EVAL_USER}:{s}") for s in CI_SOURCES}  # gold ids were made under "eval"
    return [
        r
        for r in rows
        if r["split"] == "dev"
        and r["answerable"]
        and {g.split("_c")[0] for g in r["gold_chunk_ids"]} <= docs
    ]


def test_hybrid_retrieval_does_not_regress():
    for s in CI_SOURCES:
        ingest(s, CI_USER)
    rows = gate_rows()
    retriever = get_hybrid_retriever(CI_USER, k=CONTEXT_K)
    scores = [
        evidence_metrics(
            [d.page_content for d in retriever.invoke(r["question"])],
            r["gold_evidence"],
            k=CONTEXT_K,
        )
        for r in rows
    ]
    means = {k: statistics.fmean(s[k] for s in scores) for k in FLOOR}
    print(f"\nretrieval gate on {len(rows)} golden-v3 dev questions: {means}")
    assert len(rows) >= 25, "gate set shrank: check golden.jsonl / CI_SOURCES"
    for k, floor in FLOOR.items():
        assert means[k] >= floor, f"{k}@{CONTEXT_K} {means[k]:.3f} fell below {floor}"
