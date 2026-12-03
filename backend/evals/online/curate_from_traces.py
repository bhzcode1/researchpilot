"""Reviewed production runs -> dataset rows (§9.6), the last link of the feedback loop.

python -m evals.online.curate_from_traces                    # append to datasets/curated.jsonl
python -m evals.online.curate_from_traces --upload curated-v1  # then freeze it in LangSmith

A run in the review queue is curated when a reviewer left feedback `curate` = 1 with the
correct answer (or UNANSWERABLE) as its comment (score_traces.QUEUE_INSTRUCTIONS). Production
questions are about the user's own sources, not the eval corpus, so rows keep the evidence
quotes instead of gold chunk ids: they feed reference-based and groundedness evals, not
retrieval evals. Rows hold user text: review before committing them.
"""

import argparse
import json
from pathlib import Path

from langsmith import Client

from evals.offline.run_experiment import ensure_dataset
from evals.online.score_traces import QUEUE, evidence, report_of

CURATED = Path(__file__).parents[1] / "datasets" / "curated.jsonl"


def question_of(run) -> str | None:
    """Graph state carries the question; researcher-only runs have it as the last user message."""
    if q := (run.outputs or {}).get("question"):
        return q
    for m in reversed((run.inputs or {}).get("messages") or []):
        m = m.get("kwargs", m) if isinstance(m, dict) else {"content": m, "type": "human"}
        if m.get("type") in ("human", "user") or m.get("role") == "user":
            return m.get("content")
    return None


def to_row(run, curate, n: int) -> dict | None:
    """curate: the reviewer's `curate` feedback (score 1, answer in the comment)."""
    answer = (curate.comment or "").strip()
    question = question_of(run)
    if not answer or not question:
        return None
    unanswerable = answer.upper() == "UNANSWERABLE"
    report = report_of(run.outputs) or {}
    return {
        "id": f"c{n:03d}",
        "question": question,
        "reference_answer": None if unanswerable else answer,
        "answerable": not unanswerable,
        "evidence": evidence(run.outputs or {}, report),
        "source_run_id": str(run.id),
        "tags": ["curated", *(["unanswerable"] if unanswerable else [])],
        "split": "dev",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--upload", metavar="DATASET", help="e.g. curated-v1 (new name per change)")
    args = ap.parse_args()
    client = Client()
    rows = [json.loads(line) for line in CURATED.open(encoding="utf-8")] if CURATED.exists() else []
    done = {r["source_run_id"] for r in rows}

    queue = next(iter(client.list_annotation_queues(name=QUEUE)), None)
    runs = list(client.list_runs_from_annotation_queue(queue.id)) if queue else []
    runs = [r for r in runs if str(r.id) not in done]
    curate = {}
    for f in (
        client.list_feedback(run_ids=[r.id for r in runs], feedback_key=["curate"]) if runs else []
    ):
        if f.score == 1:
            curate[f.run_id] = f  # latest wins is fine: one reviewer
    added, skipped = [], []
    for r in runs:
        if r.id in curate:
            row = to_row(r, curate[r.id], len(rows) + len(added) + 1)
            (added if row else skipped).append(row or str(r.id))
    if added:
        with CURATED.open("a", encoding="utf-8") as fh:
            fh.writelines(json.dumps(row) + "\n" for row in added)
    print(f"queue: {len(runs)} new runs, {len(added)} curated -> {CURATED.name}")
    for rid in skipped:
        print(f"skipped {rid}: curate=1 but no answer in the comment or no question found")
    if args.upload:
        ensure_dataset(client, args.upload)
        print(f"uploaded {args.upload} (no-op if it already exists)")


if __name__ == "__main__":
    main()
