"""Run the RAG chain over a golden dataset in LangSmith and print metrics with 95% bootstrap CIs.

python -m evals.offline.run_experiment --dataset golden-v1 --split dev --reps 3
"""

import argparse
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from langsmith import Client

from app.core.config import get_settings
from app.rag.chain import build_rag_chain, format_docs
from evals.corpus import EVAL_USER, ingest_corpus
from evals.evaluators.generation import abstention, citations, make_judges, retrieval
from evals.offline.stats import bootstrap_ci

DATASETS = Path(__file__).parents[1] / "datasets"
REPORTS = Path(__file__).parents[1] / "reports"


def ensure_dataset(client: Client, name: str) -> None:
    """Upload datasets/<name without -vN>.jsonl as <name> once; edits need a new version."""
    if client.has_dataset(dataset_name=name):
        return
    rows = [json.loads(line) for line in (DATASETS / f"{name.rsplit('-v', 1)[0]}.jsonl").open()]
    ds = client.create_dataset(name)
    client.create_examples(
        dataset_id=ds.id,
        examples=[
            {
                "inputs": {"question": r["question"]},
                "outputs": {k: r[k] for k in ("reference_answer", "gold_chunk_ids", "answerable")},
                "metadata": {"golden_id": r["id"], "tags": r["tags"]},
                "split": r["split"],
            }
            for r in rows
        ],
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="golden-v1")
    ap.add_argument("--split", default="dev", help="dev | test | all")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--judge", default=None, help="judge model; defaults to JUDGE_MODEL")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--summarize", metavar="EXPERIMENT", help="only re-read an existing experiment")
    args = ap.parse_args()
    judge = args.judge or get_settings().judge_model

    client = Client()
    if args.summarize:
        summarize(client, args.summarize, judge)
        return
    ensure_dataset(client, args.dataset)
    ingest_corpus()  # idempotent; guarantees gold chunk_ids exist
    # shortcut: blanket retry for free-tier rate limits (Groq 1000 out tok/min); drop on paid tier
    chain = build_rag_chain(EVAL_USER).with_retry(
        stop_after_attempt=8, exponential_jitter_params={"initial": 15, "max": 90}
    )

    def target(inputs: dict) -> dict:
        out = chain.invoke(inputs["question"])
        return {
            "report": out["report"].model_dump(),
            "retrieved_ids": [d.metadata["chunk_id"] for d in out["docs"]],
            "context": format_docs(out["docs"]),
        }

    splits = None if args.split == "all" else [args.split]
    results = client.evaluate(
        target,
        data=client.list_examples(dataset_name=args.dataset, splits=splits),
        evaluators=[retrieval, citations, abstention, *make_judges(judge)],
        experiment_prefix=f"{args.dataset}-{args.split}-vector-k5",
        num_repetitions=args.reps,
        max_concurrency=args.concurrency,
        metadata={
            "dataset": args.dataset,
            "split": args.split,
            "retriever": "vector-k5",
            "large_model": get_settings().large_model,
            "judge": judge,
        },
    )

    summarize(client, results.experiment_name, judge)


def summarize(client: Client, experiment: str, judge: str | None = None) -> dict:
    """Read an experiment back from LangSmith (works for interrupted runs too) and print metrics.

    Repetitions are averaged per example first, so the CI is over examples, not over reps.
    """
    runs = list(client.list_runs(project_name=experiment, is_root=True))
    ok = {r.id: r.reference_example_id for r in runs if not r.error}
    per_example = defaultdict(lambda: defaultdict(list))  # key -> example -> scores
    for f in client.list_feedback(run_ids=list(ok)):
        if f.score is not None:
            per_example[f.key][ok[f.run_id]].append(float(f.score))

    reps = Counter(ok.values())
    summary = {
        "experiment": experiment,
        "judge": judge,
        "runs_ok": len(ok),
        "runs_failed": len(runs) - len(ok),
        "examples": len(reps),
        "reps_per_example": dict(Counter(reps.values())),
        "metrics": {},
    }
    print(f"\n{experiment}  runs ok={len(ok)} failed={len(runs) - len(ok)} examples={len(reps)}")
    print(f"{'metric':<18}{'mean':>7}  95% CI          n_examples")
    for key in sorted(per_example):
        xs = [statistics.fmean(v) for v in per_example[key].values()]
        lo, hi = bootstrap_ci(xs)
        summary["metrics"][key] = {"mean": statistics.fmean(xs), "ci95": [lo, hi], "n": len(xs)}
        print(f"{key:<18}{statistics.fmean(xs):>7.3f}  [{lo:.3f}, {hi:.3f}]  {len(xs)}")
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / f"{experiment}.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
