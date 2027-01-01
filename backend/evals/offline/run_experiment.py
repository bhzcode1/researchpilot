"""Run the RAG chain over a golden dataset in LangSmith and print metrics with 95% bootstrap CIs.

python -m evals.offline.run_experiment --dataset golden-v3 --split dev --reps 3
python -m evals.offline.run_experiment --retriever vector --k 5 --retrieval-only --reps 1  # no LLM
"""

import argparse
import json
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

from langsmith import Client
from langsmith.evaluation import evaluate_existing

from app.core.config import get_settings
from app.ingest.splitters import CHUNKINGS
from app.rag.chain import build_rag_chain, format_docs
from app.rag.retrievers import CONTEXT_K, RETRIEVERS
from evals.corpus import eval_user, ingest_corpus
from evals.evaluators.generation import abstention, citations, make_judges, retrieval
from evals.offline.stats import bootstrap_ci

DATASETS = Path(__file__).parents[1] / "datasets"
REPORTS = Path(__file__).parents[1] / "reports"


def ensure_dataset(client: Client, name: str, input_keys: tuple = ("question",)) -> None:
    """Upload datasets/<name without -vN>.jsonl as <name> once; edits need a new version."""
    if client.has_dataset(dataset_name=name):
        return
    rows = [json.loads(line) for line in (DATASETS / f"{name.rsplit('-v', 1)[0]}.jsonl").open()]
    ds = client.create_dataset(name)
    client.create_examples(
        dataset_id=ds.id,
        examples=[
            {
                "inputs": {k: r[k] for k in input_keys},
                # everything except the inputs and bookkeeping is a reference output
                "outputs": {
                    k: v for k, v in r.items() if k not in ("id", "tags", "split", *input_keys)
                },
                "metadata": {"golden_id": r["id"], "tags": r["tags"]},
                "split": r["split"],
            }
            for r in rows
        ],
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="golden-v3")
    ap.add_argument("--split", default="dev", help="dev | test | all")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--judge", default=None, help="judge model; defaults to JUDGE_MODEL")
    ap.add_argument("--retriever", default="hybrid", choices=sorted(RETRIEVERS))
    ap.add_argument(
        "--k", type=int, default=CONTEXT_K, help="chunks retrieved; hit@5 still scores the top 5"
    )
    ap.add_argument("--chunking", default="1000-150", choices=CHUNKINGS)
    ap.add_argument(
        "--retrieval-only", action="store_true", help="score retrieval only; no LLM calls"
    )
    ap.add_argument("--grade", action="store_true", help="relevance-grade chunks first (E4)")
    ap.add_argument("--no-judge", action="store_true", help="skip LLM judges; code metrics only")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--summarize", metavar="EXPERIMENT", help="only re-read an existing experiment")
    ap.add_argument("--rejudge", metavar="EXPERIMENT", help="run the LLM judges on its outputs")
    args = ap.parse_args()
    judge = args.judge or get_settings().judge_model

    client = Client()
    if args.rejudge:
        evaluate_existing(args.rejudge, evaluators=make_judges(judge), client=client)
        summarize(client, args.rejudge, judge)
        return
    if args.summarize:
        summarize(client, args.summarize, judge)
        return
    ensure_dataset(client, args.dataset)
    ingest_corpus(args.chunking)  # idempotent; guarantees the chunks (and v1 gold ids) exist
    user = eval_user(args.chunking)
    retriever = RETRIEVERS[args.retriever](user, k=args.k)
    variant = f"{args.retriever}-k{args.k}-{args.chunking}"

    if args.retrieval_only:
        judge = None

        def target(inputs: dict) -> dict:
            docs = retriever.invoke(inputs["question"])
            return {
                "retrieved_ids": [d.metadata["chunk_id"] for d in docs],
                "retrieved_texts": [d.page_content for d in docs],
            }

        evaluators = [retrieval]
        prefix = f"{args.dataset}-{args.split}-{variant}-retrieval"
    else:
        # shortcut: blanket retry for free-tier rate limits (Groq 1000 out tok/min); drop when paid
        chain = build_rag_chain(user, retriever=retriever, grade=args.grade).with_retry(
            stop_after_attempt=8, exponential_jitter_params={"initial": 15, "max": 90}
        )

        def target(inputs: dict) -> dict:
            out = chain.invoke(inputs["question"])
            return {
                "report": out["report"].model_dump(),
                "retrieved_ids": [d.metadata["chunk_id"] for d in out["retrieved"]],
                "retrieved_texts": [d.page_content for d in out["retrieved"]],
                "context": format_docs(out["docs"]),  # what the model saw, after grading
            }

        if args.no_judge:
            judge = None
        evaluators = [retrieval, citations, abstention, *(make_judges(judge) if judge else [])]
        prefix = f"{args.dataset}-{args.split}-{variant}-{'grade' if args.grade else 'nograde'}"

    splits = None if args.split == "all" else [args.split]
    results = client.evaluate(
        target,
        data=client.list_examples(dataset_name=args.dataset, splits=splits),
        evaluators=evaluators,
        experiment_prefix=prefix,
        num_repetitions=args.reps,
        max_concurrency=args.concurrency,
        metadata={
            "dataset": args.dataset,
            "split": args.split,
            "retriever": args.retriever,
            "chunking": args.chunking,
            "retrieval_only": args.retrieval_only,
            "grade": args.grade and not args.retrieval_only,
            "large_model": None if args.retrieval_only else get_settings().large_model,
            "judge": judge,
        },
    )

    wait_for_ingest(client, results.experiment_name, expected=sum(1 for _ in results))
    summarize(client, results.experiment_name, judge)


def wait_for_ingest(client: Client, experiment: str, expected: int, tries: int = 30) -> None:
    """LangSmith ingests runs and feedback async; fast runs finish before they're queryable."""
    for _ in range(tries):
        runs = list(client.list_runs(project_name=experiment, is_root=True))
        ids = {r.id for r in runs if not r.error}  # errored runs get no feedback
        if len(runs) >= expected and (
            not ids or {f.run_id for f in client.list_feedback(run_ids=list(ids))} >= ids
        ):
            return
        time.sleep(2)
    print(f"warning: {experiment} not fully ingested after {tries * 2}s; re-run with --summarize")


def summarize(client: Client, experiment: str, judge: str | None = None) -> dict:
    """Read an experiment back from LangSmith (works for interrupted runs too) and print metrics.

    Repetitions are averaged per example first, so the CI is over examples, not over reps.
    """
    runs = list(client.list_runs(project_name=experiment, is_root=True))
    ok = {r.id: r.reference_example_id for r in runs if not r.error}
    per_example = defaultdict(lambda: defaultdict(list))  # key -> example -> scores
    per_run = defaultdict(lambda: defaultdict(list))  # run -> key -> scores
    for f in client.list_feedback(run_ids=list(ok)):
        if f.score is not None:
            per_example[f.key][ok[f.run_id]].append(float(f.score))
            per_run[f.run_id][f.key].append(float(f.score))

    reps = Counter(ok.values())
    secs = [(r.end_time - r.start_time).total_seconds() for r in runs if not r.error and r.end_time]
    summary = {
        "latency_s_p50": statistics.median(secs) if secs else None,
        "experiment": experiment,
        "judge": judge,
        "runs_ok": len(ok),
        "runs_failed": len(runs) - len(ok),
        "examples": len(reps),
        "reps_per_example": dict(Counter(reps.values())),
        "metrics": {},
    }
    print(f"\n{experiment}  runs ok={len(ok)} failed={len(runs) - len(ok)} examples={len(reps)}")
    if secs:
        print(f"latency p50 {statistics.median(secs):.2f}s")
    print(f"{'metric':<18}{'mean':>7}  95% CI          n_examples")
    for key in sorted(per_example):
        xs = [statistics.fmean(v) for v in per_example[key].values()]
        lo, hi = bootstrap_ci(xs)
        summary["metrics"][key] = {"mean": statistics.fmean(xs), "ci95": [lo, hi], "n": len(xs)}
        print(f"{key:<18}{statistics.fmean(xs):>7.3f}  [{lo:.3f}, {hi:.3f}]  {len(xs)}")
    perf = performance([r for r in runs if not r.error], secs)
    if perf:
        summary["performance"] = perf
        print("performance (from run outputs; per run):")
        for key, v in perf.items():
            print(f"  {key:<16}{v['mean']:>10.4g}  [{v['ci95'][0]:.4g}, {v['ci95'][1]:.4g}]")
    summary["per_question"] = per_question(client, runs, per_run)
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / f"{experiment}.json").write_text(json.dumps(summary, indent=2))
    return summary


QUESTION_KEYS = ("hit@5", "false_refusal", "correctness", "groundedness")


def per_question(client: Client, runs: list, scores: dict) -> list[dict]:
    """One row per example and repetition, failed runs included; None = not scored.

    LangSmith stores no repetition number, so repetitions are numbered by start time.
    """
    ids = list({r.reference_example_id for r in runs})
    examples = client.list_examples(example_ids=ids) if ids else []
    golden = {e.id: (e.metadata or {}).get("golden_id") for e in examples}
    seen: Counter = Counter()
    rows = []
    for r in sorted(runs, key=lambda r: r.start_time):
        seen[r.reference_example_id] += 1
        got = scores.get(r.id, {})
        rows.append(
            {
                "golden_id": golden.get(r.reference_example_id),
                "repetition": seen[r.reference_example_id],
                "failed": bool(r.error),
                # mean: a re-judged run has several scores per key, averaged as in the summary
                **{k: statistics.fmean(got[k]) if k in got else None for k in QUESTION_KEYS},
                "latency_s": (r.end_time - r.start_time).total_seconds() if r.end_time else None,
            }
        )
    return sorted(rows, key=lambda row: (row["golden_id"] or "", row["repetition"]))


PERF_KEYS = ("model_calls", "cache_hits", "total_tokens", "cost_usd")


def performance(runs: list, secs: list[float]) -> dict:
    """Cost and latency per run, read from the target's outputs (feedback caps scores at 1e5)."""
    out = {}
    for key in PERF_KEYS:
        xs = [float(r.outputs[key]) for r in runs if key in (r.outputs or {})]
        if xs:
            lo, hi = bootstrap_ci(xs)
            out[key] = {"mean": statistics.fmean(xs), "ci95": [lo, hi], "n": len(xs)}
    if out and len(secs) >= 2:
        # inclusive: never beyond the slowest run (the default extrapolates on small n)
        p95 = statistics.quantiles(secs, n=20, method="inclusive")[-1]
        out["latency_s_p95"] = {"mean": p95, "ci95": [min(secs), max(secs)], "n": len(secs)}
    return out


if __name__ == "__main__":
    main()
