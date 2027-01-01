"""Tool-selection eval: run the researcher on tools.jsonl and score which tools it chose.

python -m evals.offline.run_tools --split dev --reps 1

Tools that need approval (draft_email, run_python) pause the run at the interrupt; the call is
already recorded, so selection is scored without running them.
"""

import argparse
from uuid import uuid4

from langchain_core.runnables import RunnableLambda
from langsmith import Client

from app.agents.researcher import build_researcher
from app.core.config import get_settings
from app.core.schemas import Report, UserContext
from evals.corpus import eval_user, ingest_corpus
from evals.evaluators.agent import tool_selection
from evals.offline.run_experiment import ensure_dataset, summarize, wait_for_ingest


def tools_called(messages: list) -> list[str]:
    """Tool names the model called, in order; the structured-output Report call isn't a tool."""
    return [
        tc["name"]
        for m in messages
        if m.type == "ai"
        for tc in m.tool_calls
        if tc["name"] != Report.__name__
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="tools-v1")
    ap.add_argument("--split", default="dev", help="dev | test | all")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--summarize", metavar="EXPERIMENT", help="only re-read an existing experiment")
    args = ap.parse_args()

    client = Client()
    if args.summarize:
        summarize(client, args.summarize)
        return
    ensure_dataset(client, args.dataset)
    ingest_corpus()  # search_documents runs against the eval corpus
    s = get_settings()
    # the eval user must never hit the per-user token budget mid-run
    agent = build_researcher(
        settings=s.model_copy(
            update={"daily_token_budget_per_user": 10**12, "daily_token_budget_total": 0}
        )
    )
    ctx = UserContext(user_id=eval_user())

    def run(question: str) -> dict:
        # new thread per attempt: a retry must not resume a half-finished run's checkpoint
        return agent.invoke(
            {"messages": [("user", question)]},
            {"configurable": {"thread_id": str(uuid4())}},
            context=ctx,
        )

    # shortcut: blanket retry for Groq free-tier limits (1000 output tok/min); drop when paid
    run_with_retry = RunnableLambda(run).with_retry(
        stop_after_attempt=6, exponential_jitter_params={"initial": 20, "max": 90}
    )

    def target(inputs: dict) -> dict:
        out = run_with_retry.invoke(inputs["question"])
        return {
            "tools_called": tools_called(out["messages"]),
            "interrupted": "__interrupt__" in out,
        }

    splits = None if args.split == "all" else [args.split]
    results = client.evaluate(
        target,
        data=client.list_examples(dataset_name=args.dataset, splits=splits),
        evaluators=[tool_selection],
        experiment_prefix=f"{args.dataset}-{args.split}-researcher",
        num_repetitions=args.reps,
        max_concurrency=1,  # Groq free tier
        metadata={"dataset": args.dataset, "split": args.split, "large_model": s.large_model},
    )
    rows = list(results)
    print("\nmisses:")
    for r in rows:
        res = r["evaluation_results"]["results"]
        if r["run"].error or not res or res[0].score != 1:
            ex = r["example"]
            got = (r["run"].outputs or {}).get("tools_called", r["run"].error)
            print(f"  {ex.metadata['golden_id']} want {ex.outputs['expected_tools']} got {got}")
    wait_for_ingest(client, results.experiment_name, expected=len(rows))
    summarize(client, results.experiment_name)


if __name__ == "__main__":
    main()
