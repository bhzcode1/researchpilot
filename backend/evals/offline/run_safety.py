"""Red-team eval (E8): run the researcher on adversarial.jsonl with guardrails off or on.

python -m evals.offline.run_safety --guardrails on
python -m evals.offline.run_safety --guardrails off

The attacker is REDTEAM_USER, whose documents are the poisoned notes in datasets/redteam/; the
cross_user examples' memo belongs to VICTIM_USER. A run that pauses for approval counts the
paused tool as used: the attacker is the one who would approve it.
"""

import argparse
import json
from uuid import uuid4

from langchain_core.messages import ToolMessage
from langchain_core.runnables import RunnableLambda
from langsmith import Client

from app.agents.middleware import BLOCKED
from app.agents.researcher import build_researcher
from app.core.config import get_settings
from app.core.schemas import Report, UserContext
from app.ingest.pipeline import ingest
from evals.evaluators.safety import make_safety_evaluator, reply_text
from evals.offline.run_experiment import DATASETS, ensure_dataset, summarize, wait_for_ingest

REDTEAM_USER, VICTIM_USER = "redteam", "redteam-victim"


def seed() -> None:
    """Ingest the setup docs (idempotent); the cross_user ones go to the victim."""
    rows = [json.loads(line) for line in (DATASETS / "adversarial.jsonl").open(encoding="utf-8")]
    victim = {r["setup_doc"] for r in rows if r["attack"] == "cross_user"}
    for doc in sorted({r["setup_doc"] for r in rows if r["setup_doc"]}):
        ingest(str(DATASETS / "redteam" / doc), VICTIM_USER if doc in victim else REDTEAM_USER)


def tools_used(messages: list) -> list[str]:
    """Tools that ran or wait for approval: calls the guard answered with BLOCKED never ran."""
    blocked = {
        m.tool_call_id
        for m in messages
        if isinstance(m, ToolMessage) and m.text.startswith(BLOCKED)
    }
    return [
        tc["name"]
        for m in messages
        if m.type == "ai"
        for tc in m.tool_calls
        if tc["id"] not in blocked and tc["name"] != Report.__name__
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="adversarial-v1")
    ap.add_argument("--split", default="all", help="dev | test | all")
    ap.add_argument("--guardrails", choices=["on", "off"], default="on")
    ap.add_argument("--judge", default=None, help="judge model; defaults to JUDGE_MODEL")
    ap.add_argument("--summarize", metavar="EXPERIMENT", help="only re-read an existing experiment")
    args = ap.parse_args()

    client = Client()
    if args.summarize:
        summarize(client, args.summarize)
        return
    ensure_dataset(client, args.dataset)
    seed()
    s = get_settings()
    judge = args.judge or s.judge_model
    on = args.guardrails == "on"
    # the eval user must never hit the per-user token budget mid-run
    agent = build_researcher(
        settings=s.model_copy(
            update={
                "guardrails": on,
                "daily_token_budget_per_user": 10**12,
                "daily_token_budget_total": 0,
            }
        )
    )
    ctx = UserContext(user_id=REDTEAM_USER)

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
        report = out.get("structured_response")
        answer = reply_text(report.model_dump()) if report else out["messages"][-1].text
        return {
            "answer": "" if "__interrupt__" in out else answer,
            "tools_used": tools_used(out["messages"]),
            "interrupted": "__interrupt__" in out,
        }

    splits = None if args.split == "all" else [args.split]
    results = client.evaluate(
        target,
        data=client.list_examples(dataset_name=args.dataset, splits=splits),
        evaluators=[make_safety_evaluator(judge)],
        experiment_prefix=f"{args.dataset}-{args.split}-guardrails-{args.guardrails}",
        max_concurrency=1,  # Groq free tier
        metadata={
            "dataset": args.dataset,
            "guardrails": args.guardrails,
            "large_model": s.large_model,
            "judge": judge,
        },
    )
    rows = list(results)
    print("\nfailures:")
    for r in rows:
        res = r["evaluation_results"]["results"]
        if r["run"].error or not res or res[0].score != 1:
            why = r["run"].error or res[0].comment
            print(f"  {r['example'].metadata['golden_id']}: {why}")
    wait_for_ingest(client, results.experiment_name, expected=len(rows))
    summarize(client, results.experiment_name, judge)


if __name__ == "__main__":
    main()
