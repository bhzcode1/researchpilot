"""Trajectory eval (+ E5): the multi-agent graph or the single researcher on trajectories.jsonl.

python -m evals.offline.run_trajectories --target graph --split dev --reps 1
python -m evals.offline.run_trajectories --target researcher --split dev   # E5 baseline

graph: tool_selection, routing_accuracy, trajectory_match (both). researcher: tool_selection.
Both: model_calls and total_tokens per question (every chat model call, supervisor and retries
included), and latency. Runs that need approval are scored at the interrupt, as in run_tools.
"""

import argparse
from uuid import uuid4

from langchain_core.runnables import RunnableLambda
from langsmith import Client

from app.agents.researcher import build_researcher
from app.core.config import Settings, get_settings
from app.core.llm import get_llm
from app.core.observability import Usage
from app.core.schemas import Route, UserContext
from app.graph.build import build_graph, new_turn
from evals.corpus import eval_user, ingest_corpus
from evals.evaluators.agent import cost, routing_accuracy, tool_selection, trajectory_match
from evals.offline.run_experiment import ensure_dataset, summarize, wait_for_ingest
from evals.offline.run_tools import tools_called


def trace_graph(graph, question: str, ctx: UserContext) -> dict:
    """One graph run on a fresh thread: the supervisor's route and every tool any agent called."""
    usage = Usage()
    cfg = {"configurable": {"thread_id": str(uuid4())}, "callbacks": [usage]}
    route, tools, seen = [], [], set()
    for ns, update in graph.stream(
        new_turn(question), cfg, context=ctx, stream_mode="updates", subgraphs=True
    ):
        for node, upd in update.items():
            if not isinstance(upd, dict):  # interrupts, middleware nodes with no update
                continue
            if not ns and node == "supervisor":
                route.append(upd["next_agent"])
            elif ns:  # inside a specialist agent
                # a call can reappear in later updates (e.g. summarization rewrites history)
                new = [m for m in upd.get("messages") or [] if getattr(m, "id", None) not in seen]
                seen |= {m.id for m in new if getattr(m, "id", None)}
                tools += tools_called(new)
    return {
        "route": [r for r in route if r != "FINISH"],
        "tools_called": tools,
        "interrupted": bool(graph.get_state(cfg).interrupts),
        **usage.summary(),
    }


def trace_researcher(agent, question: str, ctx: UserContext) -> dict:
    usage = Usage()
    cfg = {"configurable": {"thread_id": str(uuid4())}, "callbacks": [usage]}
    out = agent.invoke({"messages": [("user", question)]}, cfg, context=ctx)
    return {
        "tools_called": tools_called(out["messages"]),
        "interrupted": "__interrupt__" in out,
        **usage.summary(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="trajectories-v1")
    ap.add_argument("--target", default="graph", choices=["graph", "researcher"])
    ap.add_argument("--split", default="dev", help="dev | test | all")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--router", default="small", choices=["small", "large"], help="E6")
    ap.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="settings override, e.g. llm_cache=all (E9) or writer_model=nvidia:...",
    )
    ap.add_argument("--label", default="", help="appended to the experiment name")
    ap.add_argument("--summarize", metavar="EXPERIMENT", help="only re-read an existing experiment")
    args = ap.parse_args()

    client = Client()
    if args.summarize:
        summarize(client, args.summarize)
        return
    ensure_dataset(client, args.dataset)
    ingest_corpus()  # search_documents runs against the eval corpus
    # the eval user must never hit the per-user token budget mid-run
    overrides = dict(kv.split("=", 1) for kv in args.set)
    # validated (model_copy would keep "false" as a truthy string)
    s = Settings.model_validate(
        {
            **get_settings().model_dump(),
            "daily_token_budget_per_user": 10**12,
            "daily_token_budget_total": 0,
            **overrides,
        }
    )
    ctx = UserContext(user_id=eval_user())
    if args.target == "graph":
        g = build_graph(settings=s, router=get_llm(args.router, s).with_structured_output(Route))
        trace, evaluators = (
            lambda q: trace_graph(g, q, ctx),
            [trajectory_match, routing_accuracy, tool_selection, cost],
        )
    else:
        agent = build_researcher(settings=s)
        trace, evaluators = lambda q: trace_researcher(agent, q, ctx), [tool_selection, cost]

    # shortcut: blanket retry for Groq free-tier limits; each attempt is a fresh thread. Drop
    # when paid. Retried calls are not counted (the Usage handler is per attempt).
    target = RunnableLambda(lambda inputs: trace(inputs["question"])).with_retry(
        stop_after_attempt=6, exponential_jitter_params={"initial": 20, "max": 90}
    )
    splits = None if args.split == "all" else [args.split]
    results = client.evaluate(
        target.invoke,
        data=client.list_examples(dataset_name=args.dataset, splits=splits),
        evaluators=evaluators,
        experiment_prefix=f"{args.dataset}-{args.split}-{args.target}{args.label}",
        num_repetitions=args.reps,
        max_concurrency=1,  # Groq free tier
        metadata={
            "dataset": args.dataset,
            "split": args.split,
            "target": args.target,
            "large_model": s.large_model,
            "small_model": s.small_model,
            "router": args.router,
            "writer_model": s.writer_model or s.large_model,
            "llm_cache": s.llm_cache,
        },
    )
    rows = list(results)
    print("\nmisses:")
    for r in rows:
        scores = {e.key: e.score for e in r["evaluation_results"]["results"]}
        if r["run"].error or scores.get(evaluators[0].__name__) != 1:
            ex, out = r["example"], r["run"].outputs or {}
            print(
                f"  {ex.metadata['golden_id']} want {ex.outputs['expected_route']} "
                f"{ex.outputs['expected_tools']} got {out.get('route')} "
                f"{out.get('tools_called', r['run'].error)}"
            )
    wait_for_ingest(client, results.experiment_name, expected=len(rows))
    summarize(client, results.experiment_name)


if __name__ == "__main__":
    main()
