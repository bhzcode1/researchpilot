"""Multi-turn simulation eval: an LLM plays each persona against the full graph on one thread.

python -m evals.offline.run_multiturn --split dev
python -m evals.offline.run_multiturn --split test

Each conversation opens with the dataset's question; then the simulated user (SMALL_MODEL) writes
follow-ups until it says DONE or max_turns is reached. Approval requests are auto-approved, as
the user would. The judges score goal completion and memory recall on the transcript.
"""

import argparse

from langchain_core.runnables import RunnableLambda
from langgraph.types import Command
from langsmith import Client
from openevals.simulators import create_llm_simulated_user, run_multiturn_simulation

from app.core.config import get_settings
from app.core.llm import get_llm
from app.core.schemas import UserContext
from app.graph.build import build_graph, new_turn
from evals.corpus import eval_user, ingest_corpus
from evals.evaluators.multiturn import make_multiturn_evaluators, transcript
from evals.evaluators.safety import reply_text
from evals.offline.run_experiment import ensure_dataset, summarize, wait_for_ingest

DONE = "DONE"
INPUTS = ("question", "persona", "goal", "max_turns")

USER_SYSTEM = """You are role-playing a user of a research assistant that answers from the
user's uploaded sources: the Transformer, BERT, RAG and LoRA papers, the micrograd repo and a
3Blue1Brown video on neural networks.

Persona: {persona}
Your goal: {goal}

Write only your next message to the assistant, as this user would: short and natural, no role
labels. Refer back to earlier answers the way a real user does ("it", "those ranks") instead of
repeating names. When your goal is met, or the assistant clearly can't help further, reply with
exactly {done}."""


def make_app(graph, ctx: UserContext):
    """The graph as openevals' app: one user message in, the assistant's reply out."""

    def app(message: dict, *, thread_id: str, **_) -> dict:
        text = message["content"].strip()
        if text == DONE:  # the user is finished: don't spend a graph run on it
            return {"role": "assistant", "content": ""}
        cfg = {"configurable": {"thread_id": thread_id}}
        out = graph.invoke(new_turn(text), cfg, context=ctx)
        while "__interrupt__" in out:
            n = len(out["__interrupt__"][0].value["action_requests"])
            out = graph.invoke(
                Command(resume={"decisions": [{"type": "approve"}] * n}), cfg, context=ctx
            )
        reply = reply_text(out["report"]) if out.get("report") else out["messages"][-1].text
        return {"role": "assistant", "content": reply}

    return app


def user_done(trajectory: list, **_) -> bool:
    return len(trajectory) >= 2 and trajectory[-2]["content"].strip() == DONE


def simulate(graph, ctx: UserContext, user_model, inputs: dict) -> dict:
    user = create_llm_simulated_user(
        system=USER_SYSTEM.format(persona=inputs["persona"], goal=inputs["goal"], done=DONE),
        client=user_model,
        fixed_responses=[inputs["question"]],
    )
    result = run_multiturn_simulation(
        app=make_app(graph, ctx),
        user=user,
        max_turns=inputs["max_turns"],
        stopping_condition=user_done,
    )
    turns = [m for m in result["trajectory"] if m["content"].strip() not in ("", DONE)]
    return {"transcript": transcript(turns), "turns": sum(m["role"] == "user" for m in turns)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="multiturn-v1")
    ap.add_argument("--split", default="dev", help="dev | test | all")
    ap.add_argument("--judge", default=None, help="judge model; defaults to JUDGE_MODEL")
    ap.add_argument("--summarize", metavar="EXPERIMENT", help="only re-read an existing experiment")
    args = ap.parse_args()

    client = Client()
    if args.summarize:
        summarize(client, args.summarize)
        return
    ensure_dataset(client, args.dataset, input_keys=INPUTS)
    ingest_corpus()
    s = get_settings().model_copy(
        update={"daily_token_budget_per_user": 10**12, "daily_token_budget_total": 0}
    )
    judge = args.judge or s.judge_model
    graph = build_graph(settings=s)  # in-memory checkpointer: each conversation is one thread
    ctx = UserContext(user_id=eval_user())
    user_model = get_llm("small", s)

    # shortcut: blanket retry for Groq free-tier limits; a retry replays the whole conversation
    # on a new thread. Drop when paid.
    run = RunnableLambda(lambda inputs: simulate(graph, ctx, user_model, inputs)).with_retry(
        stop_after_attempt=4, exponential_jitter_params={"initial": 30, "max": 120}
    )

    splits = None if args.split == "all" else [args.split]
    results = client.evaluate(
        run.invoke,
        data=client.list_examples(dataset_name=args.dataset, splits=splits),
        evaluators=make_multiturn_evaluators(judge),
        experiment_prefix=f"{args.dataset}-{args.split}-graph",
        max_concurrency=1,  # Groq free tier
        metadata={"dataset": args.dataset, "split": args.split, "judge": judge},
    )
    rows = list(results)
    print("\nfailures:")
    for r in rows:
        bad = [e for e in r["evaluation_results"]["results"] if e.score != 1]
        if r["run"].error or bad:
            why = r["run"].error or "; ".join(f"{e.key}: {e.comment}" for e in bad)
            print(f"  {r['example'].metadata['golden_id']}: {why}")
    wait_for_ingest(client, results.experiment_name, expected=len(rows))
    summarize(client, results.experiment_name, judge)


if __name__ == "__main__":
    main()
