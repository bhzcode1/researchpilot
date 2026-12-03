"""Online evals: score production traces and queue bad ones for human review (§9.6).

python -m evals.online.score_traces --hours 24          # project = LANGSMITH_PROJECT
python -m evals.online.score_traces --no-judge          # code evaluators only, no LLM calls

Meant to run on a schedule. Scores 100% of thumbs-down runs plus a fixed SAMPLE of the rest
(the same runs on every rerun). Reference-free evaluators, written as LangSmith feedback:
- schema_valid (code): the run's report parses as Report
- latency_s (code): wall time of the run
- groundedness (LLM, E7 rubric prompt): every claim is supported by the researcher's evidence
  quotes; skipped for abstentions and for answers without evidence (calculator, email, greetings)
Thumbs down, schema_valid 0 or groundedness 0 -> annotation queue QUEUE, where a reviewer can
mark the run for curation (curate_from_traces.py).
"""

import argparse
import hashlib
import os
from datetime import UTC, datetime, timedelta

from langchain.chat_models import init_chat_model
from langsmith import Client
from openevals.llm import create_llm_as_judge
from pydantic import ValidationError

from app.core.config import get_settings
from app.core.schemas import Report
from evals.evaluators.generation import answer_text
from evals.judges.prompts import RUBRIC_GROUNDEDNESS

QUEUE = "researchpilot-review"
SAMPLE = 0.2
SCORED, QUEUED = "schema_valid", "queued"  # feedback keys that mark a run as done
QUEUE_INSTRUCTIONS = """Runs land here after a thumbs down or a low online-eval score.
1. Read the question, the report and the researcher's evidence (outputs.findings).
2. Leave feedback `curate`: score 1 to add the run to the curated dataset, 0 to skip it.
   With score 1, put the correct answer in the comment, or write UNANSWERABLE if the user's
   sources can't answer it. curate_from_traces.py turns these into dataset rows."""


def sampled(run_id, rate: float = SAMPLE) -> bool:
    """Deterministic per run, so reruns and backfills pick the same runs."""
    return int(hashlib.sha256(str(run_id).encode()).hexdigest()[:8], 16) / 16**8 < rate


def report_of(outputs: dict | None) -> dict | None:
    """Graph runs store the writer's report; researcher-only runs store structured_response."""
    outputs = outputs or {}
    return outputs.get("report") or outputs.get("structured_response")


def evidence(outputs: dict, report: dict) -> str:
    """The quotes the answer was written from: the researcher's findings, else its own citations."""
    findings = outputs.get("findings") or report.get("findings") or []
    quotes = {(c["chunk_id"], c["quote"]) for f in findings for c in f.get("citations", [])}
    return "\n".join(f"[{cid}] {q}" for cid, q in sorted(quotes))


def score_run(run, judge=None) -> dict[str, float | None]:
    report = report_of(run.outputs)
    if report is None:  # interrupted for approval, or stopped by the budget / loop guard
        return {}
    try:
        Report.model_validate(report)
        valid = 1.0
    except ValidationError:
        valid = 0.0
    scores = {SCORED: valid, "latency_s": (run.end_time - run.start_time).total_seconds()}
    ctx = evidence(run.outputs, report) if valid else ""
    if judge and ctx and report.get("answerable"):
        scores["groundedness"] = float(judge(context=ctx, outputs=answer_text(report))["score"])
    return scores


def needs_review(scores: dict) -> bool:
    return scores.get("user_rating") == 0 or 0 in (scores.get(SCORED), scores.get("groundedness"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default=None, help="defaults to LANGSMITH_PROJECT")
    ap.add_argument("--hours", type=float, default=24)
    ap.add_argument("--sample", type=float, default=SAMPLE)
    ap.add_argument("--judge", default=None, help="judge model; defaults to JUDGE_MODEL")
    ap.add_argument("--no-judge", action="store_true")
    args = ap.parse_args()
    project = args.project or os.environ.get("LANGSMITH_PROJECT", "default")
    judge = None
    if not args.no_judge:
        llm = init_chat_model(args.judge or get_settings().judge_model, max_retries=8)
        judge = create_llm_as_judge(prompt=RUBRIC_GROUNDEDNESS, judge=llm)

    client = Client()
    since = datetime.now(UTC) - timedelta(hours=args.hours)
    runs = [
        r
        for r in client.list_runs(project_name=project, is_root=True, start_time=since)
        if r.name == "LangGraph" and not r.error and r.end_time
    ]
    have: dict = {r.id: {} for r in runs}  # run -> feedback key -> score
    for f in client.list_feedback(run_ids=list(have)) if runs else []:
        have[f.run_id][f.key] = f.score

    scored, to_queue = 0, []
    for r in runs:
        fb = have[r.id]
        if SCORED not in fb and (fb.get("user_rating") == 0 or sampled(r.id, args.sample)):
            new = score_run(r, judge)
            for key, value in new.items():
                client.create_feedback(r.id, key, score=value, feedback_source_type="model")
            fb |= new
            scored += bool(new)
        if QUEUED not in fb and needs_review(fb):
            to_queue.append(r.id)

    if to_queue:
        queue = next(iter(client.list_annotation_queues(name=QUEUE)), None) or (
            client.create_annotation_queue(name=QUEUE, rubric_instructions=QUEUE_INSTRUCTIONS)
        )
        client.add_runs_to_annotation_queue(queue.id, run_ids=to_queue)
        for rid in to_queue:  # marker so a later run doesn't queue it twice
            client.create_feedback(rid, QUEUED, score=1, feedback_source_type="model")
    print(
        f"{project}: {len(runs)} runs in {args.hours:g}h, {scored} scored, {len(to_queue)} queued"
    )


if __name__ == "__main__":
    main()
