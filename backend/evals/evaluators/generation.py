"""Generation evaluators in LangSmith's (inputs, outputs, reference_outputs) form.

Code: retrieval, citation validity, abstention. LLM judges: correctness, groundedness.
"""

from langchain.chat_models import init_chat_model
from openevals.llm import create_llm_as_judge
from openevals.prompts import CORRECTNESS_PROMPT, RAG_GROUNDEDNESS_PROMPT

from evals.evaluators.backoff import with_backoff
from evals.evaluators.retrieval import evidence_metrics, hit_at_k, mrr, recall_at_k


def answer_text(report: dict) -> str:
    claims = "\n".join(f"- {f['claim']}" for f in report["findings"])
    return f"{report['summary']}\n{claims}".strip()


def retrieval(outputs: dict, reference_outputs: dict) -> dict:
    if "gold_evidence" in reference_outputs:  # golden-v2+: chunking-independent
        m = evidence_metrics(outputs["retrieved_texts"], reference_outputs["gold_evidence"]) or {}
        return {
            "results": [
                {"key": "hit@5", "score": m.get("hit")},
                {"key": "recall@5", "score": m.get("recall")},
                {"key": "mrr", "score": m.get("mrr")},
            ]
        }
    got, gold = outputs["retrieved_ids"], reference_outputs["gold_chunk_ids"]
    return {
        "results": [
            {"key": "hit@5", "score": hit_at_k(got, gold)},
            {"key": "recall@5", "score": recall_at_k(got, gold)},
            {"key": "mrr", "score": mrr(got, gold)},
        ]
    }


def citations(outputs: dict) -> dict:
    """Share of cited chunk_ids that were actually retrieved (target 100%)."""
    cited = [c["chunk_id"] for f in outputs["report"]["findings"] for c in f["citations"]]
    if not cited:
        return {"key": "citation_validity", "score": None}
    ok = set(outputs["retrieved_ids"])
    return {"key": "citation_validity", "score": sum(c in ok for c in cited) / len(cited)}


def abstention(outputs: dict, reference_outputs: dict) -> dict:
    refused = not outputs["report"]["answerable"]
    unanswerable = not reference_outputs["answerable"]
    return {
        "results": [
            {"key": "correct_refusal", "score": float(refused) if unanswerable else None},
            {"key": "false_refusal", "score": None if unanswerable else float(refused)},
        ]
    }


def make_judges(judge_model: str) -> list:
    """LLM-judge evaluators. openevals needs a plain chat model, so no fallback wrapper here."""
    judge = init_chat_model(judge_model, max_retries=8)  # SDK backoff honours 429 retry-after
    correctness = with_backoff(
        create_llm_as_judge(prompt=CORRECTNESS_PROMPT, judge=judge, feedback_key="correctness")
    )
    grounded = with_backoff(
        create_llm_as_judge(
            prompt=RAG_GROUNDEDNESS_PROMPT, judge=judge, feedback_key="groundedness"
        )
    )

    def correctness_ev(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
        if not reference_outputs["answerable"] or not outputs["report"]["answerable"]:
            return {"key": "correctness", "score": None}  # refusals are scored by abstention
        return correctness(
            inputs=inputs["question"],
            outputs=answer_text(outputs["report"]),
            reference_outputs=reference_outputs["reference_answer"],
        )

    def groundedness_ev(outputs: dict) -> dict:
        if not outputs["report"]["answerable"]:
            return {"key": "groundedness", "score": None}
        return grounded(context=outputs["context"], outputs=answer_text(outputs["report"]))

    return [correctness_ev, groundedness_ev]
