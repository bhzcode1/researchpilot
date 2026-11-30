from evals.evaluators.generation import abstention, citations, retrieval
from evals.evaluators.retrieval import evidence_metrics, hit_at_k, mrr, recall_at_k
from evals.offline.stats import bootstrap_ci


def test_retrieval_metrics():
    got = ["a", "b", "c", "d", "e", "f"]
    assert hit_at_k(got, ["f"]) == 0.0 and hit_at_k(got, ["c"]) == 1.0
    assert recall_at_k(got, ["a", "f"]) == 0.5
    assert mrr(got, ["c"]) == 1 / 3 and mrr(got, ["z"]) == 0.0
    assert hit_at_k(got, []) is None and mrr(got, []) is None  # unanswerable rows are skipped


def _report(answerable, cited=()):
    findings = [{"claim": "x", "citations": [{"chunk_id": c} for c in cited]}]
    return {"answerable": answerable, "summary": "s", "findings": findings if cited else []}


def test_citation_validity_and_abstention():
    out = {"retrieved_ids": ["a", "b"], "report": _report(True, ["a", "z"])}
    assert citations(out)["score"] == 0.5
    assert citations({"retrieved_ids": [], "report": _report(False)})["score"] is None
    refused = {"report": _report(False)}
    scores = {r["key"]: r["score"] for r in abstention(refused, {"answerable": False})["results"]}
    assert scores == {"correct_refusal": 1.0, "false_refusal": None}
    scores = {r["key"]: r["score"] for r in abstention(refused, {"answerable": True})["results"]}
    assert scores == {"correct_refusal": None, "false_refusal": 1.0}
    assert (
        retrieval({"retrieved_ids": ["a"]}, {"gold_chunk_ids": ["a"]})["results"][0]["score"] == 1
    )


def test_bootstrap_ci_brackets_mean():
    lo, hi = bootstrap_ci([0.0, 1.0] * 10)
    assert lo < 0.5 < hi and bootstrap_ci([1.0] * 5) == (1.0, 1.0)


def test_evidence_metrics_match_quotes_in_any_chunking():
    texts = [
        "intro text",
        "We use the\nBooksCorpus (800M words)",
        "and English  Wikipedia (2,500M)",
    ]
    ev = ["booksCorpus (800M words)", "English Wikipedia (2,500M"]
    assert evidence_metrics(texts, ev) == {"hit": 1.0, "recall": 1.0, "mrr": 0.5}
    assert evidence_metrics(texts, ev, k=2) == {"hit": 1.0, "recall": 0.5, "mrr": 0.5}
    assert evidence_metrics(["nothing"], ev) == {"hit": 0.0, "recall": 0.0, "mrr": 0.0}
    assert evidence_metrics(texts, []) is None  # unanswerable
    out = {"retrieved_ids": ["x"], "retrieved_texts": texts}
    scores = {r["key"]: r["score"] for r in retrieval(out, {"gold_evidence": ev})["results"]}
    assert scores == {"hit@5": 1.0, "recall@5": 1.0, "mrr": 0.5}
    scores = {r["key"]: r["score"] for r in retrieval(out, {"gold_evidence": []})["results"]}
    assert set(scores.values()) == {None}
