"""Retrieval metrics (code). None means not applicable.

Chunk-ID metrics need the 1000/150 chunks the gold IDs came from; evidence metrics match short
verbatim quotes inside the retrieved text, so they compare any chunking fairly (E1).
"""


def hit_at_k(retrieved: list[str], gold: list[str], k: int = 5) -> float | None:
    return float(bool(set(retrieved[:k]) & set(gold))) if gold else None


def recall_at_k(retrieved: list[str], gold: list[str], k: int = 5) -> float | None:
    return len(set(retrieved[:k]) & set(gold)) / len(set(gold)) if gold else None


def mrr(retrieved: list[str], gold: list[str]) -> float | None:
    if not gold:
        return None
    return next((1 / i for i, r in enumerate(retrieved, 1) if r in gold), 0.0)


def _norm(text: str) -> str:
    return " ".join(text.lower().split())


def evidence_metrics(texts: list[str], evidence: list[str], k: int = 5) -> dict | None:
    """hit@k / recall@k / MRR where a chunk counts if it contains a gold evidence quote."""
    if not evidence:
        return None
    ev = [_norm(e) for e in evidence]
    found = [{i for i, e in enumerate(ev) if e in _norm(t)} for t in texts]
    top = set().union(*found[:k])
    return {
        "hit": float(bool(top)),
        "recall": len(top) / len(ev),
        "mrr": next((1 / r for r, f in enumerate(found, 1) if f), 0.0),
    }
