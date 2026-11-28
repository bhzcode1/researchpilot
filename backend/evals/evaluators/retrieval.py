"""Retrieval metrics against gold chunk IDs (code). None means not applicable."""


def hit_at_k(retrieved: list[str], gold: list[str], k: int = 5) -> float | None:
    return float(bool(set(retrieved[:k]) & set(gold))) if gold else None


def recall_at_k(retrieved: list[str], gold: list[str], k: int = 5) -> float | None:
    return len(set(retrieved[:k]) & set(gold)) / len(set(gold)) if gold else None


def mrr(retrieved: list[str], gold: list[str]) -> float | None:
    if not gold:
        return None
    return next((1 / i for i, r in enumerate(retrieved, 1) if r in gold), 0.0)
