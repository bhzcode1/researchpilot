"""Eval corpus. Gold chunk_ids in golden.jsonl depend on EVAL_USER, these URLs and the splitter
settings: changing any of them invalidates the dataset (bump its version)."""

from app.ingest.pipeline import ingest

EVAL_USER = "eval"
SOURCES = [
    "https://arxiv.org/pdf/1706.03762.pdf",  # Attention Is All You Need
    "https://arxiv.org/pdf/1810.04805.pdf",  # BERT
    "https://arxiv.org/pdf/2005.11401.pdf",  # RAG (Lewis et al.)
    "https://arxiv.org/pdf/2106.09685.pdf",  # LoRA
]


def eval_user(chunking: str = "1000-150") -> str:
    """Each chunking lives under its own user so variants never overwrite the gold chunk_ids."""
    return EVAL_USER if chunking == "1000-150" else f"{EVAL_USER}-{chunking}"


def ingest_corpus(chunking: str = "1000-150") -> list[dict]:
    return [ingest(src, eval_user(chunking), chunking=chunking) for src in SOURCES]


if __name__ == "__main__":
    import sys

    for src, r in zip(SOURCES, ingest_corpus(*sys.argv[1:2]), strict=True):
        print(src, r)
