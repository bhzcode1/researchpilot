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


def ingest_corpus() -> list[dict]:
    return [ingest(src, EVAL_USER) for src in SOURCES]


if __name__ == "__main__":
    for src, r in zip(SOURCES, ingest_corpus(), strict=True):
        print(src, r)
