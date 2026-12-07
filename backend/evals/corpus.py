"""Eval corpus. Gold chunk_ids in golden.jsonl depend on EVAL_USER, these URLs and the splitter
settings: changing any of them invalidates the dataset (bump its version)."""

import sys

from app.ingest.pipeline import ingest

EVAL_USER = "eval"
SOURCES = [
    "https://arxiv.org/pdf/1706.03762.pdf",  # Attention Is All You Need
    "https://arxiv.org/pdf/1810.04805.pdf",  # BERT
    "https://arxiv.org/pdf/2005.11401.pdf",  # RAG (Lewis et al.)
    "https://arxiv.org/pdf/2106.09685.pdf",  # LoRA
    # pinned commit: gold answers must not drift with the repo (golden-v3)
    "https://github.com/karpathy/micrograd/tree/7bc720e951fe422b8f8814aa5aa1b64121d26b4c",
    "https://www.youtube.com/watch?v=aircAruvnKk",  # 3Blue1Brown: But what is a neural network?
]


def eval_user(chunking: str = "1000-150") -> str:
    """Each chunking lives under its own user so variants never overwrite the gold chunk_ids."""
    return EVAL_USER if chunking == "1000-150" else f"{EVAL_USER}-{chunking}"


def ingest_corpus(chunking: str = "1000-150") -> list[dict | None]:
    """A source that fails to load is skipped with a warning (YouTube blocks transcript fetches
    from cloud IPs, e.g. the nightly workflow); questions on it then score as misses."""
    out = []
    for src in SOURCES:
        try:
            out.append(ingest(src, eval_user(chunking), chunking=chunking))
        except Exception as e:  # noqa: BLE001
            print(f"WARNING: skipped eval source {src}: {e!r}", file=sys.stderr)
            out.append(None)
    return out


if __name__ == "__main__":
    for src, r in zip(SOURCES, ingest_corpus(*sys.argv[1:2]), strict=True):
        print(src, r)
