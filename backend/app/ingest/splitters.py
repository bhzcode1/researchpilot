"""Chunking (E1). 1000/150 is the baseline; "500-100" and "semantic" are the variants."""

import re

import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter

CHUNKINGS = ("1000-150", "500-100", "semantic")
SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def split(docs: list[Document], chunk_size: int = 1000, chunk_overlap: int = 150) -> list[Document]:
    """Recursive split; docs with metadata["code_language"] split on that language's syntax first
    (classes, functions, headings) so chunks don't start mid-definition."""
    splitters: dict[str | None, RecursiveCharacterTextSplitter] = {}
    out = []
    for d in docs:
        lang = d.metadata.get("code_language")
        if lang not in splitters:
            splitters[lang] = (
                RecursiveCharacterTextSplitter.from_language(
                    Language(lang), chunk_size=chunk_size, chunk_overlap=chunk_overlap
                )
                if lang
                else RecursiveCharacterTextSplitter(
                    chunk_size=chunk_size, chunk_overlap=chunk_overlap
                )
            )
        out.extend(splitters[lang].split_documents([d]))
    return out


def split_by(docs: list[Document], chunking: str = "1000-150") -> list[Document]:
    if chunking == "semantic":  # sentence embeddings mean nothing for code: split it by syntax
        code = [d for d in docs if d.metadata.get("code_language")]
        return semantic_split([d for d in docs if not d.metadata.get("code_language")]) + split(
            code
        )
    if chunking not in CHUNKINGS:
        raise ValueError(f"unknown chunking {chunking!r}; expected one of {CHUNKINGS}")
    size, overlap = map(int, chunking.split("-"))
    return split(docs, size, overlap)


def semantic_split(
    docs: list[Document],
    embeddings: Embeddings | None = None,
    percentile: float = 95,
    max_size: int = 1000,
) -> list[Document]:
    """Cut between sentences whose embeddings are least alike (top 5% distance over all docs).

    Pieces over max_size fall back to the recursive splitter, so no chunk is bigger than the
    1000/150 baseline's.
    """
    if embeddings is None:
        from app.ingest.embed import get_embeddings

        embeddings = get_embeddings()
    sents = [[s for s in SENTENCE_END.split(d.page_content) if s.strip()] for d in docs]
    flat = [s for ss in sents for s in ss]
    if not flat:
        return []
    vecs = np.array(embeddings.embed_documents(flat))
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True)
    out, i = [], 0
    dists_all = 1 - (vecs[:-1] * vecs[1:]).sum(axis=1)
    cut = np.percentile(dists_all, percentile) if len(dists_all) else 1.0
    for doc, ss in zip(docs, sents, strict=True):
        pieces, cur = [], []
        for j, s in enumerate(ss):
            if cur and dists_all[i + j - 1] > cut:
                pieces.append(" ".join(cur))
                cur = []
            cur.append(s)
        if cur:
            pieces.append(" ".join(cur))
        i += len(ss)
        for p in pieces:
            piece = Document(page_content=p, metadata=dict(doc.metadata))
            out.extend(split([piece], max_size, 150) if len(p) > max_size else [piece])
    return out
