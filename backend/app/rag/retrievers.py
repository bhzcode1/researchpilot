"""Retrievers (E2 variants). Every one is scoped to a single user."""

from functools import lru_cache, partial

import sqlalchemy as sa
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_core.vectorstores import InMemoryVectorStore
from pydantic import BaseModel, Field

from app.core.prompts import MULTI_QUERY_PROMPT
from app.ingest.embed import get_embeddings
from app.ingest.splitters import split
from app.rag.store import TABLE, get_vector_store, sql_engine
from app.rag.text import split_words

# Chunks the model sees per search. 8 finds one more golden-v3 dev answer than 5 (hit 0.86 vs
# 0.82, recall 0.84 vs 0.79, n=28); 10 and 12 find no more and cost more tokens.
CONTEXT_K = 8


def _require(user_id: str) -> None:
    if not user_id:
        raise ValueError("user_id is required for retrieval")


def get_retriever(user_id: str, k: int = 5) -> BaseRetriever:
    """Vector-only baseline. user_id is mandatory: never return another user's chunks."""
    _require(user_id)
    vs = get_vector_store(get_embeddings())
    return vs.as_retriever(search_kwargs={"k": k, "filter": {"user_id": user_id}})


def tokenize(text: str) -> list[str]:
    # split on "_" too: "warmup_steps" must match "warmup" (+0.03 hit@5 on golden-v3 dev).
    # Snowball stemming was tried and lost (-0.06 MRR), so words stay unstemmed.
    return split_words(text.lower())


def load_user_chunks(user_id: str) -> list[Document]:
    _require(user_id)
    with sql_engine().connect() as conn:
        rows = conn.execute(
            sa.text(f"SELECT content, langchain_metadata FROM {TABLE} WHERE user_id = :u"),
            {"u": user_id},
        ).all()
    return [Document(page_content=c, metadata=m) for c, m in rows]


def get_bm25_retriever(user_id: str, k: int = 5, docs: list[Document] | None = None) -> Runnable:
    """Lexical BM25 over the user's chunks only.

    shortcut: in-memory index built from all the user's chunks, stale after new ingests;
    move to Postgres full-text / pg_search when per-user corpora get large.
    """
    docs = load_user_chunks(user_id) if docs is None else docs
    if not docs:  # rank_bm25 can't index an empty corpus
        return RunnableLambda(lambda _q: [])
    return BM25Retriever.from_documents(docs, k=k, preprocess_func=tokenize)


def get_hybrid_retriever(user_id: str, k: int = 5, fetch_k: int = 20) -> Runnable:
    """Vector + BM25 top-fetch_k each, fused with reciprocal rank fusion, truncated to k."""
    fused = EnsembleRetriever(
        retrievers=[get_retriever(user_id, k=fetch_k), get_bm25_retriever(user_id, k=fetch_k)],
        weights=[0.5, 0.5],
        id_key="chunk_id",
    )
    return fused | RunnableLambda(lambda docs: docs[:k])


RERANKERS = {
    "minilm": "cross-encoder/ms-marco-MiniLM-L6-v2",  # 22M params, fast on CPU
    "bge": "BAAI/bge-reranker-base",  # 278M params, stronger, slower
}


@lru_cache
def _cross_encoder(model: str):
    from sentence_transformers import CrossEncoder  # heavy import; only rerank variants pay it

    return CrossEncoder(model)


def rerank(query: str, docs: list[Document], k: int, model: str) -> list[Document]:
    if not docs:
        return []
    scores = _cross_encoder(model).predict([(query, d.page_content) for d in docs])
    ranked = sorted(zip(scores, range(len(docs)), docs, strict=True), reverse=True)
    return [d for _, _, d in ranked[:k]]


def get_rerank_retriever(
    user_id: str, k: int = 5, fetch_k: int = 20, reranker: str = "minilm"
) -> Runnable:
    """Hybrid top-fetch_k re-scored by a cross-encoder (query and chunk read together), top-k."""
    hybrid = get_hybrid_retriever(user_id, k=fetch_k, fetch_k=fetch_k)
    model = RERANKERS[reranker]
    return RunnableLambda(lambda q: rerank(q, hybrid.invoke(q), k, model))


def rrf(doc_lists: list[list[Document]], k: int, c: int = 60) -> list[Document]:
    """Reciprocal rank fusion keyed by chunk_id; first-seen Document wins.

    A chunk_id counts once per list (its best rank): parent-doc children share their parent's
    id, and summing siblings would favour parents with many weakly relevant children.
    """
    scores: dict[str, float] = {}
    first: dict[str, Document] = {}
    for docs in doc_lists:
        seen: set[str] = set()
        for rank, d in enumerate(docs, 1):
            cid = d.metadata["chunk_id"]
            if cid in seen:
                continue
            seen.add(cid)
            scores[cid] = scores.get(cid, 0.0) + 1 / (c + rank)
            first.setdefault(cid, d)
    return [first[cid] for cid in sorted(scores, key=scores.get, reverse=True)[:k]]


class Rephrasings(BaseModel):
    queries: list[str] = Field(description="alternative search queries for the question")


def get_multi_query_retriever(
    user_id: str, k: int = 5, n: int = 3, fetch_k: int = 20, llm=None
) -> Runnable:
    """Small LLM writes n rephrasings; hybrid runs on the original + each; fused by RRF."""
    hybrid = get_hybrid_retriever(user_id, k=fetch_k, fetch_k=fetch_k)
    if llm is None:
        from app.core.llm import get_llm

        llm = get_llm("small")
    rephrase = MULTI_QUERY_PROMPT.partial(n=n) | llm.with_structured_output(Rephrasings)

    def run(q: str) -> list[Document]:
        try:
            extra = rephrase.invoke({"question": q}).queries[:n]
        except Exception:  # rate limit / bad output: degrade to plain hybrid
            extra = []
        return rrf(hybrid.batch([q, *extra]), k)

    return RunnableLambda(run)


def get_parent_doc_retriever(
    user_id: str, k: int = 5, child_size: int = 300, child_overlap: int = 50, fetch_k: int = 60
) -> Runnable:
    """Hybrid search over small child chunks, return their parent chunks (the stored ones).

    shortcut: child index is built in memory per retriever (embeddings come from the Redis cache
    after the first build); store children in pgvector if this variant ships.
    """
    _require(user_id)
    parents = load_user_chunks(user_id)
    if not parents:
        return RunnableLambda(lambda _q: [])
    by_id = {p.metadata["chunk_id"]: p for p in parents}
    children = split(parents, chunk_size=child_size, chunk_overlap=child_overlap)
    vs = InMemoryVectorStore(get_embeddings())
    vs.add_documents(children)
    searchers = [
        vs.as_retriever(search_kwargs={"k": fetch_k}),
        get_bm25_retriever(user_id, k=fetch_k, docs=children),
    ]

    def run(q: str) -> list[Document]:
        return [by_id[d.metadata["chunk_id"]] for d in rrf([s.invoke(q) for s in searchers], k)]

    return RunnableLambda(run)


# name -> factory(user_id, k); evals pick a variant by name (E2 ablations)
RETRIEVERS = {
    "vector": get_retriever,
    "bm25": get_bm25_retriever,
    "hybrid": get_hybrid_retriever,
    "hybrid-rerank": get_rerank_retriever,
    "hybrid-rerank-bge": partial(get_rerank_retriever, reranker="bge"),
    "multi-query": get_multi_query_retriever,
    "parent-doc": get_parent_doc_retriever,
}
