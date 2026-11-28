"""Retrievers (E2 variants). Every one is scoped to a single user."""

import re

import sqlalchemy as sa
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable, RunnableLambda

from app.core.config import get_settings
from app.ingest.embed import get_embeddings
from app.rag.store import TABLE, get_vector_store


def _require(user_id: str) -> None:
    if not user_id:
        raise ValueError("user_id is required for retrieval")


def get_retriever(user_id: str, k: int = 5) -> BaseRetriever:
    """Vector-only baseline. user_id is mandatory: never return another user's chunks."""
    _require(user_id)
    vs = get_vector_store(get_embeddings())
    return vs.as_retriever(search_kwargs={"k": k, "filter": {"user_id": user_id}})


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def load_user_chunks(user_id: str) -> list[Document]:
    _require(user_id)
    with sa.create_engine(get_settings().database_url).connect() as conn:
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


# name -> factory(user_id, k); evals pick a variant by name (E2 ablations)
RETRIEVERS = {"vector": get_retriever, "bm25": get_bm25_retriever, "hybrid": get_hybrid_retriever}
