"""Retrievers. Every one is scoped to a single user; week 2 adds BM25 / hybrid / rerank variants."""

from langchain_core.retrievers import BaseRetriever

from app.ingest.embed import get_embeddings
from app.rag.store import get_vector_store


def get_retriever(user_id: str, k: int = 5) -> BaseRetriever:
    """Vector-only baseline (E2). user_id is mandatory: never return another user's chunks."""
    if not user_id:
        raise ValueError("user_id is required for retrieval")
    vs = get_vector_store(get_embeddings())
    return vs.as_retriever(search_kwargs={"k": k, "filter": {"user_id": user_id}})


# name -> factory(user_id, k); evals pick a variant by name (E2 ablations)
RETRIEVERS = {"vector": get_retriever}
