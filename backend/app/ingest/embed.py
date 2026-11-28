"""Embedding model, cached in Redis so re-ingesting or re-running evals skips recomputation."""

from functools import lru_cache

from langchain.embeddings import init_embeddings
from langchain_classic.embeddings import CacheBackedEmbeddings
from langchain_community.storage import RedisStore
from langchain_core.embeddings import Embeddings

from app.core.config import get_settings


@lru_cache
def get_embeddings() -> Embeddings:
    s = get_settings()
    return CacheBackedEmbeddings.from_bytes_store(
        init_embeddings(s.embedding_model),
        RedisStore(redis_url=s.redis_url, namespace="emb"),
        namespace=s.embedding_model,  # switching models never reuses stale vectors
        query_embedding_cache=True,
        key_encoder="sha256",
    )
