"""Ingestion: load -> clean -> split -> tag metadata -> embed (cached) -> upsert (de-duplicated)."""

import hashlib

from langchain_core.indexing import RecordManager, index
from langchain_core.vectorstores import VectorStore

from app.ingest.loaders import load
from app.ingest.splitters import split_by


def _hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def ingest(
    source: str,
    user_id: str,
    vector_store: VectorStore | None = None,
    record_manager: RecordManager | None = None,
    chunking: str = "1000-150",
    path: str | None = None,
) -> dict:
    """Ingest one source for one user. Re-ingesting unchanged content adds nothing.

    ``path`` is where to read it from, if not ``source`` itself (uploads use a temporary file).

    Returns {doc_id, chunks, num_added, num_updated, num_skipped, num_deleted}.
    """
    if vector_store is None or record_manager is None:
        from app.ingest.embed import get_embeddings
        from app.rag.store import get_record_manager, get_vector_store

        vector_store = vector_store or get_vector_store(get_embeddings())
        record_manager = record_manager or get_record_manager()

    doc_id = _hash(f"{user_id}:{source}")  # per user, so two users' copies never collide
    chunks = split_by(load(path or source), chunking)
    for i, c in enumerate(chunks):
        page = c.metadata.get("page")
        c.metadata = {
            "user_id": user_id,
            "doc_id": doc_id,
            "chunk_id": f"{doc_id}_c{i}",
            "source": c.metadata.get("link") or source,  # deep link from the loader, if any
            "page": page + 1 if isinstance(page, int) else None,  # PyPDF pages are 0-based
            "chunk_index": i,
            "content_hash": _hash(c.page_content),
        }
    # incremental + doc_id: an edited doc replaces only its own old chunks.
    result = index(
        chunks,
        record_manager,
        vector_store,
        cleanup="incremental",
        source_id_key="doc_id",
        key_encoder="sha256",
    )
    return {"doc_id": doc_id, "chunks": len(chunks), **result}
