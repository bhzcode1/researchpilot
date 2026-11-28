import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.indexing import InMemoryRecordManager
from langchain_core.vectorstores import InMemoryVectorStore

from app.ingest import pipeline

PAGES = [
    Document(page_content=f"Page {p} about LFP batteries. " * 60, metadata={"page": p})
    for p in range(2)
]


@pytest.fixture
def stores(monkeypatch):
    monkeypatch.setattr(pipeline, "load", lambda _src: [d.model_copy(deep=True) for d in PAGES])
    rm = InMemoryRecordManager("test")
    rm.create_schema()
    return InMemoryVectorStore(DeterministicFakeEmbedding(size=8)), rm


def test_chunks_carry_required_metadata(stores):
    vs, rm = stores
    out = pipeline.ingest("a.pdf", "u1", vs, rm)
    assert out["num_added"] == out["chunks"] > 1
    meta = next(iter(vs.store.values()))["metadata"]
    assert set(meta) == {
        "user_id",
        "doc_id",
        "chunk_id",
        "source",
        "page",
        "chunk_index",
        "content_hash",
    }
    assert meta["chunk_id"] == f"{out['doc_id']}_c{meta['chunk_index']}"
    assert meta["page"] in (1, 2)  # 1-based


def test_reingest_same_source_adds_nothing(stores):
    vs, rm = stores
    first = pipeline.ingest("a.pdf", "u1", vs, rm)
    second = pipeline.ingest("a.pdf", "u1", vs, rm)
    assert second["num_added"] == 0 and second["num_skipped"] == first["chunks"]
    assert len(vs.store) == first["chunks"]


def test_same_source_for_two_users_is_stored_separately(stores):
    vs, rm = stores
    a = pipeline.ingest("a.pdf", "u1", vs, rm)
    b = pipeline.ingest("a.pdf", "u2", vs, rm)
    assert a["doc_id"] != b["doc_id"] and b["num_added"] == b["chunks"]
