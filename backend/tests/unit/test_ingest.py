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


def test_path_is_read_but_source_names_the_document(stores, monkeypatch):
    vs, rm = stores
    read = []
    monkeypatch.setattr(pipeline, "load", lambda p: read.append(p) or PAGES[:1])
    a = pipeline.ingest("cv.pdf", "u1", vs, rm, path="/tmp/1/upload.pdf")
    b = pipeline.ingest("cv.pdf", "u1", vs, rm, path="/tmp/2/upload.pdf")
    assert read == ["/tmp/1/upload.pdf", "/tmp/2/upload.pdf"]
    assert a["doc_id"] == b["doc_id"] and b["num_added"] == 0


@pytest.mark.parametrize("redis_url", ["", "disabled", "redis://localhost:6379/0"])
def test_embeddings_use_small_batches_and_work_without_redis(monkeypatch, redis_url):
    from app.core.config import Settings
    from app.ingest import embed

    s = Settings(redis_url=redis_url, embedding_model="huggingface:m")
    monkeypatch.setattr(embed, "get_settings", lambda: s)
    monkeypatch.setattr("app.core.ratelimit.get_settings", lambda: s)
    seen = {}
    fake = DeterministicFakeEmbedding(size=8)
    monkeypatch.setattr(embed, "init_embeddings", lambda m, **kw: seen.update(kw) or fake)
    model = embed._load.__wrapped__()
    assert seen == {"encode_kwargs": {"batch_size": 4}}
    assert (model is fake) == (not redis_url.startswith("redis://"))


def test_simultaneous_first_uploads_load_the_model_once(monkeypatch):
    import time
    from concurrent.futures import ThreadPoolExecutor

    from app.core.config import Settings
    from app.ingest import embed

    loads = []

    def slow_load(model, **kw):
        loads.append(model)
        time.sleep(0.05)
        return DeterministicFakeEmbedding(size=8)

    s = Settings(redis_url="")
    monkeypatch.setattr(embed, "get_settings", lambda: s)
    monkeypatch.setattr("app.core.ratelimit.get_settings", lambda: s)
    monkeypatch.setattr(embed, "init_embeddings", slow_load)
    embed._load.cache_clear()
    with ThreadPoolExecutor(4) as pool:
        models = list(pool.map(lambda _: embed.get_embeddings(), range(4)))
    embed._load.cache_clear()
    assert len(loads) == 1 and len({id(m) for m in models}) == 1


def test_same_source_for_two_users_is_stored_separately(stores):
    vs, rm = stores
    a = pipeline.ingest("a.pdf", "u1", vs, rm)
    b = pipeline.ingest("a.pdf", "u2", vs, rm)
    assert a["doc_id"] != b["doc_id"] and b["num_added"] == b["chunks"]


class TopicEmbedding:
    """Sentences mentioning 'cat' point one way, everything else the other."""

    def embed_documents(self, texts):
        return [[1.0, 0.0] if "cat" in t else [0.0, 1.0] for t in texts]


def test_semantic_split_cuts_at_topic_change_and_page_break_and_caps_size():
    from app.ingest.splitters import semantic_split

    pages = [
        Document(
            page_content="A cat sat. The cat purred. Rain fell. Rain stopped.", metadata={"page": 0}
        ),
        Document(page_content="Rain again. " + "Long rain sentence. " * 80, metadata={"page": 1}),
    ]
    out = semantic_split(pages, TopicEmbedding(), percentile=50, max_size=300)
    assert [d.page_content for d in out[:2]] == [
        "A cat sat. The cat purred.",
        "Rain fell. Rain stopped.",
    ]
    assert all(d.metadata["page"] == 1 for d in out[2:])  # page break always cuts
    assert all(len(d.page_content) <= 300 for d in out)


def test_split_by_rejects_unknown_chunking():
    from app.ingest.splitters import split_by

    with pytest.raises(ValueError):
        split_by(PAGES, "2000-0")


def test_ingest_uses_requested_chunking(stores):
    vs, rm = stores
    small = pipeline.ingest("doc.pdf", "u1", vs, rm, chunking="500-100")["chunks"]
    big = pipeline.ingest("doc.pdf", "u2", vs, rm)["chunks"]
    assert small > big


def test_loader_deep_link_becomes_chunk_source(stores, monkeypatch):
    vs, rm = stores
    linked = [Document(page_content="text " * 50, metadata={"link": "https://x/blob/HEAD/a.py"})]
    monkeypatch.setattr(pipeline, "load", lambda _src: linked)
    pipeline.ingest("https://github.com/o/r", "u1", vs, rm)
    (doc,) = vs.similarity_search("text", k=1)
    assert doc.metadata["source"] == "https://x/blob/HEAD/a.py"
