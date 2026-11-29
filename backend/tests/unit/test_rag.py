import pytest
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

import app.rag.retrievers as retrievers
from app.core.schemas import Report
from app.rag.chain import build_rag_chain, format_docs
from app.rag.retrievers import RETRIEVERS, get_bm25_retriever, rerank

DOCS = [
    Document(
        page_content="Multi-head attention runs several attention heads in parallel.",
        metadata={"chunk_id": "d1_c14", "source": "paper.pdf", "page": 5},
    )
]
REPORT = Report(title="t", summary="s", findings=[], answerable=True, confidence=0.9)


class FakeLLM:
    """Captures the prompt and returns a fixed Report (no network)."""

    def __init__(self):
        self.prompts = []

    def with_structured_output(self, schema):
        assert schema is Report
        return RunnableLambda(lambda p: self.prompts.append(p.to_string()) or REPORT)


def test_chain_returns_docs_and_report_and_shows_chunk_ids_to_model():
    llm = FakeLLM()
    chain = build_rag_chain("u1", retriever=RunnableLambda(lambda q: DOCS), llm=llm)
    out = chain.invoke("What is multi-head attention?")
    assert out["report"] == REPORT and out["docs"] == DOCS
    prompt = llm.prompts[0]
    assert 'chunk_id="d1_c14"' in prompt and 'page="5"' in prompt
    assert "Question: What is multi-head attention?" in prompt


def test_citation_source_and_page_come_from_retrieved_chunk():
    cited = Report.model_validate(
        {
            "title": "t",
            "summary": "s",
            "answerable": True,
            "confidence": 0.9,
            "findings": [
                {
                    "claim": "c",
                    "citations": [
                        {"source": "?", "chunk_id": "d1_c14", "quote": "q"},
                        {"source": "made-up", "chunk_id": "not_retrieved", "quote": "q"},
                    ],
                }
            ],
        }
    )
    llm = FakeLLM()
    llm.with_structured_output = lambda schema: RunnableLambda(lambda p: cited)
    out = build_rag_chain("u1", retriever=RunnableLambda(lambda q: DOCS), llm=llm).invoke("q")
    good, bad = out["report"].findings[0].citations
    assert (good.source, good.page) == ("paper.pdf", 5)
    assert (bad.source, bad.page) == ("made-up", None)  # left for citation-validity eval


def test_format_docs_marks_empty_context():
    assert format_docs([]) == "(no sources found)"


@pytest.mark.parametrize("name", sorted(RETRIEVERS))
def test_every_retriever_requires_user_id(name):
    with pytest.raises(ValueError):
        RETRIEVERS[name]("")


def test_bm25_ranks_exact_term_match_first_and_respects_k():
    docs = [
        Document(page_content=t, metadata={"chunk_id": f"c{i}"})
        for i, t in enumerate(
            [
                "LoRA freezes the pretrained weights.",
                "BERT uses BooksCorpus and Wikipedia.",
                "Attention heads run in parallel.",
                "Dropout is applied to residuals.",
            ]
        )
    ]
    got = get_bm25_retriever("u1", k=2, docs=docs).invoke("Which corpora? booksCorpus, wikipedia")
    assert [d.metadata["chunk_id"] for d in got][:1] == ["c1"] and len(got) == 2


def test_bm25_empty_corpus_returns_nothing():
    assert get_bm25_retriever("u1", docs=[]).invoke("anything") == []


def test_rerank_orders_by_cross_encoder_score_and_keeps_k(monkeypatch):
    class FakeCE:
        def predict(self, pairs):
            return [len(text) for _, text in pairs]  # longer chunk = more relevant

    monkeypatch.setattr(retrievers, "_cross_encoder", lambda model: FakeCE())
    docs = [Document(page_content="x" * n, metadata={"chunk_id": f"c{n}"}) for n in (1, 3, 2)]
    got = rerank("q", docs, k=2, model="any")
    assert [d.metadata["chunk_id"] for d in got] == ["c3", "c2"]
    assert rerank("q", [], k=2, model="any") == []


def _docs(*ids):
    return [Document(page_content=i, metadata={"chunk_id": i}) for i in ids]


def test_rrf_rewards_docs_ranked_high_in_several_lists():
    fused = retrievers.rrf([_docs("a", "b", "c"), _docs("b", "d"), _docs("b", "a")], k=2)
    assert [d.metadata["chunk_id"] for d in fused] == ["b", "a"]


def test_multi_query_searches_original_plus_rephrasings(monkeypatch):
    seen = []
    fake_hybrid = RunnableLambda(lambda q: seen.append(q) or _docs(q))
    monkeypatch.setattr(retrievers, "get_hybrid_retriever", lambda *a, **kw: fake_hybrid)

    class FakeLLM:
        def with_structured_output(self, schema):
            return RunnableLambda(lambda _p: schema(queries=["r1", "r2", "r3", "r4"]))

    got = retrievers.get_multi_query_retriever("u1", k=10, n=3, llm=FakeLLM()).invoke("q")
    assert sorted(seen) == ["q", "r1", "r2", "r3"]  # extra rephrasings are dropped
    assert {d.metadata["chunk_id"] for d in got} == {"q", "r1", "r2", "r3"}


def test_rrf_counts_a_chunk_id_once_per_list():
    # once per list: B (ranks 2, 1) beats A (ranks 1, 3). Summing A's repeats would flip it.
    fused = retrievers.rrf([_docs("A", "B", "A", "A", "A"), _docs("B", "C", "A")], k=2)
    assert [d.metadata["chunk_id"] for d in fused] == ["B", "A"]


def test_multi_query_falls_back_to_original_question_when_llm_fails(monkeypatch):
    seen = []
    fake_hybrid = RunnableLambda(lambda q: seen.append(q) or _docs(q))
    monkeypatch.setattr(retrievers, "get_hybrid_retriever", lambda *a, **kw: fake_hybrid)

    def boom(_p):
        raise RuntimeError("429 rate limit")

    class FailingLLM:
        def with_structured_output(self, schema):
            return RunnableLambda(boom)

    got = retrievers.get_multi_query_retriever("u1", llm=FailingLLM()).invoke("q")
    assert seen == ["q"] and [d.metadata["chunk_id"] for d in got] == ["q"]
