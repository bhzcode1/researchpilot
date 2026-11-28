import pytest
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from app.core.schemas import Report
from app.rag.chain import build_rag_chain, format_docs
from app.rag.retrievers import get_retriever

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


def test_retriever_requires_user_id():
    with pytest.raises(ValueError):
        get_retriever("")
