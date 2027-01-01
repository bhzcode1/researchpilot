"""Relevance grading (before answering) and a code groundedness check on citations (after)."""

import re
import unicodedata

from langchain_core.documents import Document
from pydantic import BaseModel, Field

from app.core.prompts import GRADE_PROMPT
from app.core.schemas import Report
from app.rag.text import split_words

# Lowest share of a quote's word 3-grams that must appear in the cited chunk. Week 1 outputs:
# every honest citation scored >= 0.5 (PDF hyphenation, ligatures and "..." omissions cost a few
# 3-grams); an invented quote shares ~none.
MIN_QUOTE_SUPPORT = 0.5


class RelevantChunks(BaseModel):
    chunk_ids: list[str] = Field(description="ids of chunks that help answer the question")


def grade_docs(question: str, docs: list[Document], llm) -> list[Document]:
    """Keep the chunks a small LLM judges relevant, in retrieval order.

    Fails open (keeps every chunk) on a model error: a dropped good chunk becomes a false refusal.
    """
    if not docs:
        return []
    from app.rag.chain import format_docs

    try:
        graded = (GRADE_PROMPT | llm.with_structured_output(RelevantChunks)).invoke(
            {"question": question, "context": format_docs(docs)}
        )
    except Exception:
        return docs
    keep = set(graded.chunk_ids)
    return [d for d in docs if d.metadata["chunk_id"] in keep]


def _words(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text).lower()  # NFKC: "ﬁ" ligature -> "fi"
    text = re.sub(r"[-_]\s*", "", text)  # "pre- training" / "pre-training" / "BERT_LARGE"
    return split_words(text)


def quote_support(quote: str, chunk: str) -> float:
    """Share of the quote's word 3-grams found in the chunk (1.0 = verbatim up to formatting)."""
    q, c = _words(quote), _words(chunk)
    if len(q) < 3:
        return float(bool(q) and " ".join(q) in " ".join(c))
    grams = {tuple(c[i : i + 3]) for i in range(len(c) - 2)}
    qgrams = [tuple(q[i : i + 3]) for i in range(len(q) - 2)]
    return sum(g in grams for g in qgrams) / len(qgrams)


def drop_unsupported(report: Report, docs: list[Document]) -> Report:
    """Remove citations whose quote isn't in the cited chunk, then findings left uncited.

    If an answer loses every finding, it becomes an abstention.
    """
    text = {d.metadata["chunk_id"]: d.page_content for d in docs}
    for f in report.findings:
        f.citations = [
            c
            for c in f.citations
            if quote_support(c.quote, text.get(c.chunk_id, "")) >= MIN_QUOTE_SUPPORT
        ]
    had_findings = bool(report.findings)
    report.findings = [f for f in report.findings if f.citations]
    if report.answerable and had_findings and not report.findings:
        report.answerable = False
        report.confidence = 0.0
        report.summary = "The sources do not support an answer. " + report.summary
    return report
