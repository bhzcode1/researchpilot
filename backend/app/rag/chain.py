"""RAG chain: retrieve -> format chunks with ids -> prompt -> structured, cited Report."""

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable, RunnableLambda, RunnableParallel, RunnablePassthrough

from app.core.prompts import RAG_PROMPT
from app.core.schemas import Report
from app.rag.grading import drop_unsupported, grade_docs


def format_docs(docs: list[Document]) -> str:
    if not docs:
        return "(no sources found)"
    return "\n\n".join(
        f'<chunk chunk_id="{d.metadata["chunk_id"]}" source="{d.metadata["source"]}" '
        f'page="{d.metadata.get("page")}">\n{d.page_content}\n</chunk>'
        for d in docs
    )


ABSTAIN_SUMMARY = "The sources do not contain the answer."


def build_rag_chain(
    user_id: str,
    retriever: BaseRetriever | None = None,
    llm=None,
    grader_llm=None,
    grade: bool = False,  # E4: no refusal gain on golden-v2 dev, +11s p50; re-test in step 8
) -> Runnable:
    """question -> {"question", "retrieved", "docs", "report"}.

    retrieved: what the retriever returned (scored by retrieval evals). docs: what the model saw,
    after relevance grading. If grading leaves nothing, the chain abstains without calling the
    answer model. Citations whose quote isn't in the cited chunk are dropped afterwards.
    """
    if retriever is None:
        from app.rag.retrievers import CONTEXT_K, get_hybrid_retriever

        retriever = get_hybrid_retriever(user_id, k=CONTEXT_K)  # E2 winner (golden-v1 dev)
    if llm is None or (grade and grader_llm is None):
        from app.core.llm import get_llm

        llm = llm or get_llm("large")
        if grade:
            grader_llm = grader_llm or get_llm("small")

    answer = (
        (lambda x: {"context": format_docs(x["docs"]), "question": x["question"]})
        | RAG_PROMPT
        | llm.with_structured_output(Report)
    )

    def respond(x: dict, config) -> dict:
        docs = grade_docs(x["question"], x["retrieved"], grader_llm) if grade else x["retrieved"]
        if not docs:
            report = Report(
                title="No answer found",
                summary=ABSTAIN_SUMMARY,
                findings=[],
                answerable=False,
                confidence=0.0,
            )
        else:
            report = answer.invoke({"docs": docs, "question": x["question"]}, config)
            report = drop_unsupported(report, docs)
        return {**x, "docs": docs, "report": report}

    return (
        RunnableParallel(retrieved=retriever, question=RunnablePassthrough())
        | RunnableLambda(respond)
        | _fill_citation_metadata
    )


def _fill_citation_metadata(out: dict) -> dict:
    """Set source/page from the retrieved chunk each citation names; models often drop them.

    A chunk_id that wasn't retrieved is left as-is so citation-validity evals still catch it.
    """
    by_id = {d.metadata["chunk_id"]: d.metadata for d in out["docs"]}
    for finding in out["report"].findings:
        for c in finding.citations:
            if meta := by_id.get(c.chunk_id):
                c.source, c.page = meta["source"], meta.get("page")
    return out
