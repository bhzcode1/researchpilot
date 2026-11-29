"""RAG chain: retrieve -> format chunks with ids -> prompt -> structured, cited Report."""

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import Runnable, RunnableParallel, RunnablePassthrough

from app.core.prompts import RAG_PROMPT
from app.core.schemas import Report


def format_docs(docs: list[Document]) -> str:
    if not docs:
        return "(no sources found)"
    return "\n\n".join(
        f'<chunk chunk_id="{d.metadata["chunk_id"]}" source="{d.metadata["source"]}" '
        f'page="{d.metadata.get("page")}">\n{d.page_content}\n</chunk>'
        for d in docs
    )


def build_rag_chain(user_id: str, retriever: BaseRetriever | None = None, llm=None) -> Runnable:
    """question -> {"question", "docs", "report"}.

    Returns the retrieved docs alongside the Report so evals can score retrieval (hit@k),
    citation validity and groundedness against exactly what the model saw.
    """
    if retriever is None:
        from app.rag.retrievers import get_hybrid_retriever

        retriever = get_hybrid_retriever(user_id)  # E2 winner (golden-v1 dev)
    if llm is None:
        from app.core.llm import get_llm

        llm = get_llm("large")

    answer = (
        (lambda x: {"context": format_docs(x["docs"]), "question": x["question"]})
        | RAG_PROMPT
        | llm.with_structured_output(Report)
    )
    return (
        RunnableParallel(docs=retriever, question=RunnablePassthrough()).assign(report=answer)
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
