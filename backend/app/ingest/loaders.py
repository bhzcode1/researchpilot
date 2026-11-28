"""Turn a source (local path or URL) into LangChain Documents."""

import os
import re

os.environ.setdefault("USER_AGENT", "researchpilot/0.1")  # WebBaseLoader warns without one

from langchain_community.document_loaders import PyPDFLoader, WebBaseLoader  # noqa: E402
from langchain_core.documents import Document  # noqa: E402


def load(source: str) -> list[Document]:
    """Load a PDF (path or URL ending in .pdf) or a web page, with whitespace cleaned."""
    if source.lower().endswith(".pdf"):
        docs = PyPDFLoader(source).load()
    elif source.startswith(("http://", "https://")):
        docs = WebBaseLoader(source).load()
    else:
        raise ValueError(f"Unsupported source (expected .pdf or http(s) URL): {source}")
    for d in docs:
        d.page_content = re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t]+", " ", d.page_content)).strip()
    return [d for d in docs if d.page_content]
