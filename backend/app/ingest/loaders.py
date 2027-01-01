"""Turn a source (local path or URL) into LangChain Documents.

Loaders may set metadata["link"]: a deep link (file on GitHub, timestamp in a video) that the
pipeline stores as the chunk's citation source instead of the source the user gave.
"""

import io
import os
import re
import tempfile
import zipfile
from collections.abc import Mapping
from email.message import Message
from pathlib import Path, PurePosixPath

from bs4 import BeautifulSoup
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import Language

from app.ingest.safe_http import public_session

HEADERS = {"User-Agent": os.environ.get("USER_AGENT", "researchpilot/0.1")}

GITHUB = re.compile(r"^https://github\.com/([\w.-]+)/([\w.-]+?)(?:\.git)?(?:/tree/([^/?#]+))?/?$")
YOUTUBE = re.compile(
    r"^https://(?:www\.|m\.)?(?:youtube\.com/(?:watch\?v=|shorts/)|youtu\.be/)([\w-]{11})"
)

CODE_LANGUAGES = {
    ".py": Language.PYTHON, ".js": Language.JS, ".jsx": Language.JS, ".ts": Language.TS,
    ".tsx": Language.TS, ".java": Language.JAVA, ".go": Language.GO, ".rs": Language.RUST,
    ".c": Language.C, ".h": Language.C, ".cpp": Language.CPP, ".cc": Language.CPP,
    ".hpp": Language.CPP, ".cs": Language.CSHARP, ".rb": Language.RUBY, ".php": Language.PHP,
    ".kt": Language.KOTLIN, ".scala": Language.SCALA, ".swift": Language.SWIFT,
    ".md": Language.MARKDOWN, ".rst": Language.RST, ".html": Language.HTML,
}  # fmt: skip
PLAIN_TEXT = {".txt", ".toml", ".yaml", ".yml", ".cfg", ".ini"}
SKIP_DIRS = {"node_modules", "vendor", "third_party", "dist", "build", "__pycache__"}
MAX_DOWNLOAD_BYTES = 50_000_000  # one PDF, web page or repo archive
MAX_FILE_BYTES = 200_000  # bigger files are usually generated or minified
MAX_FILES = 2000
TRANSCRIPT_WINDOW = 1000  # max chars per Document (= chunk size, so windows stay whole)


def load(source: str) -> list[Document]:
    """Load a GitHub repo, YouTube transcript, PDF (path or URL), web page or local .md/.txt."""
    if m := GITHUB.match(source):
        return load_github(*m.groups())
    if m := YOUTUBE.match(source):
        return load_youtube(m.group(1))
    if source.lower().startswith(("http://", "https://")):
        docs = _load_url(source)
    elif source.lower().endswith(".pdf"):
        docs = PyPDFLoader(source).load()
    elif source.lower().endswith((".md", ".txt")):  # local only: the API takes PDF uploads
        with open(source, encoding="utf-8") as f:
            docs = [Document(f.read(), metadata={"source": source})]
    else:
        raise ValueError(
            f"Unsupported source (expected .pdf, .md, .txt, http(s) URL, GitHub repo or YouTube): "
            f"{source}"
        )
    for d in docs:  # prose only: this would destroy code indentation
        d.page_content = re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t]+", " ", d.page_content)).strip()
    return [d for d in docs if d.page_content]


def _load_url(url: str) -> list[Document]:
    """A PDF or a web page. Routed by content type too: arxiv.org/pdf/2106.09685 is a PDF, and read
    as a web page its bytes went in as text and Postgres rejected the NULs."""
    body, headers = _get(url)
    mime = Message()
    mime["content-type"] = headers.get("content-type", "")
    if url.lower().endswith(".pdf") or mime.get_content_type() == "application/pdf":
        with tempfile.TemporaryDirectory() as tmp:  # PyPDFLoader reads paths
            path = Path(tmp) / "download.pdf"
            path.write_bytes(body)
            return PyPDFLoader(str(path)).load()
    soup = BeautifulSoup(body, "html.parser", from_encoding=mime.get_content_charset())
    return [Document(soup.get_text(), metadata={"source": url})]


def _get(url: str) -> tuple[bytes, Mapping[str, str]]:
    """Body and headers of a public URL."""
    with public_session() as s, s.get(url, stream=True, timeout=60, headers=HEADERS) as r:
        r.raise_for_status()
        body = io.BytesIO()
        for part in r.iter_content(1 << 20):
            body.write(part)
            if body.tell() > MAX_DOWNLOAD_BYTES:
                raise ValueError(f"{url} is larger than {MAX_DOWNLOAD_BYTES // 1_000_000} MB")
        return body.getvalue(), r.headers


def _download(url: str) -> bytes:
    return _get(url)[0]


def load_github(owner: str, repo: str, ref: str | None = None) -> list[Document]:
    """One Document per text/code file of a public repo, read from its zip archive in memory."""
    ref = ref or "HEAD"  # HEAD = default branch
    archive = zipfile.ZipFile(
        io.BytesIO(_download(f"https://github.com/{owner}/{repo}/archive/{ref}.zip"))
    )
    docs = []
    for info in archive.infolist():
        path = PurePosixPath(*PurePosixPath(info.filename).parts[1:])  # drop "<repo>-<ref>/"
        ext = path.suffix.lower()
        if (
            info.is_dir()
            or info.file_size > MAX_FILE_BYTES
            or (ext not in CODE_LANGUAGES and ext not in PLAIN_TEXT)
            or SKIP_DIRS & set(path.parts[:-1])
            or any(p.startswith(".") for p in path.parts)  # .github/, .gitignore: repo plumbing
        ):
            continue
        text = archive.read(info).decode("utf-8", errors="replace").strip()
        if not text:
            continue
        lang = CODE_LANGUAGES.get(ext)
        docs.append(
            Document(
                page_content=text,
                metadata={
                    "link": f"https://github.com/{owner}/{repo}/blob/{ref}/{path}",
                    "code_language": lang.value
                    if lang
                    else None,  # not "language": web pages use it for "en"
                },
            )
        )
        if len(docs) >= MAX_FILES:
            break
    if not docs:
        raise ValueError(f"No text or code files found in github.com/{owner}/{repo}")
    return docs


def load_youtube(video_id: str) -> list[Document]:
    """English transcript in ~TRANSCRIPT_WINDOW-char windows, each linking to its start time."""
    from youtube_transcript_api import YouTubeTranscriptApi

    try:
        snippets = YouTubeTranscriptApi().fetch(video_id)
    except Exception as e:  # disabled captions, no English track, private or removed video
        raise ValueError(f"No English transcript for YouTube video {video_id}: {e}") from e
    docs, text, start = [], "", None
    for s in snippets:
        piece = " " + s.text.replace("\n", " ")
        if text and len(text) + len(piece) > TRANSCRIPT_WINDOW:
            docs.append(_window(video_id, text, start))
            text, start = "", None
        start = int(s.start) if start is None else start
        text += piece
    if text.strip():
        docs.append(_window(video_id, text, start))
    return docs


def _window(video_id: str, text: str, start: int) -> Document:
    link = f"https://www.youtube.com/watch?v={video_id}&t={start}s"
    return Document(page_content=" ".join(text.split()), metadata={"link": link})
