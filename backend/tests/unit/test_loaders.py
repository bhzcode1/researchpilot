import io
import zipfile
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document

from app.ingest import loaders
from app.ingest.splitters import split

APP_PY = "import os\n\n\nclass Store:\n    def get(self, key):\n        return os.environ[key]\n"


def _zip(files: dict[str, str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, text in files.items():
            z.writestr(name, text)
    return buf.getvalue()


@pytest.mark.parametrize(
    ("url", "groups"),
    [
        ("https://github.com/o/r", ("o", "r", None)),
        ("https://github.com/o/r.git", ("o", "r", None)),
        ("https://github.com/o/my.repo/tree/dev/", ("o", "my.repo", "dev")),
    ],
)
def test_github_url_parsing(url, groups):
    assert loaders.GITHUB.match(url).groups() == groups


def test_github_file_urls_are_not_treated_as_repos():
    assert loaders.GITHUB.match("https://github.com/o/r/blob/main/a.py") is None


@pytest.mark.parametrize(
    "url",
    [
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "https://youtu.be/dQw4w9WgXcQ?si=x",
        "https://youtube.com/shorts/dQw4w9WgXcQ",
    ],
)
def test_youtube_url_parsing(url):
    assert loaders.YOUTUBE.match(url).group(1) == "dQw4w9WgXcQ"


def test_github_loads_code_and_text_files_and_skips_the_rest(monkeypatch):
    archive = _zip(
        {
            "r-main/app.py": APP_PY,
            "r-main/README.md": "# Title\n\nHello",
            "r-main/node_modules/lib.js": "x",
            "r-main/big.py": "x" * (loaders.MAX_FILE_BYTES + 1),
            "r-main/logo.png": "binary",
            "r-main/empty.txt": "  ",
            "r-main/.github/bug.md": "template",
        }
    )
    seen = []
    monkeypatch.setattr(loaders, "_download", lambda url: seen.append(url) or archive)
    docs = loaders.load("https://github.com/o/r/tree/main")
    assert seen == ["https://github.com/o/r/archive/main.zip"]
    by_link = {d.metadata["link"]: d for d in docs}
    assert set(by_link) == {
        "https://github.com/o/r/blob/main/app.py",
        "https://github.com/o/r/blob/main/README.md",
    }
    app = by_link["https://github.com/o/r/blob/main/app.py"]
    assert app.metadata["code_language"] == "python"
    assert app.page_content == APP_PY.strip()  # indentation kept, unlike PDF/web cleanup


def test_github_repo_without_text_files_is_an_error(monkeypatch):
    monkeypatch.setattr(loaders, "_download", lambda url: _zip({"r-HEAD/a.png": "x"}))
    with pytest.raises(ValueError):
        loaders.load("https://github.com/o/r")


def test_youtube_windows_link_to_their_start_time(monkeypatch):
    import youtube_transcript_api

    snippets = [SimpleNamespace(text="word " * 120, start=s) for s in (0.0, 30.5, 61.2, 90.0)]
    monkeypatch.setattr(
        youtube_transcript_api.YouTubeTranscriptApi, "fetch", lambda self, vid: snippets
    )
    docs = loaders.load("https://youtu.be/dQw4w9WgXcQ")
    links = [d.metadata["link"] for d in docs]
    assert links[0] == "https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=0s"
    assert all("&t=" in link for link in links) and len(docs) >= 2
    assert all(len(d.page_content) <= loaders.TRANSCRIPT_WINDOW for d in docs)  # stays 1 chunk
    assert "".join(d.page_content for d in docs).count("word") == 480  # nothing lost


def test_youtube_without_transcript_is_a_clear_error(monkeypatch):
    import youtube_transcript_api

    def no_captions(self, vid):
        raise RuntimeError("TranscriptsDisabled")

    monkeypatch.setattr(youtube_transcript_api.YouTubeTranscriptApi, "fetch", no_captions)
    with pytest.raises(ValueError, match="No English transcript"):
        loaders.load("https://www.youtube.com/watch?v=dQw4w9WgXcQ")


def test_code_is_split_at_definitions_not_mid_function():
    body = "\n".join(f"    x{i} = {i}" for i in range(8))
    src = "\n\n".join(f"def f{n}():\n{body}\n    return x0" for n in range(4))
    chunks = split([Document(page_content=src, metadata={"code_language": "python"})], 200, 0)
    assert len(chunks) > 1
    assert all(c.page_content.startswith("def ") for c in chunks)


def test_web_page_language_metadata_is_not_treated_as_code():
    # WebBaseLoader sets metadata["language"] = "en" from <html lang>; that used to crash split()
    doc = Document(page_content="Example text. " * 200, metadata={"language": "en"})
    assert len(split([doc], 1000, 150)) > 1


@pytest.mark.parametrize(
    ("url", "content_type"),
    [
        ("https://arxiv.org/pdf/2106.09685", "application/pdf"),
        ("https://example.com/a.pdf", "application/octet-stream"),
    ],
)
def test_pdf_urls_are_read_as_pdfs(monkeypatch, url, content_type):
    monkeypatch.setattr(loaders, "_get", lambda u: (b"%PDF", {"content-type": content_type}))
    read = []

    def pdf_loader(path):
        read.append(open(path, "rb").read())
        return SimpleNamespace(load=lambda: [Document("x")])

    monkeypatch.setattr(loaders, "PyPDFLoader", pdf_loader)
    assert loaders.load(url)[0].page_content == "x" and read == [b"%PDF"]


def test_web_pages_are_read_as_text_in_their_own_charset(monkeypatch):
    body = "<html><body><p>Caf\u00e9   menu</p></body></html>".encode("latin-1")
    headers = {"content-type": "text/html; charset=iso-8859-1"}
    monkeypatch.setattr(loaders, "_get", lambda u: (body, headers))
    assert loaders.load("https://example.com/")[0].page_content == "Caf\u00e9 menu"
