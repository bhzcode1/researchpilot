from types import SimpleNamespace

import httpx
import pytest
from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

import app.tools.doc_search as doc_search
import app.tools.python_sandbox as sandbox
from app.core.schemas import UserContext
from app.tools import TOOLS, calculator, draft_email, run_python, search_documents, web_search

DOC = Document(
    page_content="LoRA freezes weights.", metadata={"chunk_id": "d1_c3", "source": "lora.pdf"}
)


def test_tool_names_match_spec():
    names = [t.name for t in TOOLS]
    assert names == ["search_documents", "web_search", "calculator", "run_python", "draft_email"]


def test_search_documents_uses_context_user_id_not_model_args(monkeypatch):
    seen = []
    monkeypatch.setattr(
        doc_search,
        "get_hybrid_retriever",
        lambda uid, k: seen.append(uid) or RunnableLambda(lambda q: [DOC]),
    )
    runtime = SimpleNamespace(context=UserContext(user_id="u1"))
    text, docs = search_documents.func("lora", runtime=runtime)
    assert seen == ["u1"] and docs == [DOC]
    assert 'chunk_id="d1_c3"' in text
    # the model must not be able to pass a user_id or runtime
    props = search_documents.tool_call_schema.model_json_schema()["properties"]
    assert set(props) == {"query"}


def test_web_search_without_key_degrades(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    assert "unavailable" in web_search.invoke({"query": "x"})


def test_web_search_formats_results(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "k")
    resp = httpx.Response(
        200,
        json={"results": [{"url": "https://a.io", "title": "A", "content": "hi"}]},
        request=httpx.Request("POST", "https://api.tavily.com/search"),
    )
    monkeypatch.setattr(httpx, "post", lambda *a, **kw: resp)
    out = web_search.invoke({"query": "x"})
    assert '<web_result url="https://a.io" title="A">' in out and "hi" in out


@pytest.mark.parametrize(
    "expr,want",
    [("(12.5 - 3) / 4", "2.375"), ("2**10", "1024"), ("-sqrt(16) + pi*0", "-4.0"), ("7 // 2", "3")],
)
def test_calculator(expr, want):
    assert calculator.invoke({"expression": expr}) == want


@pytest.mark.parametrize(
    "expr", ["__import__('os')", "9**9**9", "open('x')", "1/0", "(1).__class__", "sqrt(x=4)"]
)
def test_calculator_rejects_unsafe_or_bad(expr):
    assert calculator.invoke({"expression": expr}).startswith("error")


def test_run_python_returns_stdout_and_stderr():
    assert run_python.invoke({"code": "print(6*7)"}).strip() == "42"
    assert "ZeroDivisionError" in run_python.invoke({"code": "1/0"})


def test_run_python_times_out(monkeypatch):
    monkeypatch.setattr(sandbox, "TIMEOUT_S", 1)
    assert "timed out" in run_python.invoke({"code": "while True: pass"})


def test_draft_email_only_drafts():
    out = draft_email.invoke({"to": "a@b.c", "subject": "Hi", "body": "Text"})
    assert out.startswith("DRAFT (not sent)") and "Subject: Hi" in out
