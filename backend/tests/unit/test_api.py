import json
import os

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langchain_core.output_parsers import PydanticOutputParser
from test_graph import router
from test_researcher import REPORT, SETTINGS, FakeModel, FakeRedis, call

from app.api import health as health_checks
from app.core.auth import new_user_id, sign_token
from app.core.config import get_settings
from app.core.schemas import Route
from app.graph.build import build_graph
from app.main import app, get_graph

client = TestClient(app)


def _auth(user_id: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {sign_token(user_id)}"}


USER = new_user_id()
AUTH = _auth(USER)
IDS = {"thread_id": "t1"}


@pytest.fixture(autouse=True)
def allow_all(monkeypatch):
    monkeypatch.setattr("app.main.ratelimit.allow", lambda *a, **k: True)


def events(resp) -> list[tuple[str, dict]]:
    assert resp.status_code == 200, resp.text
    out = []
    for block in resp.text.strip().split("\n\n"):
        event, data = block.split("\n")
        out.append((event.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return out


def use(routes, *msgs):
    # disable_streaming: the fake model's streaming path drops tool calls
    model = FakeModel(messages=iter(msgs), disable_streaming=True)
    g = build_graph(model, router(*routes)[0], settings=SETTINGS, redis_client=FakeRedis())
    app.dependency_overrides[get_graph] = lambda: g


def test_chat_streams_steps_then_report():
    use(["writer"], call("Report", {**REPORT, "findings": []}, 1))
    ev = events(client.post("/chat", json={**IDS, "message": "hi"}, headers=AUTH))
    names = [e for e, _ in ev]
    assert names[0] == "run" and names[-1] == "done"
    assert ev[0][1]["thread_id"] == "t1"
    assert "token" in names
    assert ("step", {"node": "supervisor", "next": "writer"}) in ev
    assert ev[-1][1]["report"]["summary"] == REPORT["summary"]


def test_routing_decision_is_not_streamed_as_text():
    """The supervisor's structured output is internal: clients get a step event for it."""
    report = call("Report", {**REPORT, "findings": []}, 1)
    small = FakeModel(messages=iter([AIMessage('{"next": "writer", "reason": "Just a greeting"}')]))
    g = build_graph(
        FakeModel(messages=iter([report]), disable_streaming=True),
        small | PydanticOutputParser(pydantic_object=Route),
        settings=SETTINGS,
        redis_client=FakeRedis(),
    )
    app.dependency_overrides[get_graph] = lambda: g
    ev = events(client.post("/chat", json={**IDS, "message": "hi"}, headers=AUTH))
    assert ("step", {"node": "supervisor", "next": "writer"}) in ev
    assert "".join(d["text"] for e, d in ev if e == "token") == REPORT["summary"]


def test_approval_pauses_then_resumes_and_is_scoped_to_the_user():
    use(
        ["analyst", "writer"],
        call("run_python", {"code": "print(1)"}, 1),
        AIMessage("Not approved."),
        call("Report", {**REPORT, "findings": []}, 2),
    )
    ev = events(client.post("/chat", json={**IDS, "message": "simulate"}, headers=AUTH))
    assert ev[-1][0] == "approval"
    assert ev[-1][1]["actions"][0]["name"] == "run_python"
    # another user's token cannot touch this thread, even with the same thread_id label
    other = client.post(
        "/approve", json={**IDS, "decisions": ["reject"]}, headers=_auth(new_user_id())
    )
    assert other.status_code == 409
    bad = client.post("/approve", json={**IDS, "decisions": ["reject", "reject"]}, headers=AUTH)
    assert bad.status_code == 422  # one decision per action
    ev = events(client.post("/approve", json={**IDS, "decisions": ["reject"]}, headers=AUTH))
    assert ev[-1][0] == "done" and ev[-1][1]["report"] is not None
    again = client.post("/approve", json={**IDS, "decisions": ["approve"]}, headers=AUTH)
    assert again.status_code == 409  # nothing pending anymore


def test_auth_required_and_token_must_be_valid():
    assert client.post("/chat", json={**IDS, "message": "hi"}).status_code == 401
    assert client.get("/documents").status_code == 401
    assert client.post("/ingest", data={"url": "https://example.com"}).status_code == 401
    bad = {"Authorization": "Bearer not.a.token"}
    assert client.post("/chat", json={**IDS, "message": "hi"}, headers=bad).status_code == 401
    tampered = _auth(USER)
    tampered["Authorization"] += "x"
    assert client.get("/documents", headers=tampered).status_code == 401


def test_session_endpoint_mints_signed_token_and_is_rate_limited(monkeypatch):
    fresh = client.post("/auth/session")
    assert fresh.status_code == 200
    data = fresh.json()
    assert data["user_id"].startswith("web-") and data["token"]
    # the minted token authenticates a chat request
    use(["writer"], call("Report", {**REPORT, "findings": []}, 1))
    ok = client.post(
        "/chat",
        json={**IDS, "message": "hi"},
        headers={"Authorization": f"Bearer {data['token']}"},
    )
    assert ok.status_code == 200
    monkeypatch.setattr("app.main.ratelimit.allow", lambda *a, **k: False)
    limited = client.post("/auth/session")
    assert limited.status_code == 429 and limited.headers["Retry-After"] == "60"


def test_input_validation():
    assert (
        client.post(
            "/chat", json={**IDS, "thread_id": "../x", "message": "hi"}, headers=AUTH
        ).status_code
        == 422
    )
    fb = {"run_id": "00000000-0000-0000-0000-000000000000", "score": 2}
    assert client.post("/feedback", json=fb).status_code == 401
    assert client.post("/feedback", json=fb, headers=AUTH).status_code == 422
    assert client.post("/ingest", data={}, headers=AUTH).status_code == 422
    for path in ("C:/secrets/notes.md", "/etc/app/key.txt", "file:///etc/passwd.pdf"):
        r = client.post("/ingest", data={"url": path}, headers=AUTH)
        assert r.status_code == 422 and "http" in r.text  # server files stay unreadable
    pdf = {"file": ("a.txt", b"x", "text/plain")}
    assert client.post("/ingest", data={}, files=pdf, headers=AUTH).status_code == 415


def test_health_ok_and_degraded(monkeypatch):
    for name in ("check_database", "check_redis", "check_llm"):
        monkeypatch.setattr(health_checks, name, lambda: True)
    r = client.get("/health")
    assert r.status_code == 200 and r.json() == {
        "status": "ok",
        "checks": {"database": True, "redis": True, "llm": True},
    }
    monkeypatch.setattr(health_checks, "check_llm", lambda: False)
    r = client.get("/health")
    assert r.status_code == 503 and r.json()["status"] == "degraded"
    assert r.json()["checks"]["llm"] is False


def test_delete_document_is_scoped_to_the_authenticated_user(monkeypatch):
    from types import SimpleNamespace

    import sqlalchemy as sa

    from app.rag import store

    engine = sa.create_engine(
        "sqlite://", poolclass=sa.pool.StaticPool, connect_args={"check_same_thread": False}
    )
    with engine.begin() as conn:
        conn.execute(sa.text("CREATE TABLE chunks (langchain_id TEXT, user_id TEXT, doc_id TEXT)"))
        for key, uid, did in (("k1", USER, "d1"), ("k2", USER, "d2"), ("k3", "other", "d1")):
            conn.execute(
                sa.text("INSERT INTO chunks VALUES (:k, :u, :d)"),
                {"k": key, "u": uid, "d": did},
            )
    deleted: list[str] = []
    monkeypatch.setattr(store, "sql_engine", lambda: engine)
    monkeypatch.setattr(
        store,
        "get_record_manager",
        lambda: SimpleNamespace(delete_keys=lambda keys: deleted.extend(keys)),
    )

    assert client.delete("/documents/d1").status_code == 401
    assert client.delete("/documents/bad!id", headers=AUTH).status_code == 422
    r = client.delete("/documents/d1", headers=AUTH)
    assert r.status_code == 204 and deleted == ["k1"]
    with engine.connect() as conn:
        rows = conn.execute(
            sa.text("SELECT langchain_id, user_id, doc_id FROM chunks ORDER BY langchain_id")
        ).all()
    assert rows == [("k2", USER, "d2"), ("k3", "other", "d1")]
    assert client.delete("/documents/d1", headers=AUTH).status_code == 404


@pytest.mark.parametrize("fails", [False, True])
def test_uploads_use_their_own_file_which_is_removed(monkeypatch, fails):
    seen = []

    def ingest(source, user_id, path):
        seen.append((source, path, open(path, "rb").read()))
        if fails:
            raise ValueError("unreadable")
        return {"doc_id": "d1", "chunks": 1}

    monkeypatch.setattr("app.ingest.pipeline.ingest", ingest)
    files = {"file": ("my cv.pdf", b"%PDF private", "application/pdf")}
    for _ in range(2):
        r = client.post("/ingest", files=files, headers=AUTH)
        assert r.status_code == (422 if fails else 200)
    (source_a, path_a, body), (source_b, path_b, _) = seen
    assert body == b"%PDF private"
    assert source_a == source_b  # same document...
    assert path_a != path_b  # ...but simultaneous uploads can't touch each other's file
    assert not os.path.exists(path_a) and not os.path.exists(path_b)


def test_session_limit_uses_the_visitor_ip_only_from_the_configured_header(monkeypatch):
    seen = []
    monkeypatch.setattr("app.main.ratelimit.allow", lambda scope, who, *a: seen.append(who) or True)
    headers = {"X-Real-IP": "203.0.113.9"}
    client.post("/auth/session", headers=headers)
    monkeypatch.setattr(get_settings(), "client_ip_header", "X-Real-IP")
    client.post("/auth/session", headers=headers)
    assert seen == ["testclient", "203.0.113.9"]
