import json

from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from test_graph import router
from test_researcher import REPORT, SETTINGS, FakeModel, FakeRedis, call

from app.graph.build import build_graph
from app.main import app, get_graph

client = TestClient(app)
IDS = {"user_id": "u1", "thread_id": "t1"}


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
    ev = events(client.post("/chat", json={**IDS, "message": "hi"}))
    names = [e for e, _ in ev]
    assert names[0] == "run" and names[-1] == "done"
    assert "token" in names
    assert ("step", {"node": "supervisor", "next": "writer"}) in ev
    assert ev[-1][1]["report"]["summary"] == REPORT["summary"]


def test_approval_pauses_then_resumes():
    use(
        ["analyst", "writer"],
        call("run_python", {"code": "print(1)"}, 1),
        AIMessage("Not approved."),
        call("Report", {**REPORT, "findings": []}, 2),
    )
    ev = events(client.post("/chat", json={**IDS, "message": "simulate"}))
    assert ev[-1][0] == "approval"
    assert ev[-1][1]["actions"][0]["name"] == "run_python"
    bad = client.post("/approve", json={**IDS, "decisions": ["reject", "reject"]})
    assert bad.status_code == 422  # one decision per action
    ev = events(client.post("/approve", json={**IDS, "decisions": ["reject"]}))
    assert ev[-1][0] == "done" and ev[-1][1]["report"] is not None
    again = client.post("/approve", json={**IDS, "decisions": ["approve"]})
    assert again.status_code == 409  # nothing pending anymore


def test_input_validation():
    assert client.post("/chat", json={**IDS, "user_id": "../x", "message": "hi"}).status_code == 422
    fb = {"run_id": "00000000-0000-0000-0000-000000000000", "score": 2}
    assert client.post("/feedback", json=fb).status_code == 422
    assert client.post("/ingest", data={"user_id": "u1"}).status_code == 422
    for path in ("C:/secrets/notes.md", "/etc/app/key.txt", "file:///etc/passwd.pdf"):
        r = client.post("/ingest", data={"user_id": "u1", "url": path})
        assert r.status_code == 422 and "http" in r.text  # server files stay unreadable
    pdf = {"file": ("a.txt", b"x", "text/plain")}
    assert client.post("/ingest", data={"user_id": "u1"}, files=pdf).status_code == 415
