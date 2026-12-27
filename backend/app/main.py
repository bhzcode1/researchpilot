"""HTTP API for the Next.js frontend: chat and approvals stream over SSE, plus feedback and ingest.

cd backend && uv run uvicorn app.main:app --reload

SSE events of /chat and /approve, in order:
  run      {run_id, thread_id}        LangSmith trace id: send it back to /feedback
  step     {node, next}               a graph node finished (next: the supervisor's route)
  token    {node, text}               streamed model text
  approval {actions: [{name, args}]}  paused: answer with /approve, one decision per action
  done     {report, message}          report is a Report dict, or null with a plain message
  error    {detail}
"""

import json
import re
import tempfile
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID, uuid4

from fastapi import Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from langchain_core.messages import AIMessage, AIMessageChunk
from langgraph.types import Command
from pydantic import BaseModel, Field

from app.api.feedback import submit_feedback
from app.core.config import get_settings
from app.core.schemas import UserContext
from app.graph.build import new_turn

MAX_PDF_MB = 20
UPLOADS = Path(tempfile.gettempdir()) / "researchpilot-uploads"

app = FastAPI(title="ResearchPilot")
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


@lru_cache
def get_graph():
    # one graph for all requests; threads and pending approvals live in Postgres
    from app.graph.build import build_graph
    from app.graph.memory import get_checkpointer, get_store

    return build_graph(checkpointer=get_checkpointer(), store=get_store())


Graph = Annotated[object, Depends(get_graph)]

# shortcut: no auth, the client names its user_id and thread_id (like the Streamlit UI's session
# ids), so anyone who knows another user's ids can read their documents/thread. Add auth before
# a public launch.
UserId = Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[\w-]+$")]


class ChatIn(BaseModel):
    user_id: UserId
    thread_id: UserId
    message: str = Field(min_length=1, max_length=4000)


class ApproveIn(BaseModel):
    user_id: UserId
    thread_id: UserId
    decisions: list[Literal["approve", "reject"]] = Field(min_length=1)


class FeedbackIn(BaseModel):
    run_id: UUID
    score: Literal[0, 1]
    comment: str | None = None


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


def _stream(graph, payload, thread_id: str, user_id: str) -> Iterator[str]:
    run_id = uuid4()  # the trace id of this run, so feedback lands on it
    cfg = {"configurable": {"thread_id": thread_id}, "run_id": run_id}
    yield _sse("run", {"run_id": run_id, "thread_id": thread_id})
    try:
        for mode, chunk in graph.stream(
            payload,
            cfg,
            context=UserContext(user_id=user_id),
            stream_mode=["messages", "updates"],
        ):
            if mode == "messages":
                msg, meta = chunk
                if isinstance(msg, AIMessageChunk) and msg.text:
                    yield _sse("token", {"node": meta.get("langgraph_node"), "text": msg.text})
                elif isinstance(msg, AIMessage) and msg.text:
                    # Agent nodes invoke their inner graph to completion, so LangGraph can emit
                    # one full AIMessage instead of chunks. Keep the same SSE token event shape.
                    yield _sse("token", {"node": meta.get("langgraph_node"), "text": msg.text})
            elif "__interrupt__" in chunk:
                actions = chunk["__interrupt__"][0].value["action_requests"]
                yield _sse("approval", {"actions": actions})
                return
            else:
                for node, update in chunk.items():
                    yield _sse("step", {"node": node, "next": (update or {}).get("next_agent")})
        values = graph.get_state(cfg).values
        last = values["messages"][-1].text if values.get("messages") else ""
        yield _sse("done", {"report": values.get("report"), "message": last})
    except Exception as e:  # provider down / rate limited after retries: tell the client
        yield _sse("error", {"detail": str(e)})


def _sse_response(events: Iterator[str]) -> StreamingResponse:
    return StreamingResponse(
        events, media_type="text/event-stream", headers={"Cache-Control": "no-cache"}
    )


@app.post("/chat")
def chat(body: ChatIn, graph: Graph):
    return _sse_response(_stream(graph, new_turn(body.message), body.thread_id, body.user_id))


@app.post("/approve")
def approve(body: ApproveIn, graph: Graph):
    state = graph.get_state({"configurable": {"thread_id": body.thread_id}})
    if not state.interrupts:
        raise HTTPException(409, "Nothing is waiting for approval in this thread")
    if len(body.decisions) != len(state.interrupts[0].value["action_requests"]):
        raise HTTPException(422, "Send one decision per requested action")
    resume = Command(resume={"decisions": [{"type": d} for d in body.decisions]})
    return _sse_response(_stream(graph, resume, body.thread_id, body.user_id))


@app.post("/feedback", status_code=204)
def feedback(body: FeedbackIn):
    try:
        submit_feedback(body.run_id, body.score, body.comment)
    except Exception as e:  # LangSmith down or no key
        raise HTTPException(502, f"Feedback not saved: {e}") from e


@app.post("/ingest")
def ingest_source(
    user_id: Annotated[UserId, Form()],
    url: Annotated[str | None, Form(max_length=2000)] = None,
    file: Annotated[UploadFile | None, File()] = None,
):
    """One source per call: a URL (PDF, web page, GitHub, YouTube) or an uploaded PDF."""
    from app.ingest.pipeline import ingest

    if bool(url) == bool(file):
        raise HTTPException(422, "Send either url or file")
    if file:
        if not (file.filename or "").lower().endswith(".pdf"):
            raise HTTPException(415, "Only PDF uploads")
        data = file.file.read(MAX_PDF_MB * 1_000_000 + 1)
        if len(data) > MAX_PDF_MB * 1_000_000:
            raise HTTPException(413, f"PDF is larger than {MAX_PDF_MB} MB")
        name = re.sub(r"[^\w.-]", "_", Path(file.filename).name)  # no paths from the client
        path = UPLOADS / user_id / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        source = str(path)
    else:
        source = url.strip()
        # the loader also reads local paths (eval setup docs): never let a client name one
        if not source.lower().startswith(("http://", "https://")):
            raise HTTPException(422, "url must start with http:// or https://")
    try:
        r = ingest(source, user_id)
    except Exception as e:  # bad URL, blocked transcript, unreadable PDF
        raise HTTPException(422, f"Could not ingest: {e}") from e
    return {"source": name if file else source, **r}
