"""HTTP API for the Next.js frontend: sessions, chat/approvals over SSE, ingest, feedback, health.

cd backend && uv run uvicorn app.main:app --reload

Auth: POST /auth/session mints an anonymous signed token (Bearer). Every user-scoped endpoint
derives the user from that token and scopes threads to it, so clients cannot name another user
or thread. Set SECRET_KEY in production so tokens survive restarts and multiple workers.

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

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from langchain_core.messages import AIMessage, AIMessageChunk
from langgraph.types import Command
from pydantic import BaseModel, Field

from app.api import health as health_checks
from app.api.deps import CurrentUser
from app.api.feedback import submit_feedback
from app.core import ratelimit
from app.core.auth import new_user_id, sign_token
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

# client-supplied labels: user ids and thread ids are scoped/signed on the server
IdLabel = Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[\w-]+$")]


class ChatIn(BaseModel):
    thread_id: IdLabel
    message: str = Field(min_length=1, max_length=4000)


class ApproveIn(BaseModel):
    thread_id: IdLabel
    decisions: list[Literal["approve", "reject"]] = Field(min_length=1)


class FeedbackIn(BaseModel):
    run_id: UUID
    score: Literal[0, 1]
    comment: str | None = None


def _thread_key(user_id: str, thread_id: str) -> str:
    """Scope the client's thread label to the authenticated user (never trust it alone)."""
    return f"{user_id}:{thread_id}"


def _client_ip(request: Request) -> str:
    header = get_settings().client_ip_header
    if header and (ip := request.headers.get(header, "").strip()):
        return ip[:64]
    return request.client.host if request.client else "unknown"


def _enforce(request: Request, scope: str, identity: str, limit: int) -> None:
    if not ratelimit.allow(scope, identity, limit):
        raise HTTPException(
            status_code=429,
            detail="Too many requests. Please try again shortly.",
            headers={"Retry-After": "60"},
        )


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


def _stream(
    graph, payload, thread_key: str, user_id: str, public_thread_id: str | None = None
) -> Iterator[str]:
    run_id = uuid4()  # the trace id of this run, so feedback lands on it
    cfg = {"configurable": {"thread_id": thread_key}, "run_id": run_id}
    yield _sse("run", {"run_id": run_id, "thread_id": public_thread_id or thread_key})
    try:
        for mode, chunk in graph.stream(
            payload,
            cfg,
            context=UserContext(user_id=user_id),
            stream_mode=["messages", "updates"],
        ):
            if mode == "messages":
                msg, meta = chunk
                if isinstance(msg, (AIMessageChunk, AIMessage)) and msg.text:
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


@app.post("/auth/session")
def create_session(request: Request):
    """Mint an anonymous user id + signed bearer token (rate limited per client IP)."""
    s = get_settings()
    _enforce(request, "session", _client_ip(request), s.session_rate_limit_per_minute)
    user_id = new_user_id()
    return {"user_id": user_id, "token": sign_token(user_id), "expires_in": s.auth_token_ttl_s}


@app.post("/chat")
def chat(body: ChatIn, request: Request, user_id: CurrentUser, graph: Graph):
    _enforce(request, "chat", user_id, get_settings().chat_rate_limit_per_minute)
    thread_key = _thread_key(user_id, body.thread_id)
    return _sse_response(
        _stream(graph, new_turn(body.message), thread_key, user_id, body.thread_id)
    )


@app.post("/approve")
def approve(body: ApproveIn, request: Request, user_id: CurrentUser, graph: Graph):
    _enforce(request, "chat", user_id, get_settings().chat_rate_limit_per_minute)
    thread_key = _thread_key(user_id, body.thread_id)
    state = graph.get_state({"configurable": {"thread_id": thread_key}})
    if not state.interrupts:
        raise HTTPException(409, "Nothing is waiting for approval in this thread")
    if len(body.decisions) != len(state.interrupts[0].value["action_requests"]):
        raise HTTPException(422, "Send one decision per requested action")
    resume = Command(resume={"decisions": [{"type": d} for d in body.decisions]})
    return _sse_response(_stream(graph, resume, thread_key, user_id, body.thread_id))


@app.post("/feedback", status_code=204)
def feedback(body: FeedbackIn, request: Request, user_id: CurrentUser):
    _enforce(request, "feedback", user_id, get_settings().chat_rate_limit_per_minute)
    try:
        submit_feedback(body.run_id, body.score, body.comment)
    except Exception as e:  # LangSmith down or no key
        raise HTTPException(502, f"Feedback not saved: {e}") from e


@app.get("/documents")
def documents(user_id: CurrentUser):
    """List the user's ingested documents (grouped from their chunks)."""
    import sqlalchemy as sa

    from app.rag.store import TABLE, sql_engine

    try:
        with sql_engine().connect() as conn:
            rows = conn.execute(
                sa.text(
                    f"SELECT doc_id, min(langchain_metadata ->> 'source') AS source, "
                    f"count(*) AS chunks FROM {TABLE} WHERE user_id = :u "
                    "GROUP BY doc_id ORDER BY min(langchain_metadata ->> 'source')"
                ),
                {"u": user_id},
            ).all()
    except Exception as e:
        raise HTTPException(503, f"Document store unavailable: {e}") from e
    return [{"doc_id": d, "source": s, "chunks": c} for d, s, c in rows]


@app.delete("/documents/{doc_id}", status_code=204)
def delete_document(doc_id: str, user_id: CurrentUser):
    """Delete one of the user's documents (its chunks and record-manager entries)."""
    import sqlalchemy as sa

    from app.rag.store import TABLE, get_record_manager, sql_engine

    if not re.fullmatch(r"[\w-]{1,64}", doc_id):
        raise HTTPException(422, "Invalid document id")
    params = {"u": user_id, "d": doc_id}
    with sql_engine().begin() as conn:
        ids = [
            r[0]
            for r in conn.execute(
                sa.text(f"SELECT langchain_id FROM {TABLE} WHERE user_id = :u AND doc_id = :d"),
                params,
            ).all()
        ]
        if not ids:
            raise HTTPException(404, "Document not found")
        conn.execute(sa.text(f"DELETE FROM {TABLE} WHERE user_id = :u AND doc_id = :d"), params)
    try:
        # drop record-manager rows too, so re-ingesting the same source indexes it again
        get_record_manager().delete_keys(ids)
    except Exception:
        pass
    return None


@app.post("/ingest")
def ingest_source(
    user_id: CurrentUser,
    request: Request,
    url: Annotated[str | None, Form(max_length=2000)] = None,
    file: Annotated[UploadFile | None, File()] = None,
):
    """One source per call: a URL (PDF, web page, GitHub, YouTube) or an uploaded PDF."""
    from app.ingest.pipeline import ingest

    _enforce(request, "ingest", user_id, get_settings().ingest_rate_limit_per_minute)
    if bool(url) == bool(file):
        raise HTTPException(422, "Send either url or file")
    if file:
        if not (file.filename or "").lower().endswith(".pdf"):
            raise HTTPException(415, "Only PDF uploads")
        data = file.file.read(MAX_PDF_MB * 1_000_000 + 1)
        if len(data) > MAX_PDF_MB * 1_000_000:
            raise HTTPException(413, f"PDF is larger than {MAX_PDF_MB} MB")
        name = re.sub(r"[^\w.-]", "_", Path(file.filename).name)  # no paths from the client
        # names the document, so re-uploading a file updates it; nothing is stored at this path
        source = str(UPLOADS / user_id / name)
    else:
        source = url.strip()
        # the loader also reads local paths (eval setup docs): never let a client name one
        if not source.lower().startswith(("http://", "https://")):
            raise HTTPException(422, "url must start with http:// or https://")
    try:
        if file:
            # own folder per upload, removed afterwards: only the text is kept, in the database
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "upload.pdf"
                path.write_bytes(data)
                r = ingest(source, user_id, path=str(path))
        else:
            r = ingest(source, user_id)
    except Exception as e:  # bad URL, blocked transcript, unreadable PDF
        raise HTTPException(422, f"Could not ingest: {e}") from e
    return {"source": name if file else source, **r}


@app.get("/health")
def health():
    """Readiness for deploys: 200 when database, Redis and the LLM provider are reachable."""
    report = health_checks.snapshot()
    return JSONResponse(report, status_code=200 if report["status"] == "ok" else 503)
