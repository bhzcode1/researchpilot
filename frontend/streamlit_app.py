"""ResearchPilot MVP UI: add sources, ask questions, approve sensitive tools, read cited reports.

cd backend && uv run --group ui streamlit run ../frontend/streamlit_app.py
(Not app.py: that name would shadow the backend's `app` package.)
"""

import re
import sys
import tempfile
from pathlib import Path
from uuid import uuid4

import streamlit as st
from langgraph.types import Command

# Streamlit Community Cloud runs from the repo root without installing backend/: put it on the path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.core.schemas import Report, UserContext  # noqa: E402
from app.graph.build import build_graph, new_turn  # noqa: E402
from app.graph.memory import get_checkpointer, get_prefs, get_store, set_prefs  # noqa: E402
from app.ingest.pipeline import ingest  # noqa: E402

MAX_PDF_MB = 20
UPLOADS = Path(tempfile.gettempdir()) / "researchpilot-uploads"

st.set_page_config(page_title="ResearchPilot", page_icon="🔎")


@st.cache_resource
def store():
    return get_store()


@st.cache_resource
def agent():
    # one graph shared by all sessions; threads and pending approvals live in Postgres
    return build_graph(checkpointer=get_checkpointer(), store=store())


s = st.session_state
# shortcut: no login, each browser session is its own user (documents are private to the session
# and gone after a reload; the token budget is per session too). Add auth before a real launch.
s.setdefault("user_id", f"web-{uuid4().hex[:12]}")
s.setdefault("thread_id", str(uuid4()))
s.setdefault("history", [])  # (role, payload) pairs for display
s.setdefault("sources", [])
s.setdefault("pending", None)  # action requests waiting for approval
ctx = UserContext(user_id=s.user_id)
cfg = {"configurable": {"thread_id": s.thread_id}}


def add_source(source: str, label: str) -> None:
    with st.spinner(f"Ingesting {label}…"):
        try:
            r = ingest(source, s.user_id)
        except Exception as e:  # bad URL, blocked transcript, unreadable PDF
            st.sidebar.error(f"Could not ingest {label}: {e}")
            return
    s.sources.append(f"{label} ({r['chunks']} chunks)")


with st.sidebar:
    st.header("Sources")
    url = st.text_input("PDF, web page, GitHub repo or YouTube URL")
    if st.button("Add URL", disabled=not url.strip()):
        add_source(url.strip(), url.strip())
    pdf = st.file_uploader("…or upload a PDF", type=["pdf"])
    if pdf and st.button("Add PDF"):
        if pdf.size > MAX_PDF_MB * 1_000_000:
            st.error(f"PDF is larger than {MAX_PDF_MB} MB")
        else:
            name = re.sub(r"[^\w.-]", "_", Path(pdf.name).name)  # no paths from the client
            path = UPLOADS / s.user_id / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(pdf.getvalue())
            add_source(str(path), name)
    for src in s.sources:
        st.caption(f"• {src}")
    st.header("Report style")
    style = st.text_area(
        "Remembered across conversations",
        get_prefs(store(), s.user_id),
        placeholder="e.g. short, bullet points, explain jargon",
        max_chars=500,
    )
    if st.button("Save style"):
        set_prefs(store(), s.user_id, style)
        st.caption("Saved")
    if st.button("New conversation"):
        s.thread_id, s.history, s.pending = str(uuid4()), [], None
        st.rerun()


def show_report(r: Report) -> None:
    st.markdown(f"**{r.title}**\n\n{r.summary}")
    for f in r.findings:
        st.markdown(f"- {f.claim}")
        for c in f.citations:
            page = f", p. {c.page}" if c.page else ""
            st.caption(f"  ↳ [{c.source}{page}]({c.source}) — “{c.quote}”")
    if r.comparison_table_markdown:
        st.markdown(r.comparison_table_markdown)
    st.caption(f"confidence {r.confidence:.0%}" + ("" if r.answerable else " · not answerable"))


def show(role: str, payload) -> None:
    with st.chat_message(role):
        if isinstance(payload, Report):  # a statement: Streamlit renders bare expressions
            show_report(payload)
        else:
            st.markdown(payload)


def handle(out: dict) -> None:
    """Store the graph's report, or the tool calls a specialist wants approved."""
    if "__interrupt__" in out:
        s.pending = out["__interrupt__"][0].value["action_requests"]
    elif out.get("report"):
        s.history.append(("assistant", Report.model_validate(out["report"])))
    else:  # budget reached, loop guard, no report
        s.history.append(("assistant", out["messages"][-1].content))


def run(payload) -> None:
    with st.spinner("Researching…"):
        try:
            handle(agent().invoke(payload, cfg, context=ctx))
        except Exception as e:  # provider down / rate limited after retries
            s.history.append(("assistant", f"Something went wrong: {e}"))


st.title("🔎 ResearchPilot")
for role, payload in s.history:
    show(role, payload)

if s.pending:
    with st.chat_message("assistant"):
        st.warning("The assistant wants to run these tools. Approve?")
        for req in s.pending:
            st.markdown(f"**{req['name']}**")
            st.json(req["args"])
        approve, reject = st.columns(2)
        if approve.button("Approve"):
            decision = "approve"
        elif reject.button("Reject"):
            decision = "reject"
        else:
            decision = None
    if decision:
        reqs, s.pending = s.pending, None
        run(Command(resume={"decisions": [{"type": decision} for _ in reqs]}))
        st.rerun()
elif q := st.chat_input("Ask about your sources…"):
    s.history.append(("user", q))
    run(new_turn(q))
    st.rerun()
