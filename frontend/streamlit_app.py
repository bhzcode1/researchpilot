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
# Cloud secrets reach os.environ (where Settings and provider SDKs look) only once parsed
st.secrets.load_if_toml_exists()

from app.api.feedback import submit_feedback
from app.core.auth import new_user_id
from app.core.schemas import Report, UserContext
from app.graph.build import build_graph, new_turn
from app.graph.memory import get_checkpointer, get_prefs, get_store, set_prefs
from app.ingest.pipeline import ingest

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
# No login: each browser session gets a random server-side user id (never taken from the client).
# Documents/threads are private to the session and gone after a reload; the token budget is per
# session too. Add real accounts if data must persist across sessions or browsers.
s.setdefault("user_id", new_user_id())
s.setdefault("thread_id", str(uuid4()))
s.setdefault("history", [])  # (role, payload, run_id) for display; run_id is rateable
s.setdefault("rated", set())  # run_ids that already got feedback
s.setdefault("sources", [])
s.setdefault("pending", None)  # action requests waiting for approval
ctx = UserContext(user_id=s.user_id)
cfg = {"configurable": {"thread_id": s.thread_id}}


def add_source(source: str, label: str) -> None:
    with st.spinner(f"Ingesting {label}…"):
        try:
            r = ingest(source, s.user_id)
        except Exception as e:  # noqa: BLE001  # bad URL, blocked transcript, unreadable PDF
            st.sidebar.error(f"Could not ingest {label}: {e}")
            return
    s.sources.append(f"{label} ({r['chunks']} chunks)")


with st.sidebar:
    st.header("Sources")
    url = st.text_input("PDF, web page, GitHub repo or YouTube URL")
    if st.button("Add URL", disabled=not url.strip()):
        # the loader also reads local paths: never let the browser name a server file
        if url.strip().lower().startswith(("http://", "https://")):
            add_source(url.strip(), url.strip())
        else:
            st.sidebar.error("The URL must start with http:// or https://")
    pdf = st.file_uploader("…or upload a PDF", type=["pdf"])
    if pdf and st.button("Add PDF"):
        if pdf.size > MAX_PDF_MB * 1_000_000:
            st.error(f"PDF is larger than {MAX_PDF_MB} MB")
        else:
            name = re.sub(
                r"[^\w.-]", "_", Path(pdf.name).name
            )  # no paths from the client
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
    st.caption(
        f"confidence {r.confidence:.0%}" + ("" if r.answerable else " · not answerable")
    )


def ask_feedback(run_id) -> None:
    """Thumbs + optional comment, sent to LangSmith on the run that produced this answer."""
    if run_id in s.rated:
        st.caption("Thanks for the feedback")
        return
    rating = st.feedback("thumbs", key=f"fb-{run_id}")  # 0 = down, 1 = up
    if rating is None:
        return
    comment = st.text_input("What was right or wrong? (optional)", key=f"fbc-{run_id}")
    if st.button("Send feedback", key=f"fbs-{run_id}"):
        try:
            submit_feedback(run_id, rating, comment)
        except Exception as e:  # noqa: BLE001  # LangSmith down or no key: keep the answer usable
            st.warning(f"Feedback not saved: {e}")
            return
        s.rated.add(run_id)
        st.rerun()


def show(role: str, payload, run_id=None) -> None:
    with st.chat_message(role):
        if isinstance(
            payload, Report
        ):  # a statement: Streamlit renders bare expressions
            show_report(payload)
        else:
            st.markdown(payload)
        if run_id:
            ask_feedback(run_id)


def handle(out: dict, run_id) -> None:
    """Store the graph's report, or the tool calls a specialist wants approved."""
    if "__interrupt__" in out:
        s.pending = out["__interrupt__"][0].value["action_requests"]
    elif out.get("report"):
        s.history.append(("assistant", Report.model_validate(out["report"]), run_id))
    else:  # budget reached, loop guard, no report
        s.history.append(("assistant", out["messages"][-1].content, run_id))


def run(payload) -> None:
    run_id = uuid4()  # the LangSmith trace id of this invoke, so feedback lands on it
    with st.spinner("Researching…"):
        try:
            handle(
                agent().invoke(payload, cfg | {"run_id": run_id}, context=ctx), run_id
            )
        except Exception as e:  # noqa: BLE001  # provider down / rate limited after retries
            s.history.append(("assistant", f"Something went wrong: {e}", None))


st.title("🔎 ResearchPilot")
for msg in s.history:
    show(*msg)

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
    s.history.append(("user", q, None))
    run(new_turn(q))
    st.rerun()
