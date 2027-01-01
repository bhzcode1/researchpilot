"""Supervisor: the small model picks the next specialist; code rules bound the loop."""

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.constants import TAG_NOSTREAM

from app.core.prompts import SUPERVISOR_SYSTEM
from app.graph.state import ResearchState

AGENTS = ("researcher", "analyst", "writer")
MAX_ITERATIONS = 8  # at 8 the writer gets a last turn; past 8 the run ends
# per user turn: re-research rarely finds more (dev baseline: up to 7 researcher passes on one
# question, 43k tokens/query); a writer that returned no Report won't on a second try either
MAX_RESEARCHER_VISITS = 2


def visits(state: ResearchState) -> dict[str, int]:
    """How many times each specialist has reported since the user's last message."""
    msgs = state.get("messages") or []
    start = max((i for i, m in enumerate(msgs) if isinstance(m, HumanMessage)), default=-1) + 1
    out = dict.fromkeys(AGENTS, 0)
    for m in msgs[start:]:
        if isinstance(m, AIMessage) and m.name in AGENTS:
            out[m.name] += 1
    return out


def progress(state: ResearchState) -> str:
    """The question plus each specialist's report since the user's last message."""
    msgs = state.get("messages") or []
    start = max((i for i, m in enumerate(msgs) if isinstance(m, HumanMessage)), default=-1) + 1
    reports = [
        f"[{m.name}] {m.content[:800]}"
        for m in msgs[start:]
        if isinstance(m, AIMessage) and m.name in AGENTS
    ]
    return f"Question: {state['question']}\n\nReports so far:\n" + ("\n\n".join(reports) or "none")


def make_supervisor_node(router):
    """router: messages -> Route (default: small model with_structured_output(Route))."""

    def supervisor(state: ResearchState) -> dict:
        it = state.get("iterations", 0) + 1
        done = visits(state)
        if state.get("report") or done["writer"]:
            nxt = "FINISH"
        elif it > MAX_ITERATIONS:
            nxt = "FINISH"
        elif it == MAX_ITERATIONS:
            nxt = "writer"  # last chance to turn what we have into a report
        else:
            nxt = router.invoke(
                [("system", SUPERVISOR_SYSTEM), ("human", progress(state))],
                {"tags": [TAG_NOSTREAM]},  # routing JSON is internal: keep it out of /chat
            ).next
            if nxt == "analyst" and not state.get("findings"):
                nxt = "researcher"  # the analyst only works on findings (dev: 3/18 routed it first)
            # a second pass only when the first found nothing (dev: re-research with findings was
            # 4 of 6 routing misses and never helped the answer)
            if nxt == "researcher" and (
                done["researcher"] >= MAX_RESEARCHER_VISITS
                or (done["researcher"] and state.get("findings"))
            ):
                nxt = "writer"
        return {"next_agent": nxt, "iterations": it}

    return supervisor
