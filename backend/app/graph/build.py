"""The research graph: supervisor -> researcher | analyst | writer -> supervisor ... -> END.

Invoke with build_graph().invoke(new_turn(q), {"configurable": {"thread_id": ...}},
context=UserContext(user_id=...)); resume an approval with Command(resume=...).
"""

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from app.agents.analyst import build_analyst
from app.agents.researcher import build_researcher
from app.agents.writer import build_writer
from app.core.config import Settings, get_settings
from app.core.llm import get_llm
from app.core.schemas import Route, UserContext
from app.graph.nodes import make_analyst_node, make_researcher_node, make_writer_node
from app.graph.state import ResearchState
from app.graph.supervisor import AGENTS, make_supervisor_node


def new_turn(question: str) -> dict:
    """Graph input for a new user message: clears the last turn's work, keeps the messages."""
    return {
        "messages": [("user", question)],
        "question": question,
        "findings": [],
        "analysis": None,
        "report": None,
        "iterations": 0,
    }


def build_graph(
    model=None,
    router=None,
    *,
    checkpointer=None,
    store=None,
    settings: Settings | None = None,
    redis_client=None,
):
    """model: chat model for the three agents (tests pass a fake); router: messages -> Route.
    checkpointer/store: in-memory by default (tests); the app passes graph.memory's Postgres ones.
    """
    s = settings or get_settings()
    kw = {"settings": s, "redis_client": redis_client}
    g = StateGraph(ResearchState, context_schema=UserContext)
    g.add_node(
        "supervisor",
        make_supervisor_node(router or get_llm("small", s).with_structured_output(Route)),
    )
    g.add_node("researcher", make_researcher_node(build_researcher(model, subgraph=True, **kw)))
    g.add_node("analyst", make_analyst_node(build_analyst(model, **kw)))
    g.add_node("writer", make_writer_node(build_writer(model, **kw)))
    g.add_edge(START, "supervisor")
    g.add_conditional_edges(
        "supervisor", lambda st: st["next_agent"], {**{a: a for a in AGENTS}, "FINISH": END}
    )
    for a in AGENTS:
        g.add_edge(a, "supervisor")
    # the agents' Reports land in checkpointed subgraph state; LangGraph refuses unregistered types
    return g.compile(
        checkpointer=(checkpointer or InMemorySaver()).with_allowlist(
            [("app.core.schemas", "Report")]
        ),
        store=store,
    )
