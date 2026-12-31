"""Researcher: one create_agent with the five tools, the spec's middleware stack, a cited Report.

Invoke with context=UserContext(user_id=...) and a thread_id in config (HITL needs a thread).
"""

from langchain.agents import create_agent
from langchain.agents.middleware import PIIMiddleware, SummarizationMiddleware
from langchain.agents.structured_output import ToolStrategy
from langgraph.checkpoint.memory import InMemorySaver

from app.agents.middleware import agent_middleware
from app.core.config import Settings, get_settings
from app.core.llm import chat_model
from app.core.prompts import PARALLEL_TOOLS_RULE, PYTHON_DISABLED_NOTE, RESEARCHER_SYSTEM
from app.core.schemas import Report, UserContext
from app.tools import TOOLS
from app.tools.mcp import load_mcp_tools


def researcher_tools(settings: Settings) -> list:
    """The configured tools: run_python only when explicitly enabled (it is not sandboxed)."""
    return [t for t in TOOLS if settings.enable_run_python or t.name != "run_python"]


def build_researcher(
    model=None,
    *,
    checkpointer=None,
    settings: Settings | None = None,
    redis_client=None,
    subgraph: bool = False,
):
    """model: a chat model (tests pass a fake); default the configured large_model.
    subgraph=True: no checkpointer of its own, so it uses the parent graph's (interrupts reach it).

    Standalone (eval runners) it keeps InMemorySaver; in the app it runs inside the graph, on
    graph.memory's Postgres checkpointer.
    """
    s = settings or get_settings()
    if not subgraph:
        # the Report lands in checkpointed state; LangGraph will refuse unregistered types
        checkpointer = (checkpointer or InMemorySaver()).with_allowlist(
            [("app.core.schemas", "Report")]
        )
    system = RESEARCHER_SYSTEM + (PARALLEL_TOOLS_RULE if s.parallel_tools else "")
    if not s.enable_run_python:
        system += PYTHON_DISABLED_NOTE
    interrupts = {"draft_email": True, **({"run_python": True} if s.enable_run_python else {})}
    return create_agent(
        model or chat_model(s.large_model, s),
        tools=[*researcher_tools(s), *load_mcp_tools(s.mcp_servers)],
        system_prompt=system,
        # ToolStrategy, not provider JSON mode: Groq rejects JSON mode + tools, and the fallback
        # model must accept the same request as the primary
        response_format=ToolStrategy(Report),
        context_schema=UserContext,
        checkpointer=checkpointer,
        middleware=agent_middleware(
            s,
            model,
            redis_client,
            interrupt_on=interrupts,
            inner=[
                # PII in documents never reaches the model, so it can't repeat it. Not the
                # user's own messages: the addresses they type are draft_email's recipients.
                *(
                    [
                        PIIMiddleware("email", apply_to_input=False, apply_to_tool_results=True),
                        PIIMiddleware("credit_card", apply_to_tool_results=True),
                    ]
                    if s.guardrails
                    else []
                ),
                SummarizationMiddleware(
                    model=model or chat_model(s.small_model, s), trigger=("tokens", 8000)
                ),
            ],
        ),
    )
