"""Analyst: compares and quantifies the researcher's findings (calculator, run_python, tables).

Runs as a subgraph of the research graph, on the parent's checkpointer.
"""

from langchain.agents import create_agent

from app.agents.middleware import agent_middleware
from app.core.config import Settings, get_settings
from app.core.llm import chat_model
from app.core.prompts import ANALYST_SYSTEM, PYTHON_DISABLED_NOTE
from app.core.schemas import UserContext
from app.tools.calculator import calculator
from app.tools.python_sandbox import run_python


def build_analyst(model=None, *, settings: Settings | None = None, redis_client=None):
    s = settings or get_settings()
    tools = [calculator, *([run_python] if s.enable_run_python else [])]
    system = ANALYST_SYSTEM + ("" if s.enable_run_python else PYTHON_DISABLED_NOTE)
    interrupts = {"run_python": True} if s.enable_run_python else None
    return create_agent(
        model or chat_model(s.large_model, s),
        tools=tools,
        system_prompt=system,
        context_schema=UserContext,
        middleware=agent_middleware(s, model, redis_client, interrupt_on=interrupts),
    )
