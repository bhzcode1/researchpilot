"""Analyst: compares and quantifies the researcher's findings (calculator, run_python, tables).

Runs as a subgraph of the research graph, on the parent's checkpointer.
"""

from langchain.agents import create_agent

from app.agents.middleware import agent_middleware
from app.core.config import Settings, get_settings
from app.core.llm import chat_model
from app.core.prompts import ANALYST_SYSTEM
from app.core.schemas import UserContext
from app.tools.calculator import calculator
from app.tools.python_sandbox import run_python


def build_analyst(model=None, *, settings: Settings | None = None, redis_client=None):
    s = settings or get_settings()
    return create_agent(
        model or chat_model(s.large_model, s),
        tools=[calculator, run_python],
        system_prompt=ANALYST_SYSTEM,
        context_schema=UserContext,
        middleware=agent_middleware(s, model, redis_client, interrupt_on={"run_python": True}),
    )
