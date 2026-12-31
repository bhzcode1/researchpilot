"""Writer: turns findings + analysis into the final cited Report. No tools.

Runs as a subgraph of the research graph, on the parent's checkpointer.
"""

from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy

from app.agents.middleware import agent_middleware
from app.core.config import Settings, get_settings
from app.core.llm import chat_model
from app.core.prompts import writer_system
from app.core.schemas import Report, UserContext


def build_writer(model=None, *, settings: Settings | None = None, redis_client=None):
    s = settings or get_settings()
    return create_agent(
        model or chat_model(s.writer_model or s.large_model, s),
        tools=[],
        system_prompt=writer_system(s.enable_run_python),
        response_format=ToolStrategy(Report),
        context_schema=UserContext,
        middleware=agent_middleware(s, model, redis_client),
    )
