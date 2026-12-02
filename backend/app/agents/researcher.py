"""Researcher: one create_agent with the five tools, the spec's middleware stack, a cited Report.

Invoke with context=UserContext(user_id=...) and a thread_id in config (HITL needs a thread).
"""

from langchain.agents import create_agent
from langchain.agents.middleware import (
    HumanInTheLoopMiddleware,
    ModelCallLimitMiddleware,
    ModelFallbackMiddleware,
    ModelRetryMiddleware,
    PIIMiddleware,
    SummarizationMiddleware,
    ToolRetryMiddleware,
)
from langchain.agents.structured_output import ToolStrategy
from langgraph.checkpoint.memory import InMemorySaver

from app.agents.middleware import TokenBudgetMiddleware
from app.core.config import Settings, get_settings
from app.core.prompts import RESEARCHER_SYSTEM
from app.core.schemas import Report, UserContext
from app.tools import TOOLS


def build_researcher(
    model=None, *, checkpointer=None, settings: Settings | None = None, redis_client=None
):
    """model: a chat model (tests pass a fake); default LARGE_MODEL with BACKUP_MODEL fallback.

    shortcut: InMemorySaver loses threads (and pending approvals) on restart; week 4 moves to
    the Postgres checkpointer.
    """
    s = settings or get_settings()
    fallback = [ModelFallbackMiddleware(s.backup_model)] if model is None and s.backup_model else []
    return create_agent(
        model or s.large_model,
        tools=TOOLS,
        system_prompt=RESEARCHER_SYSTEM,
        # ToolStrategy, not provider JSON mode: Groq rejects JSON mode + tools, and the fallback
        # model must accept the same request as the primary
        response_format=ToolStrategy(Report),
        context_schema=UserContext,
        # the Report lands in checkpointed state; LangGraph will refuse unregistered types
        checkpointer=(checkpointer or InMemorySaver()).with_allowlist(
            [("app.core.schemas", "Report")]
        ),
        middleware=[
            TokenBudgetMiddleware(s.daily_token_budget_per_user, redis_client),
            PIIMiddleware("email", strategy="redact", apply_to_input=True),
            SummarizationMiddleware(model=model or s.small_model, trigger=("tokens", 8000)),
            HumanInTheLoopMiddleware(interrupt_on={"draft_email": True, "run_python": True}),
            ModelCallLimitMiddleware(thread_limit=20, run_limit=8, exit_behavior="end"),
            ToolRetryMiddleware(max_retries=2),
            # Groq qwen sometimes emits a malformed tool call (400 tool_use_failed); a retry fixes
            # it. Outside the fallback so each attempt is primary -> backup.
            # on_failure="error": a failed call raises instead of posing as the model's answer
            ModelRetryMiddleware(max_retries=2, on_failure="error"),
            *fallback,
        ],
    )
