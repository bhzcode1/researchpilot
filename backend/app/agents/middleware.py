"""Custom agent middleware."""

from datetime import UTC, datetime

from langchain.agents.middleware import (
    AgentMiddleware,
    AgentState,
    HumanInTheLoopMiddleware,
    ModelCallLimitMiddleware,
    ModelFallbackMiddleware,
    ModelRetryMiddleware,
    ToolRetryMiddleware,
    hook_config,
)
from langchain_core.messages import AIMessage
from langgraph.runtime import Runtime

from app.core.schemas import UserContext

BUDGET_REACHED = "You have used today's token budget. Please try again tomorrow."


def agent_middleware(s, model=None, redis_client=None, *, interrupt_on=None, inner=()):
    """The stack every agent shares, in spec order; `inner` goes between budget and HITL.

    Fallback only for the configured model (model=None): a test's fake model has no backup.
    """
    fallback = [ModelFallbackMiddleware(s.backup_model)] if model is None and s.backup_model else []
    return [
        TokenBudgetMiddleware(s.daily_token_budget_per_user, redis_client),
        *inner,
        *([HumanInTheLoopMiddleware(interrupt_on=interrupt_on)] if interrupt_on else []),
        ModelCallLimitMiddleware(thread_limit=20, run_limit=8, exit_behavior="end"),
        ToolRetryMiddleware(max_retries=2),
        # Groq qwen sometimes emits a malformed tool call (400 tool_use_failed); a retry fixes
        # it. Outside the fallback so each attempt is primary -> backup.
        # on_failure="error": a failed call raises instead of posing as the model's answer
        ModelRetryMiddleware(max_retries=2, on_failure="error"),
        *fallback,
    ]


class TokenBudgetMiddleware(AgentMiddleware[AgentState, UserContext]):
    """Per-user daily token budget, counted in Redis. Stops the agent before a model call once
    the user's total for the UTC day reaches `daily_budget`.

    shortcut: counts only the agent's own model calls (not summarization or multi-query calls),
    and a run can overshoot by its in-flight calls; count in the LLM factory if that matters.
    """

    def __init__(self, daily_budget: int, redis_client=None):
        super().__init__()
        self.daily_budget = daily_budget
        self._redis = redis_client

    @property
    def redis(self):
        if self._redis is None:
            import redis

            from app.core.config import get_settings

            self._redis = redis.Redis.from_url(get_settings().redis_url)
        return self._redis

    @staticmethod
    def key(user_id: str) -> str:
        return f"tokens:{user_id}:{datetime.now(UTC).date().isoformat()}"

    @hook_config(can_jump_to=["end"])
    def before_model(self, state: AgentState, runtime: Runtime[UserContext]) -> dict | None:
        used = int(self.redis.get(self.key(runtime.context.user_id)) or 0)
        if used >= self.daily_budget:
            return {"messages": [AIMessage(BUDGET_REACHED)], "jump_to": "end"}
        return None

    def after_model(self, state: AgentState, runtime: Runtime[UserContext]) -> dict | None:
        # the last AIMessage is the call that just finished (structured output may append a
        # ToolMessage after it)
        ai = next((m for m in reversed(state["messages"]) if isinstance(m, AIMessage)), None)
        tokens = ((ai and ai.usage_metadata) or {}).get("total_tokens", 0)
        if tokens:
            key = self.key(runtime.context.user_id)
            self.redis.incrby(key, tokens)
            self.redis.expire(key, 2 * 24 * 3600)
        return None
