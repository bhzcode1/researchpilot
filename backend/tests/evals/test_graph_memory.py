"""Graph memory on the real Postgres (no LLM calls): threads and pending approvals survive a
restart; user preferences outlive threads. Needs Postgres."""

from uuid import uuid4

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda
from langgraph.types import Command

from app.core.config import Settings
from app.core.schemas import Route, UserContext
from app.graph.build import build_graph, new_turn
from app.graph.memory import get_checkpointer, get_prefs, get_store, new_pool, set_prefs

SETTINGS = Settings(
    large_model="p:large",
    small_model="p:small",
    enable_run_python=True,  # approval test
)
CTX = UserContext(user_id=f"mem-{uuid4().hex[:8]}")
REPORT = {"title": "t", "summary": "s", "findings": [], "answerable": False, "confidence": 0.0}


class FakeModel(GenericFakeChatModel):
    def bind_tools(self, tools, **kw):
        return self


class FakeRedis(dict):
    def incrby(self, k, n):
        self[k] = self.get(k, 0) + n

    def expire(self, k, s):
        pass


def pool():
    """A fresh pool per "process", so the second graph shares nothing in memory with the first."""
    return new_pool(max_size=2)


def graph(p, routes, *msgs):
    it = iter(routes)
    return build_graph(
        FakeModel(messages=iter(msgs)),
        RunnableLambda(lambda m: Route(next=next(it), reason="test")),
        checkpointer=get_checkpointer(p),
        store=get_store(p),
        settings=SETTINGS,
        redis_client=FakeRedis(),
    )


def call(name, args, i):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"c{i}"}])


def test_pending_approval_survives_a_restart():
    cfg = {"configurable": {"thread_id": str(uuid4())}}
    p1 = pool()
    g1 = graph(p1, ["researcher"], call("run_python", {"code": "print(1)"}, 1))
    out = g1.invoke(new_turn("Simulate it"), cfg, context=CTX)
    assert out["__interrupt__"][0].value["action_requests"][0]["name"] == "run_python"
    p1.close()  # "restart": nothing from the first graph is left in memory

    p2 = pool()
    g2 = graph(
        p2,
        ["writer"],
        call("Report", {**REPORT, "summary": "Python was not approved."}, 2),  # researcher
        call("Report", REPORT, 3),  # writer
    )
    assert g2.get_state(cfg).interrupts  # the pause was read back from Postgres
    out = g2.invoke(Command(resume={"decisions": [{"type": "reject"}]}), cfg, context=CTX)
    assert out["report"]["summary"] == "s"
    assert [m.name for m in out["messages"][1:]] == ["researcher", "writer"]
    assert out["messages"][1].content == "Python was not approved."
    p2.close()


def test_preferences_outlive_the_connection():
    p1 = pool()
    set_prefs(get_store(p1), CTX.user_id, "short")
    p1.close()
    p2 = pool()
    assert get_prefs(get_store(p2), CTX.user_id) == "short"
    assert get_prefs(get_store(p2), "nobody-" + CTX.user_id) == ""
    p2.close()
