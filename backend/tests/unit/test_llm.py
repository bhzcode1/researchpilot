from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from app.core import llm
from app.core.config import Settings


def _settings(**kw) -> Settings:
    return Settings(large_model="p:large", small_model="p:small", **kw)


def _fake(name: str, **kw):
    return GenericFakeChatModel(messages=iter([AIMessage(content=name)]))


def test_tier_picks_configured_model(monkeypatch):
    monkeypatch.setattr(llm, "init_chat_model", _fake)
    assert llm.get_llm("large", _settings()).invoke("hi").content == "p:large"
    assert llm.get_llm("small", _settings()).invoke("hi").content == "p:small"


def test_falls_back_to_backup_when_primary_fails(monkeypatch):
    def broken(_):
        raise RuntimeError("provider down")

    def init(name: str, **kw):
        return RunnableLambda(broken) if name == "p:large" else _fake(name)

    monkeypatch.setattr(llm, "init_chat_model", init)
    model = llm.get_llm("large", _settings(backup_model="p:backup"))
    assert model.invoke("hi").content == "p:backup"
