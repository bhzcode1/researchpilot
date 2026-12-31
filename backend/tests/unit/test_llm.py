from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from app.core import llm
from app.core.config import Settings


def _settings(**kw) -> Settings:
    base = dict(
        large_model="p:large",
        small_model="p:small",
        ollama_model="qwen2.5-coder:7b",
        ollama_base_url="http://ollama.local:11434",
    )
    base.update(kw)
    return Settings(**base)


def test_tiers_use_configured_local_ollama(monkeypatch):
    calls = []

    def fake_ollama(**kw):
        calls.append(kw)
        return GenericFakeChatModel(messages=iter([AIMessage(content=kw["model"])]))

    monkeypatch.setattr(llm, "ToolCallingChatOllama", fake_ollama)
    settings = _settings(max_output_tokens=4096)

    assert llm.get_llm("large", settings).invoke("hi").content == "qwen2.5-coder:7b"
    assert llm.get_llm("small", settings).invoke("hi").content == "qwen2.5-coder:7b"
    assert [c["model"] for c in calls] == ["qwen2.5-coder:7b"] * 2
    assert all(c["base_url"] == "http://ollama.local:11434" for c in calls)
    assert all(c["num_predict"] == 4096 for c in calls)


def test_provider_prefixed_models_use_hosted_api(monkeypatch):
    calls = []

    def fake_init(name, **kw):
        calls.append((name, kw))
        return GenericFakeChatModel(messages=iter([AIMessage(content=name)]))

    monkeypatch.setattr(llm, "init_chat_model", fake_init)
    settings = _settings(
        large_model="groq:qwen/qwen3.8-27b",
        small_model="groq:qwen/qwen3.8-27b",
        judge_model="groq:qwen/qwen3.8-27b",
        max_output_tokens=2048,
    )

    assert llm.get_llm("large", settings).invoke("hi").content == "groq:qwen/qwen3.8-27b"
    assert llm.chat_model("groq:qwen/qwen3.8-27b", settings).invoke("hi").content.startswith("groq")
    assert [c[0] for c in calls] == ["groq:qwen/qwen3.8-27b"] * 2
    assert all(c[1]["max_tokens"] == 2048 for c in calls)


def test_is_provider_model_distinguishes_ollama_names():
    assert llm.is_provider_model("groq:qwen/qwen3.8-27b")
    assert llm.is_provider_model("nvidia:nvidia/nemotron-3-ultra-550b-a55b")
    assert not llm.is_provider_model("qwen2.5-coder:7b")
    assert not llm.is_provider_model("p:large")
    assert not llm.is_provider_model(None)


def test_backup_model_wraps_primary_with_fallbacks(monkeypatch):
    made = []

    def fake_chat(name, settings=None):
        made.append(name)
        return GenericFakeChatModel(messages=iter([AIMessage(content=name)]))

    monkeypatch.setattr(llm, "chat_model", fake_chat)
    settings = _settings(large_model="groq:primary", backup_model="nvidia:backup")
    result = llm.get_llm("large", settings)
    assert made == ["groq:primary", "nvidia:backup"]
    assert result.invoke("hi").content == "groq:primary"


def test_ollama_model_supports_agent_binding_apis():
    from langchain_ollama import ChatOllama
    from pydantic import BaseModel, Field

    class Result(BaseModel):
        answer: str = Field(description="Short answer")

    model = ChatOllama(model="qwen2.5-coder:7b", base_url="http://ollama.local:11434")
    structured = model.with_structured_output(Result)
    tools = model.bind_tools([Result])

    assert structured is not None
    assert tools is not None
    assert model.stream is not None


def test_qwen_json_tool_call_is_normalized_only_for_a_bound_tool():
    from app.core.ollama import ToolCallingChatOllama

    tools = [
        {
            "type": "function",
            "function": {
                "name": "multiply",
                "parameters": {"type": "object", "required": ["a", "b"]},
            },
        }
    ]

    calls = ToolCallingChatOllama._parse_calls(
        '{"name":"multiply","arguments":{"a":19,"b":23}}', tools
    )
    assert calls and calls[0]["name"] == "multiply"
    assert calls[0]["args"] == {"a": 19, "b": 23}
    multiple = ToolCallingChatOllama._parse_calls(
        '[{"name":"multiply","arguments":{"a":19,"b":23}},'
        '{"name":"multiply","arguments":{"a":2,"b":3}}]',
        tools,
    )
    assert multiple and [call["args"] for call in multiple] == [
        {"a": 19, "b": 23},
        {"a": 2, "b": 3},
    ]
    assert (
        ToolCallingChatOllama._parse_calls('{"name":"unknown","arguments":{"a":19}}', tools) is None
    )
