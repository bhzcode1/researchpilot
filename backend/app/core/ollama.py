"""Ollama chat model compatibility for Qwen's JSON-formatted tool calls."""

import json
import re
from collections.abc import Iterator
from uuid import uuid4

from langchain_core.messages import AIMessage, AIMessageChunk
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_ollama import ChatOllama


class ToolCallingChatOllama(ChatOllama):
    """Convert Qwen's raw JSON tool-call payloads into LangChain tool calls.

    qwen2.5-coder:7b can return a valid call as assistant text instead of Ollama's native
    ``tool_calls`` field. LangChain agents only execute the native form, so normalize JSON that
    matches a tool schema on both invoke and stream paths. Plain text still streams as it arrives.
    """

    @staticmethod
    def _tool_names(tools: list[dict]) -> dict[str, set[str]]:
        out = {}
        for tool in tools:
            spec = tool.get("function", tool)
            name = spec.get("name")
            required = set((spec.get("parameters") or {}).get("required") or [])
            if name:
                out[name] = required
        return out

    @classmethod
    def _parse_calls(cls, content: str, tools: list[dict]) -> list[dict] | None:
        names = cls._tool_names(tools)
        if not names:
            return None

        raw = content.strip()
        blocks = re.findall(r"<tool_call>(.*?)</tool_call>", raw, flags=re.DOTALL)
        payloads = []
        for source in blocks or [raw]:
            decoder = json.JSONDecoder()
            index = 0
            while index < len(source):
                while index < len(source) and source[index].isspace():
                    index += 1
                if index == len(source):
                    break
                try:
                    payload, index = decoder.raw_decode(source, index)
                except (TypeError, ValueError):
                    return None
                payloads.extend(payload if isinstance(payload, list) else [payload])
        calls = []
        for item in payloads:
            if not isinstance(item, dict):
                return None
            name = item.get("name")
            args = item.get("arguments", item.get("args"))
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    return None
            if name not in names:
                # Some Qwen responses return only the argument object for a single schema tool.
                matches = [tool for tool, required in names.items() if required <= item.keys()]
                if len(matches) != 1:
                    return None
                name, args = matches[0], item
            if not isinstance(args, dict):
                return None
            calls.append({"name": name, "args": args, "id": uuid4().hex, "type": "tool_call"})
        return calls or None

    @classmethod
    def _normalize_message(cls, message: AIMessage, tools: list[dict] | None) -> AIMessage:
        if message.tool_calls or not tools:
            return message
        calls = cls._parse_calls(message.text, tools)
        return message.model_copy(update={"content": "", "tool_calls": calls}) if calls else message

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        result = super()._generate(messages, stop, run_manager, **kwargs)
        tools = kwargs.get("tools")
        if not tools:
            return result
        return ChatResult(
            generations=[
                ChatGeneration(
                    message=self._normalize_message(g.message, tools),
                    generation_info=g.generation_info,
                )
                for g in result.generations
            ],
            llm_output=result.llm_output,
        )

    def _stream(
        self, messages, stop=None, run_manager=None, **kwargs
    ) -> Iterator[ChatGenerationChunk]:
        tools = kwargs.get("tools")
        if not tools:
            yield from super()._stream(messages, stop, run_manager, **kwargs)
            return

        buffered: list[ChatGenerationChunk] = []
        for chunk in super()._stream(messages, stop, run_manager, **kwargs):
            if not buffered:
                candidate = chunk.text.lstrip()
                if (
                    not candidate
                    or candidate.startswith("{")
                    or candidate.startswith("[")
                    or "<tool_call>".startswith(candidate)
                ):
                    buffered.append(chunk)
                else:
                    yield chunk
                    continue
            else:
                buffered.append(chunk)

            candidate = "".join(part.text for part in buffered).lstrip()
            if candidate and not (
                candidate.startswith("{")
                or candidate.startswith("[")
                or candidate.startswith("<tool_call>")
                or "<tool_call>".startswith(candidate)
            ):
                yield from buffered
                buffered.clear()

        if not buffered:
            return
        content = "".join(part.text for part in buffered)
        calls = self._parse_calls(content, tools)
        if not calls:
            yield from buffered
            return

        last = buffered[-1]
        chunks = [
            {
                "name": call["name"],
                "args": json.dumps(call["args"], separators=(",", ":")),
                "id": call["id"],
                "index": index,
            }
            for index, call in enumerate(calls)
        ]
        yield ChatGenerationChunk(
            message=AIMessageChunk(
                content="",
                tool_call_chunks=chunks,
                id=last.message.id,
                response_metadata=last.message.response_metadata,
                usage_metadata=last.message.usage_metadata,
            ),
            generation_info=last.generation_info,
        )
