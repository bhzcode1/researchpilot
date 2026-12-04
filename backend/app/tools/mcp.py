"""MCP tools: load the tools of the servers in settings.mcp_servers for the researcher.

MCP_SERVERS is JSON in MultiServerMCPClient's format, e.g.
{"fs": {"transport": "stdio", "command": "npx",
        "args": ["-y", "@modelcontextprotocol/server-filesystem", "/data"]}}
or {"wiki": {"transport": "streamable_http", "url": "https://.../mcp"}}.
"""

import asyncio
import functools
import inspect
from collections.abc import Coroutine

from langchain_core.tools import BaseTool


def _run(coro: Coroutine):
    # Proactor on Windows: the default Selector loop (rag.store sets it for psycopg) can't spawn
    # stdio servers. A fresh loop per call is fine: the client opens a session per call anyway.
    with asyncio.Runner(loop_factory=getattr(asyncio, "ProactorEventLoop", None)) as r:
        return r.run(coro)


def _sync(tool: BaseTool) -> BaseTool:
    """The adapters' tools are async-only; the graph's nodes call agents with sync invoke."""
    coro_fn = tool.coroutine

    @functools.wraps(coro_fn)
    def func(*args, **kwargs):
        return _run(coro_fn(*args, **kwargs))

    func.__signature__ = inspect.signature(coro_fn)  # keeps the injected `runtime` arg visible
    tool.func = func
    return tool


def load_mcp_tools(servers: dict) -> list[BaseTool]:
    """[] when no servers are configured (tests, evals), without importing the MCP client."""
    if not servers:
        return []
    from langchain_mcp_adapters.client import MultiServerMCPClient

    return [_sync(t) for t in _run(MultiServerMCPClient(servers).get_tools())]
