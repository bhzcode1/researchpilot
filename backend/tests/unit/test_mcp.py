import sys
from pathlib import Path

from app.tools.mcp import load_mcp_tools

SERVER = str(Path(__file__).with_name("mcp_add_server.py"))


def test_no_servers_no_tools():
    assert load_mcp_tools({}) == []


def test_stdio_server_tool_runs_with_sync_invoke():
    (tool,) = load_mcp_tools(
        {"add": {"transport": "stdio", "command": sys.executable, "args": [SERVER]}}
    )
    assert tool.name == "add"
    assert "3" in str(tool.invoke({"a": 1, "b": 2}))


def test_agent_calls_mcp_tool():
    from langchain.agents import create_agent
    from langchain_core.messages import AIMessage
    from test_researcher import FakeModel, call

    tools = load_mcp_tools(
        {"add": {"transport": "stdio", "command": sys.executable, "args": [SERVER]}}
    )
    model = FakeModel(messages=iter([call("add", {"a": 2, "b": 5}, 1), AIMessage("7")]))
    out = create_agent(model, tools=tools).invoke({"messages": [("user", "2+5?")]})
    assert "7" in str(out["messages"][2].content)  # the ToolMessage from the MCP server
