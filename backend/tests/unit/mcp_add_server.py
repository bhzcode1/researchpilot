"""A tiny stdio MCP server for test_mcp.py."""

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("add")


@mcp.tool()
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


if __name__ == "__main__":
    mcp.run()
