"""Shared state of the research graph (source: PROJECT_CONTEXT §7)."""

from typing import Annotated

from langgraph.graph.message import add_messages
from typing_extensions import TypedDict


class ResearchState(TypedDict):
    messages: Annotated[list, add_messages]
    question: str
    findings: list[dict]  # Finding.model_dump()s from the researcher
    analysis: str | None
    report: dict | None  # Report.model_dump() from the writer
    next_agent: str
    iterations: int  # hard stop at > 8 (supervisor, step 2)
