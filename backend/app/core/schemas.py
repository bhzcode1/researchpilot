"""Structured-output schemas for the RAG chain, agents and evals (source: PROJECT_CONTEXT §7)."""

from typing import Literal

from pydantic import BaseModel, Field


class Citation(BaseModel):
    source: str
    page: int | None = None
    chunk_id: str
    quote: str = Field(description="Short supporting excerpt")


class Finding(BaseModel):
    claim: str
    citations: list[Citation]


class Report(BaseModel):
    title: str
    summary: str
    findings: list[Finding]
    comparison_table_markdown: str | None = None
    answerable: bool = Field(description="False if sources lack the answer")
    confidence: float = Field(ge=0, le=1)


class UserContext(BaseModel):
    """Agent runtime context. Tools read user_id from here, never from model-written args."""

    user_id: str


class Route(BaseModel):
    next: Literal["researcher", "analyst", "writer", "FINISH"]
    reason: str
