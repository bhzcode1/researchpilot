"""Graph nodes: each runs one specialist agent on the shared state and writes its part back.

Every node posts a short named AIMessage, so the supervisor can see what has been done.
The agents get the graph's runtime context (UserContext) so tools and the budget see the user.
"""

import json

from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime

from app.core.schemas import UserContext
from app.graph.memory import get_prefs
from app.graph.state import ResearchState
from app.rag.grading import drop_unsupported


def _last_text(out: dict) -> str:
    return out["messages"][-1].content if out.get("messages") else ""


def make_researcher_node(agent):
    def researcher(
        state: ResearchState, runtime: Runtime[UserContext], config: RunnableConfig
    ) -> dict:
        out = agent.invoke(
            {"messages": [HumanMessage(state["question"])]},
            config=config,
            context=runtime.context,
        )
        report = out.get("structured_response")
        if report is None:  # stopped early (budget, call limit): pass its last message on
            return {"findings": [], "messages": [AIMessage(_last_text(out), name="researcher")]}
        # the summary may only paraphrase an email draft: pass the draft itself on to the writer
        drafts = [
            m.text
            for m in out["messages"]
            if isinstance(m, ToolMessage) and m.name == "draft_email" and m.text.startswith("DRAFT")
        ]
        return {
            "findings": [f.model_dump() for f in report.findings],
            "messages": [AIMessage("\n\n".join([report.summary, *drafts]), name="researcher")],
        }

    return researcher


def make_analyst_node(agent):
    def analyst(
        state: ResearchState, runtime: Runtime[UserContext], config: RunnableConfig
    ) -> dict:
        prompt = (
            f"Question: {state['question']}\n\n<findings>\n"
            f"{json.dumps(state.get('findings') or [], indent=1)}\n</findings>"
        )
        text = _last_text(
            agent.invoke(
                {"messages": [HumanMessage(prompt)]}, config=config, context=runtime.context
            )
        )
        return {"analysis": text, "messages": [AIMessage(text, name="analyst")]}

    return analyst


def make_writer_node(agent):
    def writer(state: ResearchState, runtime: Runtime[UserContext], config: RunnableConfig) -> dict:
        findings = state.get("findings") or []
        prompt = (
            f"Question: {state['question']}\n\n<findings>\n{json.dumps(findings, indent=1)}\n"
            f"</findings>\n\n<analysis>\n{state.get('analysis') or 'none'}\n</analysis>"
        )
        # carries work that isn't a finding (an email draft) through to the report
        if notes := _this_turn(state, "researcher"):
            prompt += f"\n\n<researcher_summary>\n{notes}\n</researcher_summary>"
        if runtime.store and (prefs := get_prefs(runtime.store, runtime.context.user_id)):
            prompt += f"\n\n<preferences>\n{prefs}\n</preferences>"
        out = agent.invoke(
            {"messages": [HumanMessage(prompt)]}, config=config, context=runtime.context
        )
        report = out.get("structured_response")
        if report is None:
            return {"messages": [AIMessage(_last_text(out), name="writer")]}
        report = drop_unsupported(report, _quotes_as_docs(findings))
        return {
            "report": report.model_dump(),
            "messages": [AIMessage(report.summary, name="writer")],
        }

    return writer


def _this_turn(state: ResearchState, name: str) -> str:
    """What the named specialist posted since the user's last message."""
    msgs = state.get("messages") or []
    start = max((i for i, m in enumerate(msgs) if isinstance(m, HumanMessage)), default=-1) + 1
    return "\n\n".join(m.text for m in msgs[start:] if isinstance(m, AIMessage) and m.name == name)


def _quotes_as_docs(findings: list[dict]) -> list[Document]:
    """The researcher's quotes, one Document per chunk_id: the writer may only cite these."""
    quotes: dict[str, list[str]] = {}
    for f in findings:
        for c in f["citations"]:
            quotes.setdefault(c["chunk_id"], []).append(c["quote"])
    return [Document("\n".join(q), metadata={"chunk_id": k}) for k, q in quotes.items()]
