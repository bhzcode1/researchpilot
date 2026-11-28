import pytest
from pydantic import ValidationError

from app.core.schemas import Report, Route


def _report(**kw) -> dict:
    return {
        "title": "LFP vs NMC",
        "summary": "LFP is cheaper and safer.",
        "findings": [
            {
                "claim": "LFP costs less per kWh.",
                "citations": [{"source": "a.pdf", "page": 3, "chunk_id": "d1_c4", "quote": "..."}],
            }
        ],
        "answerable": True,
        "confidence": 0.8,
    } | kw


def test_report_parses_nested_citations():
    r = Report.model_validate(_report())
    assert r.findings[0].citations[0].chunk_id == "d1_c4"
    assert r.comparison_table_markdown is None


@pytest.mark.parametrize("bad", [-0.1, 1.1])
def test_confidence_must_be_between_0_and_1(bad):
    with pytest.raises(ValidationError):
        Report.model_validate(_report(confidence=bad))


def test_route_rejects_unknown_agent():
    assert Route(next="FINISH", reason="done").next == "FINISH"
    with pytest.raises(ValidationError):
        Route(next="coder", reason="x")
