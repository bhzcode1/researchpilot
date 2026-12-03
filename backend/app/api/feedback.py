"""User feedback on a graph run -> LangSmith feedback (key "user_rating").

Called by the Streamlit UI now; the FastAPI POST /feedback route will wrap the same function.
"""

from uuid import UUID

from langsmith import Client

MAX_COMMENT = 2000


def submit_feedback(
    run_id: UUID | str, score: int, comment: str | None = None, client: Client | None = None
) -> None:
    """Attach a thumbs up (1) / down (0) and an optional comment to a traced run."""
    if score not in (0, 1):
        raise ValueError("score must be 0 or 1")
    comment = (comment or "").strip()[:MAX_COMMENT] or None
    (client or Client()).create_feedback(
        run_id=UUID(str(run_id)), key="user_rating", score=score, comment=comment
    )
