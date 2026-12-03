from unittest.mock import Mock
from uuid import uuid4

import pytest

from app.api.feedback import MAX_COMMENT, submit_feedback


def test_submit_feedback_sends_user_rating():
    client, rid = Mock(), uuid4()
    submit_feedback(str(rid), 0, "  wrong page cited  ", client=client)
    client.create_feedback.assert_called_once_with(
        run_id=rid, key="user_rating", score=0, comment="wrong page cited"
    )


def test_submit_feedback_blank_comment_is_none_and_long_comment_is_capped():
    client = Mock()
    submit_feedback(uuid4(), 1, "   ", client=client)
    assert client.create_feedback.call_args.kwargs["comment"] is None
    submit_feedback(uuid4(), 1, "x" * 5000, client=client)
    assert len(client.create_feedback.call_args.kwargs["comment"]) == MAX_COMMENT


@pytest.mark.parametrize("bad", [2, -1])
def test_submit_feedback_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        submit_feedback(uuid4(), bad, client=Mock())
    with pytest.raises(ValueError):  # not a UUID: never reaches LangSmith
        submit_feedback("not-a-run", 1, client=Mock())
