"""Retry judge calls on transient errors: ChatNVIDIA raises 429s without retrying, and Groq
qwen sometimes emits a malformed tool call (400 tool_use_failed) that a retry fixes."""

import time


def retryable(e: Exception) -> bool:
    msg = str(e).lower()
    return "429" in msg or "too many requests" in msg or "tool_use_failed" in msg


def with_backoff(fn, tries: int = 6, first_s: float = 10):
    def wrapped(*a, **kw):
        for i in range(tries):
            try:
                return fn(*a, **kw)
            except Exception as e:
                if i == tries - 1 or not retryable(e):
                    raise
                time.sleep(first_s * 2**i)

    return wrapped
