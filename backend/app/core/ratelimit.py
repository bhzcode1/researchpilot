"""Small fixed-window rate limiter backed by Redis (fails open if Redis is unavailable)."""

import time
from functools import lru_cache

import redis

from app.core.config import get_settings


def _redis_url() -> str:
    url = get_settings().redis_url.strip()
    if url.lower() in {"", "none", "disabled", "false", "off", "0"}:
        return ""
    return url


@lru_cache
def _client() -> redis.Redis | None:
    url = _redis_url()
    if not url:
        return None
    return redis.Redis.from_url(url, socket_connect_timeout=0.5, socket_timeout=0.5)


def allow(scope: str, identity: str, limit: int, window_s: int = 60) -> bool:
    """Count one hit for ``scope:identity`` in the current window; False when over ``limit``.

    A limit <= 0 or missing Redis disables the check. Redis errors never block a request.
    """
    if limit <= 0:
        return True
    bucket = int(time.time() // window_s)
    key = f"ratelimit:{scope}:{identity}:{bucket}"
    try:
        client = _client()
        if client is None:
            return True
        n = client.incr(key)
        if n == 1:
            client.expire(key, window_s + 1)
        return n <= limit
    except Exception:
        return True
