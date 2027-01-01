"""Fixed-window counters for rate limits and token budgets: Redis, or this process's memory.

Memory is used when Redis is disabled or down, so limits still hold (per worker, and reset on
restart). Use Redis when running more than one worker.
"""

import threading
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


class _Memory:
    def __init__(self):
        self._counts: dict[str, tuple[int, float]] = {}  # key -> (count, expires at)
        self._lock = threading.Lock()
        self._next_sweep = 0.0

    def add(self, key: str, n: int, ttl_s: int) -> int:
        now = time.time()
        with self._lock:
            if now >= self._next_sweep:
                self._counts = {k: v for k, v in self._counts.items() if v[1] > now}
                self._next_sweep = now + 60
            count, expires = self._counts.get(key, (0, 0.0))
            if expires <= now:
                count, expires = 0, now + ttl_s
            self._counts[key] = (count + n, expires)
            return count + n

    def get(self, key: str) -> int:
        count, expires = self._counts.get(key, (0, 0.0))
        return count if expires > time.time() else 0


_memory = _Memory()


def add(key: str, n: int, ttl_s: int, client=None) -> int:
    """Add ``n`` to a counter and return its new value. ``client`` overrides Redis (tests)."""
    try:
        r = _client() if client is None else client
        if r is not None:
            total = r.incrby(key, n)
            r.expire(key, ttl_s)
            return total
    except Exception:
        pass
    return _memory.add(key, n, ttl_s)


def used(key: str, client=None) -> int:
    try:
        r = _client() if client is None else client
        if r is not None:
            return int(r.get(key) or 0)
    except Exception:
        pass
    return _memory.get(key)


def allow(scope: str, identity: str, limit: int, window_s: int = 60) -> bool:
    """Count one hit for ``scope:identity`` in the current window; False when over ``limit``.

    A limit <= 0 disables the check.
    """
    if limit <= 0:
        return True
    bucket = int(time.time() // window_s)
    return add(f"ratelimit:{scope}:{identity}:{bucket}", 1, window_s + 1) <= limit
