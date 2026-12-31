"""Anonymous signed session tokens: the server mints a user id and signs it.

Token format: ``<user_id>.<expires_at_epoch>.<hmac_sha256_hex>``. Clients send it as
``Authorization: Bearer <token>``; the API derives ``user_id`` from the token and ignores any
client-supplied id, so one client cannot read another client's documents, threads or approvals.
Tokens are anonymous sessions (no login); swap mint/verify for your identity provider if named
accounts are needed. Set SECRET_KEY in production so tokens survive restarts and multiple workers.
"""

import hashlib
import hmac
import secrets
import time
from functools import lru_cache

from app.core.config import get_settings

_USER_ID_MAX = 64


@lru_cache
def _ephemeral_key() -> bytes:
    # No SECRET_KEY configured: still safe per process, but sessions end on restart.
    return secrets.token_bytes(32)


def _key() -> bytes:
    s = get_settings()
    return s.secret_key.encode() if s.secret_key else _ephemeral_key()


def new_user_id() -> str:
    return f"web-{secrets.token_hex(12)}"


def _sign(payload: str) -> str:
    return hmac.new(_key(), payload.encode(), hashlib.sha256).hexdigest()


def sign_token(user_id: str, ttl_s: int | None = None) -> str:
    """Mint a signed token for ``user_id``. ``ttl_s`` defaults to AUTH_TOKEN_TTL_S."""
    if not user_id or len(user_id) > _USER_ID_MAX:
        raise ValueError("invalid user_id")
    ttl = get_settings().auth_token_ttl_s if ttl_s is None else ttl_s
    exp = int(time.time()) + int(ttl)
    payload = f"{user_id}.{exp}"
    return f"{payload}.{_sign(payload)}"


def verify_token(token: str | None) -> str | None:
    """Return the user id for a valid, unexpired token, else ``None``."""
    if not token:
        return None
    parts = token.split(".")
    if len(parts) != 3:
        return None
    user_id, exp_raw, sig = parts
    if not user_id or len(user_id) > _USER_ID_MAX:
        return None
    try:
        exp = int(exp_raw)
    except ValueError:
        return None
    if exp < int(time.time()):
        return None
    if not hmac.compare_digest(sig, _sign(f"{user_id}.{exp_raw}")):
        return None
    return user_id
