"""FastAPI dependencies: signed bearer token -> authenticated user id."""

from typing import Annotated

from fastapi import Depends, Header, HTTPException

from app.core.auth import verify_token


def current_user(authorization: Annotated[str | None, Header()] = None) -> str:
    """Require ``Authorization: Bearer <token>`` and return the user id it signs."""
    scheme, _, token = (authorization or "").partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise HTTPException(
            status_code=401,
            detail="Missing bearer token. POST /auth/session first.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    user_id = verify_token(token.strip())
    if user_id is None:
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired bearer token.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return user_id


CurrentUser = Annotated[str, Depends(current_user)]
