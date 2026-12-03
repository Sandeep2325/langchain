"""Minimal token auth: each user gets a random token; the database stores only
its SHA-256 hash. Requests send it as `Authorization: Bearer <token>`."""

import hashlib
import secrets

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from app.database.db import session_scope
from app.database.models import User

_bearer = HTTPBearer(auto_error=False)


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def create_user(name: str, email: str | None = None) -> tuple[dict, str]:
    token = secrets.token_urlsafe(32)
    try:
        with session_scope() as db:
            user = User(name=name.strip() or "Guest", email=email, token_hash=_hash(token))
            db.add(user)
            db.flush()
            return user.to_dict(), token
    except IntegrityError as e:
        raise HTTPException(409, "That email is already registered.") from e


def user_for_token(token: str) -> dict | None:
    with session_scope() as db:
        user = db.scalar(select(User).where(User.token_hash == _hash(token)))
        return user.to_dict() if user else None


def current_user(creds: HTTPAuthorizationCredentials | None = Depends(_bearer)) -> dict:
    """FastAPI dependency: the signed-in user, or 401."""
    user = user_for_token(creds.credentials) if creds else None
    if not user:
        raise HTTPException(401, "Missing or invalid token. Create a user with POST /users.")
    return user
