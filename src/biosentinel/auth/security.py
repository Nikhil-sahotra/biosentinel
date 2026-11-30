"""Passwords (bcrypt), access tokens (JWT, HS256) and user accounts."""

from __future__ import annotations

import base64
import hashlib
import re
import secrets
from datetime import timedelta

import bcrypt
import jwt
from sqlalchemy import select
from sqlalchemy.orm import Session

from biosentinel.auth.rbac import Principal, Role
from biosentinel.db import User, utcnow

_USERNAME = re.compile(r"^[a-z0-9_.-]{3,64}$")
MIN_PASSWORD_LEN = 12


class AuthError(Exception):
    """Login or token failure. Message is deliberately generic."""


def _prehash(password: str) -> bytes:
    # bcrypt only uses the first 72 bytes; pre-hashing keeps long passphrases fully significant.
    return base64.b64encode(hashlib.sha256(password.encode()).digest())


def hash_password(password: str) -> str:
    if len(password) < MIN_PASSWORD_LEN:
        raise ValueError(f"password must be at least {MIN_PASSWORD_LEN} characters")
    return bcrypt.hashpw(_prehash(password), bcrypt.gensalt(rounds=12)).decode()


def verify_password(password: str, hashed: str) -> bool:
    try:
        return bcrypt.checkpw(_prehash(password), hashed.encode())
    except ValueError:
        return False


# Used when the username doesn't exist, so timing doesn't reveal valid usernames.
_DUMMY_HASH = bcrypt.hashpw(b"dummy-password-for-timing", bcrypt.gensalt(rounds=12)).decode()


class TokenService:
    ALGORITHM = "HS256"

    def __init__(self, secret: str, ttl_s: int = 8 * 3600, issuer: str = "biosentinel") -> None:
        if len(secret) < 16:
            raise ValueError("JWT secret too short")
        self._secret = secret
        self.ttl_s = ttl_s
        self.issuer = issuer

    def issue(self, user: User) -> str:
        now = utcnow()
        claims = {
            "sub": user.id,
            "role": user.role,
            "iss": self.issuer,
            "iat": now,
            "exp": now + timedelta(seconds=self.ttl_s),
            "jti": secrets.token_hex(8),
        }
        return jwt.encode(claims, self._secret, algorithm=self.ALGORITHM)

    def decode(self, token: str) -> dict:
        try:
            return jwt.decode(
                token,
                self._secret,
                algorithms=[self.ALGORITHM],
                issuer=self.issuer,
                options={"require": ["sub", "exp", "iat", "iss"]},
            )
        except jwt.PyJWTError as e:
            raise AuthError("invalid or expired token") from e


class UserService:
    def __init__(self, session: Session) -> None:
        self.s = session

    def create(self, username: str, password: str, role: Role) -> User:
        username = username.strip().lower()
        if not _USERNAME.match(username):
            raise ValueError("username must be 3-64 chars of a-z, 0-9, _ . -")
        if self.s.scalar(select(User).where(User.username == username)):
            raise ValueError("username already exists")
        user = User(username=username, password_hash=hash_password(password), role=role.value)
        self.s.add(user)
        self.s.flush()
        return user

    def authenticate(self, username: str, password: str) -> User:
        user = self.s.scalar(select(User).where(User.username == username.strip().lower()))
        if user is None:
            verify_password(password, _DUMMY_HASH)
            raise AuthError("invalid username or password")
        if not verify_password(password, user.password_hash) or not user.active:
            raise AuthError("invalid username or password")
        return user

    def principal_for(self, user_id: str) -> Principal:
        """Re-read the user on every request: deactivation and role changes apply immediately."""
        user = self.s.get(User, user_id)
        if user is None or not user.active:
            raise AuthError("invalid or expired token")
        return Principal(user.id, user.username, Role(user.role))
