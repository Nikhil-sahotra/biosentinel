"""Layer 7: RBAC matrix, passwords, tokens, accounts."""

import time

import jwt
import pytest

from biosentinel.auth.rbac import Permission, PermissionDeniedError, Principal, Role, require
from biosentinel.auth.security import (
    AuthError,
    TokenService,
    UserService,
    hash_password,
    verify_password,
)
from biosentinel.db import User

SECRET = "x" * 40


@pytest.mark.parametrize(
    "role,perm,allowed",
    [
        (Role.OFFICER, Permission.RULES_READ, True),
        (Role.OFFICER, Permission.HOLD_DRAFT, True),
        (Role.OFFICER, Permission.HOLD_APPROVE, False),
        (Role.OFFICER, Permission.CASE_READ_ALL, False),
        (Role.OFFICER, Permission.AUDIT_READ, False),
        (Role.SUPERVISOR, Permission.HOLD_APPROVE, True),
        (Role.SUPERVISOR, Permission.CASE_READ_ALL, True),
        (Role.SUPERVISOR, Permission.USER_MANAGE, False),
        (Role.ADMIN, Permission.USER_MANAGE, True),
        (Role.ADMIN, Permission.HOLD_APPROVE, False),  # admins are not operators
        (Role.ADMIN, Permission.HOLD_DRAFT, False),
    ],
)
def test_rbac_matrix(role, perm, allowed):
    p = Principal("u", "n", role)
    assert p.can(perm) is allowed
    if allowed:
        require(p, perm)
    else:
        with pytest.raises(PermissionDeniedError):
            require(p, perm)


def test_password_hashing():
    h = hash_password("correct-horse-battery")
    assert h != "correct-horse-battery"
    assert verify_password("correct-horse-battery", h)
    assert not verify_password("wrong-password-123", h)
    assert not verify_password("anything", "not-a-bcrypt-hash")


def test_long_passwords_are_fully_significant():
    base = "a" * 80
    h = hash_password(base + "1")
    assert not verify_password(base + "2", h)  # plain bcrypt would accept this


def test_short_password_rejected():
    with pytest.raises(ValueError):
        hash_password("short")


def test_token_round_trip_and_tamper():
    ts = TokenService(SECRET, ttl_s=60)
    user = User(id="u1", username="a", password_hash="", role="officer")
    tok = ts.issue(user)
    claims = ts.decode(tok)
    assert claims["sub"] == "u1" and claims["role"] == "officer"
    with pytest.raises(AuthError):
        ts.decode(tok[:-2] + ("A" if tok[-2] != "A" else "B") + tok[-1])
    with pytest.raises(AuthError):
        TokenService("y" * 40).decode(tok)  # wrong secret


def test_token_expiry():
    ts = TokenService(SECRET, ttl_s=1)
    tok = ts.issue(User(id="u1", username="a", password_hash="", role="officer"))
    time.sleep(1.1)
    with pytest.raises(AuthError):
        ts.decode(tok)


def test_alg_none_token_rejected():
    forged = jwt.encode(
        {"sub": "u1", "role": "supervisor", "iss": "biosentinel", "iat": 0, "exp": 9999999999},
        key="",
        algorithm="none",
    )
    with pytest.raises(AuthError):
        TokenService(SECRET).decode(forged)


def test_weak_secret_rejected():
    with pytest.raises(ValueError):
        TokenService("short")


def test_user_create_authenticate_and_principal(db):
    with db.session() as s:
        svc = UserService(s)
        u = svc.create("  Alice ", "correct-horse-battery", Role.OFFICER)
        assert u.username == "alice"
        assert svc.authenticate("ALICE", "correct-horse-battery").id == u.id
        with pytest.raises(AuthError):
            svc.authenticate("alice", "wrong-password-xx")
        with pytest.raises(AuthError):
            svc.authenticate("nobody", "correct-horse-battery")
        with pytest.raises(ValueError):
            svc.create("alice", "correct-horse-battery", Role.OFFICER)
        with pytest.raises(ValueError):
            svc.create("bad name!", "correct-horse-battery", Role.OFFICER)
        p = svc.principal_for(u.id)
        assert p.role is Role.OFFICER and p.username == "alice"


def test_deactivated_user_cannot_login_or_use_token(db):
    with db.session() as s:
        svc = UserService(s)
        u = svc.create("bob", "correct-horse-battery", Role.OFFICER)
        u.active = False
        s.flush()
        with pytest.raises(AuthError):
            svc.authenticate("bob", "correct-horse-battery")
        with pytest.raises(AuthError):
            svc.principal_for(u.id)


def test_role_change_applies_immediately(db):
    with db.session() as s:
        svc = UserService(s)
        u = svc.create("carol", "correct-horse-battery", Role.SUPERVISOR)
        u.role = Role.OFFICER.value
        s.flush()
        assert svc.principal_for(u.id).role is Role.OFFICER
