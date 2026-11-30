import bcrypt
import pytest

from biosentinel.auth.rbac import Principal, Role
from biosentinel.auth.security import UserService
from biosentinel.db import Database

_real_gensalt = bcrypt.gensalt


@pytest.fixture(autouse=True)
def fast_bcrypt(monkeypatch):
    """bcrypt cost 12 is right for prod and far too slow for a test suite."""
    monkeypatch.setattr(bcrypt, "gensalt", lambda rounds=12, prefix=b"2b": _real_gensalt(4, prefix))


@pytest.fixture
def db():
    d = Database("sqlite://")
    d.create_all()
    return d


@pytest.fixture
def users(db):
    """officer, officer2, supervisor, supervisor2, admin → Principal."""
    out = {}
    with db.session() as s:
        svc = UserService(s)
        for name, role in [
            ("officer", Role.OFFICER),
            ("officer2", Role.OFFICER),
            ("supervisor", Role.SUPERVISOR),
            ("supervisor2", Role.SUPERVISOR),
            ("admin", Role.ADMIN),
        ]:
            u = svc.create(name, "correct-horse-battery", role)
            out[name] = Principal(u.id, u.username, role)
    return out
