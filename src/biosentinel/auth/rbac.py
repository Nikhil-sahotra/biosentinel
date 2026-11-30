"""Layer 7: roles, permissions and the Principal that travels through every call.

Authorisation is enforced in code (tool executor, services, API), never by the prompt.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Role(str, Enum):
    OFFICER = "officer"
    SUPERVISOR = "supervisor"
    ADMIN = "admin"


class Permission(str, Enum):
    RULES_READ = "rules:read"
    IMAGE_CLASSIFY = "image:classify"
    CASE_READ_OWN = "case:read_own"
    CASE_READ_ALL = "case:read_all"
    HOLD_DRAFT = "hold:draft"
    HOLD_APPROVE = "hold:approve"
    AUDIT_READ = "audit:read"
    USER_MANAGE = "user:manage"


_OFFICER = frozenset(
    {
        Permission.RULES_READ,
        Permission.IMAGE_CLASSIFY,
        Permission.CASE_READ_OWN,
        Permission.HOLD_DRAFT,
    }
)
ROLE_PERMISSIONS: dict[Role, frozenset[Permission]] = {
    Role.OFFICER: _OFFICER,
    Role.SUPERVISOR: _OFFICER
    | {Permission.CASE_READ_ALL, Permission.HOLD_APPROVE, Permission.AUDIT_READ},
    # Admins manage accounts; they deliberately do NOT get operational powers.
    Role.ADMIN: frozenset({Permission.USER_MANAGE, Permission.AUDIT_READ}),
}


class PermissionDeniedError(Exception):
    def __init__(self, permission: Permission | str, detail: str = "") -> None:
        self.permission = permission
        super().__init__(f"permission denied: {permission}{' — ' + detail if detail else ''}")


class NotFoundError(Exception):
    """Also used instead of 403 where revealing existence would leak information."""


@dataclass(frozen=True)
class Principal:
    user_id: str
    username: str
    role: Role

    @property
    def permissions(self) -> frozenset[Permission]:
        return ROLE_PERMISSIONS[self.role]

    def can(self, perm: Permission) -> bool:
        return perm in self.permissions


def require(principal: Principal, perm: Permission) -> None:
    if not principal.can(perm):
        raise PermissionDeniedError(perm)
