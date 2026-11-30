"""Layer 8: human approval for WRITE actions.

    PENDING ──approve (supervisor ≠ drafter)──▶ APPROVED
       ├────reject──────────────────────────▶ REJECTED
       └────past expires_at─────────────────▶ EXPIRED

- The payload is frozen and hashed at creation; approval re-checks the hash.
- Idempotency: same (case, container, payload) while pending → same request, no duplicate.
- Transitions use a conditional UPDATE (`WHERE status='pending'`), so two supervisors clicking
  at once can't both win.
- Approval is NOT a tool. Nothing here is reachable by the model.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import timedelta
from enum import Enum

from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from biosentinel.approvals import audit
from biosentinel.auth.rbac import (
    NotFoundError,
    Permission,
    PermissionDeniedError,
    Principal,
    require,
)
from biosentinel.db import Case, HoldRequest, utcnow

# ISO 6346 shipping container code: 3-letter owner + U/J/Z + 6 digits + check digit.
CONTAINER_RE = re.compile(r"^[A-Z]{3}[UJZ]\d{7}$")


class Status(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXPIRED = "expired"


class ApprovalError(Exception):
    pass


def iso6346_valid(code: str) -> bool:
    """Validate format and check digit."""
    code = code.upper()
    if not CONTAINER_RE.match(code):
        return False
    values = {}
    v = 10
    for ch in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
        if v % 11 == 0:
            v += 1
        values[ch] = v
        v += 1
    total = sum((values[c] if c.isalpha() else int(c)) * (2**i) for i, c in enumerate(code[:10]))
    return (total % 11) % 10 == int(code[10])


def payload_hash(case_id: str, container_id: str, reason: str, evidence: list[str]) -> str:
    body = json.dumps(
        {
            "case": case_id,
            "container": container_id,
            "reason": reason,
            "evidence": sorted(evidence),
        },
        sort_keys=True,
    )
    return hashlib.sha256(body.encode()).hexdigest()


class ApprovalService:
    def __init__(self, session: Session, ttl_s: int = 24 * 3600) -> None:
        self.s = session
        self.ttl_s = ttl_s

    def create_hold(
        self,
        actor: Principal,
        case_id: str,
        container_id: str,
        reason: str,
        evidence: list[str] | None = None,
    ) -> tuple[HoldRequest, bool]:
        """Returns (request, created). `created=False` means an identical pending one existed."""
        require(actor, Permission.HOLD_DRAFT)
        case = self.s.get(Case, case_id)
        if case is None or (
            case.owner_id != actor.user_id and not actor.can(Permission.CASE_READ_ALL)
        ):
            raise NotFoundError("case not found")
        container_id = container_id.strip().upper()
        if not iso6346_valid(container_id):
            raise ApprovalError(f"invalid container id {container_id!r} (ISO 6346)")
        reason = reason.strip()
        if not 10 <= len(reason) <= 2000:
            raise ApprovalError("reason must be 10-2000 characters")
        evidence = [str(e)[:64] for e in (evidence or [])][:20]

        phash = payload_hash(case_id, container_id, reason, evidence)
        existing = self.s.scalar(
            select(HoldRequest).where(
                HoldRequest.payload_hash == phash, HoldRequest.status == Status.PENDING.value
            )
        )
        if existing is not None:
            return existing, False

        now = utcnow()
        req = HoldRequest(
            case_id=case_id,
            drafted_by=actor.user_id,
            container_id=container_id,
            reason=reason,
            evidence=evidence,
            payload_hash=phash,
            status=Status.PENDING.value,
            created_at=now,
            expires_at=now + timedelta(seconds=self.ttl_s),
        )
        try:
            with self.s.begin_nested():
                self.s.add(req)
                self.s.flush()
        except IntegrityError:
            # Lost a race with an identical concurrent draft: return the winner.
            winner = self.s.scalar(
                select(HoldRequest).where(
                    HoldRequest.payload_hash == phash, HoldRequest.status == Status.PENDING.value
                )
            )
            if winner is None:
                raise
            return winner, False
        audit.append(
            self.s,
            actor.user_id,
            "hold.drafted",
            "hold_request",
            req.id,
            {"container": container_id, "payload_hash": phash},
        )
        return req, True

    def list_pending(self, actor: Principal) -> list[HoldRequest]:
        require(actor, Permission.HOLD_APPROVE)
        self.expire_overdue()
        return list(
            self.s.scalars(
                select(HoldRequest)
                .where(HoldRequest.status == Status.PENDING.value)
                .order_by(HoldRequest.created_at)
            )
        )

    def get(self, actor: Principal, request_id: str) -> HoldRequest:
        req = self.s.get(HoldRequest, request_id)
        if req is None:
            raise NotFoundError("request not found")
        if req.drafted_by != actor.user_id and not actor.can(Permission.HOLD_APPROVE):
            raise NotFoundError("request not found")
        return req

    def approve(self, actor: Principal, request_id: str, note: str = "") -> HoldRequest:
        return self._decide(actor, request_id, Status.APPROVED, note)

    def reject(self, actor: Principal, request_id: str, note: str = "") -> HoldRequest:
        return self._decide(actor, request_id, Status.REJECTED, note)

    def _decide(self, actor: Principal, request_id: str, outcome: Status, note: str) -> HoldRequest:
        require(actor, Permission.HOLD_APPROVE)
        req = self.s.get(HoldRequest, request_id)
        if req is None:
            raise NotFoundError("request not found")
        if req.drafted_by == actor.user_id:
            raise PermissionDeniedError(Permission.HOLD_APPROVE, "cannot decide your own request")
        if req.payload_hash != payload_hash(
            req.case_id, req.container_id, req.reason, req.evidence
        ):
            audit.append(self.s, actor.user_id, "hold.tamper_detected", "hold_request", req.id)
            raise ApprovalError("payload changed after drafting; refusing")
        now = utcnow()
        if req.expires_at <= now:
            self.expire_overdue()
            raise ApprovalError("request has expired")
        result = self.s.execute(
            update(HoldRequest)
            .where(HoldRequest.id == request_id, HoldRequest.status == Status.PENDING.value)
            .values(
                status=outcome.value,
                decided_by=actor.user_id,
                decided_at=now,
                decision_note=note[:2000] or None,
            )
        )
        if result.rowcount != 1:
            raise ApprovalError("request is no longer pending")
        self.s.refresh(req)
        audit.append(
            self.s,
            actor.user_id,
            f"hold.{outcome.value}",
            "hold_request",
            req.id,
            {"payload_hash": req.payload_hash, "note": note[:200]},
        )
        return req

    def expire_overdue(self) -> int:
        now = utcnow()
        overdue = list(
            self.s.scalars(
                select(HoldRequest.id).where(
                    HoldRequest.status == Status.PENDING.value, HoldRequest.expires_at <= now
                )
            )
        )
        for rid in overdue:
            self.s.execute(
                update(HoldRequest)
                .where(HoldRequest.id == rid, HoldRequest.status == Status.PENDING.value)
                .values(status=Status.EXPIRED.value, decided_at=now)
            )
            audit.append(self.s, "system", "hold.expired", "hold_request", rid)
        return len(overdue)
