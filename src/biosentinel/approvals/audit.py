"""Append-only, hash-chained audit log.

Each row's hash covers its content and the previous row's hash, so any edit, deletion or
reordering is detectable with `verify_chain`. For full tamper-proofing in prod, also ship
rows to write-once storage; the chain makes tampering *evident*.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from biosentinel.db import AuditLog, utcnow

GENESIS = "0" * 64


def _digest(
    prev: str, ts: str, actor: str, action: str, etype: str, eid: str, detail: dict[str, Any]
) -> str:
    body = json.dumps(
        [prev, ts, actor, action, etype, eid, detail],
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(body.encode()).hexdigest()


def append(
    session: Session,
    actor_id: str,
    action: str,
    entity_type: str,
    entity_id: str,
    detail: dict[str, Any] | None = None,
) -> AuditLog:
    # NOTE: under concurrent writers on Postgres, serialise with an advisory lock / SERIALIZABLE.
    last = session.scalar(select(AuditLog).order_by(AuditLog.id.desc()).limit(1))
    prev = last.hash if last else GENESIS
    ts = utcnow()
    detail = detail or {}
    row = AuditLog(
        ts=ts,
        actor_id=actor_id,
        action=action,
        entity_type=entity_type,
        entity_id=entity_id,
        detail=detail,
        prev_hash=prev,
        hash=_digest(prev, ts.isoformat(), actor_id, action, entity_type, entity_id, detail),
    )
    session.add(row)
    session.flush()
    return row


def verify_chain(session: Session) -> tuple[bool, int | None]:
    """Return (ok, first_bad_row_id)."""
    prev = GENESIS
    for row in session.scalars(select(AuditLog).order_by(AuditLog.id)):
        expected = _digest(
            prev,
            row.ts.isoformat(),
            row.actor_id,
            row.action,
            row.entity_type,
            row.entity_id,
            row.detail,
        )
        if row.prev_hash != prev or row.hash != expected:
            return False, row.id
        prev = row.hash
    return True, None
