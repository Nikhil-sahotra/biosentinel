"""Layer 8: approval state machine, separation of duties, idempotency, audit chain."""

from datetime import timedelta

import pytest
from sqlalchemy import update

from biosentinel.approvals import audit
from biosentinel.approvals.service import ApprovalError, ApprovalService, Status, iso6346_valid
from biosentinel.auth.rbac import NotFoundError, PermissionDeniedError
from biosentinel.db import AuditLog, HoldRequest, utcnow
from biosentinel.memory.store import CaseStore

GOOD = "CSQU3054383"  # valid ISO 6346 check digit
REASON = "Suspected khapra beetle larvae in grain sample"


@pytest.fixture
def case_id(db, users):
    with db.session() as s:
        return CaseStore(s).create(users["officer"], "Grain container").id


def draft(db, actor, case_id, **kw):
    with db.session() as s:
        req, created = ApprovalService(s).create_hold(
            actor,
            case_id,
            kw.get("container", GOOD),
            kw.get("reason", REASON),
            kw.get("evidence", ["c1234abcd"]),
        )
        return req.id, created


@pytest.mark.parametrize(
    "code,ok",
    [
        ("CSQU3054383", True),
        ("csqu3054383", True),
        ("CSQU3054384", False),
        ("CSQ3054383", False),
        ("CSQA3054383", False),
        ("", False),
    ],
)
def test_iso6346(code, ok):
    assert iso6346_valid(code) is ok


def test_officer_drafts_supervisor_approves(db, users, case_id):
    rid, created = draft(db, users["officer"], case_id)
    assert created
    with db.session() as s:
        svc = ApprovalService(s)
        assert [r.id for r in svc.list_pending(users["supervisor"])] == [rid]
        req = svc.approve(users["supervisor"], rid, "confirmed")
        assert req.status == Status.APPROVED.value
        assert req.decided_by == users["supervisor"].user_id
        assert svc.list_pending(users["supervisor"]) == []
        actions = [a.action for a in s.query(AuditLog).order_by(AuditLog.id)]
        assert actions == ["hold.drafted", "hold.approved"]
        assert audit.verify_chain(s) == (True, None)


def test_officer_cannot_approve_or_list(db, users, case_id):
    rid, _ = draft(db, users["officer"], case_id)
    with db.session() as s:
        svc = ApprovalService(s)
        with pytest.raises(PermissionDeniedError):
            svc.approve(users["officer2"], rid)
        with pytest.raises(PermissionDeniedError):
            svc.list_pending(users["officer"])


def test_admin_cannot_draft_or_approve(db, users, case_id):
    rid, _ = draft(db, users["officer"], case_id)
    with db.session() as s, pytest.raises(PermissionDeniedError):
        ApprovalService(s).approve(users["admin"], rid)
    with pytest.raises(PermissionDeniedError):
        draft(db, users["admin"], case_id)


def test_supervisor_cannot_approve_own_draft(db, users, case_id):
    rid, _ = draft(db, users["supervisor"], case_id)
    with db.session() as s:
        with pytest.raises(PermissionDeniedError):
            ApprovalService(s).approve(users["supervisor"], rid)
        assert ApprovalService(s).approve(users["supervisor2"], rid).status == "approved"


def test_cannot_decide_twice(db, users, case_id):
    rid, _ = draft(db, users["officer"], case_id)
    with db.session() as s:
        ApprovalService(s).reject(users["supervisor"], rid, "not enough evidence")
    with db.session() as s, pytest.raises(ApprovalError):
        ApprovalService(s).approve(users["supervisor2"], rid)


def test_identical_draft_is_idempotent(db, users, case_id):
    r1, c1 = draft(db, users["officer"], case_id)
    r2, c2 = draft(db, users["officer"], case_id)
    assert r1 == r2 and c1 and not c2
    r3, c3 = draft(db, users["officer"], case_id, reason=REASON + " — second sample")
    assert r3 != r1 and c3


def test_redraft_allowed_after_rejection(db, users, case_id):
    r1, _ = draft(db, users["officer"], case_id)
    with db.session() as s:
        ApprovalService(s).reject(users["supervisor"], r1)
    r2, created = draft(db, users["officer"], case_id)
    assert created and r2 != r1


def test_tampered_payload_is_refused(db, users, case_id):
    rid, _ = draft(db, users["officer"], case_id)
    with db.session() as s:
        s.execute(
            update(HoldRequest).where(HoldRequest.id == rid).values(container_id="MSCU1234565")
        )
    with db.session() as s, pytest.raises(ApprovalError, match="payload changed"):
        ApprovalService(s).approve(users["supervisor"], rid)


def test_expired_request_cannot_be_approved(db, users, case_id):
    rid, _ = draft(db, users["officer"], case_id)
    with db.session() as s:
        s.execute(
            update(HoldRequest)
            .where(HoldRequest.id == rid)
            .values(expires_at=utcnow() - timedelta(seconds=1))
        )
    with db.session() as s, pytest.raises(ApprovalError, match="expired"):
        ApprovalService(s).approve(users["supervisor"], rid)
    with db.session() as s:
        assert s.get(HoldRequest, rid).status == Status.EXPIRED.value


@pytest.mark.parametrize(
    "kw,err",
    [
        ({"container": "BAD123"}, "ISO 6346"),
        ({"reason": "short"}, "10-2000"),
    ],
)
def test_input_validation(db, users, case_id, kw, err):
    with pytest.raises(ApprovalError, match=err):
        draft(db, users["officer"], case_id, **kw)


def test_cannot_draft_on_someone_elses_case(db, users, case_id):
    with pytest.raises(NotFoundError):
        draft(db, users["officer2"], case_id)
    with pytest.raises(NotFoundError):
        draft(db, users["officer"], "no-such-case")


def test_get_visibility(db, users, case_id):
    rid, _ = draft(db, users["officer"], case_id)
    with db.session() as s:
        svc = ApprovalService(s)
        assert svc.get(users["officer"], rid).id == rid
        assert svc.get(users["supervisor"], rid).id == rid
        with pytest.raises(NotFoundError):
            svc.get(users["officer2"], rid)


def test_audit_chain_detects_tampering(db, users, case_id):
    rid, _ = draft(db, users["officer"], case_id)
    with db.session() as s:
        ApprovalService(s).approve(users["supervisor"], rid)
    with db.session() as s:
        first = s.query(AuditLog).order_by(AuditLog.id).first()
        first.actor_id = "someone-else"
    with db.session() as s:
        ok, bad = audit.verify_chain(s)
        assert not ok and bad == first.id
