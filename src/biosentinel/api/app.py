"""HTTP API (FastAPI). Stateless: all state lives in the database, so it scales horizontally
behind a load balancer (per-process cache/breaker/rate-limit state is a documented trade-off;
move to Redis for strict cross-replica limits).
"""

import json
import logging
import threading
import time
from collections import defaultdict, deque
from collections.abc import Iterator
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer, OAuth2PasswordRequestForm
from pydantic import BaseModel, Field
from sqlalchemy import text

from biosentinel.approvals import audit
from biosentinel.approvals.service import ApprovalError, ApprovalService
from biosentinel.auth.rbac import (
    NotFoundError,
    Permission,
    PermissionDeniedError,
    Principal,
    require,
)
from biosentinel.auth.security import AuthError, TokenService, UserService
from biosentinel.bootstrap import Container
from biosentinel.db import HoldRequest
from biosentinel.memory.store import CaseStore

log = logging.getLogger(__name__)


# ------------------------------------------------------------------ schemas


class TokenOut(BaseModel):
    access_token: str
    token_type: str = "bearer"  # noqa: S105 - OAuth2 token type, not a secret
    expires_in: int


class CaseIn(BaseModel):
    title: str = Field(min_length=1, max_length=200)


class CaseOut(BaseModel):
    id: str
    title: str
    owner_id: str


class MessageIn(BaseModel):
    content: str = Field(min_length=1, max_length=8000)  # pipeline enforces the real limit


class DecisionIn(BaseModel):
    note: str = Field(default="", max_length=2000)


def _hold_out(r: HoldRequest) -> dict[str, Any]:
    return {
        "id": r.id,
        "case_id": r.case_id,
        "container_id": r.container_id,
        "reason": r.reason,
        "evidence": r.evidence,
        "status": r.status,
        "drafted_by": r.drafted_by,
        "decided_by": r.decided_by,
        "created_at": r.created_at.isoformat(),
        "expires_at": r.expires_at.isoformat(),
        "payload_hash": r.payload_hash,
    }


# --------------------------------------------------------------- rate limit


class RateLimiter:
    """Sliding window per key. Per-process; use Redis for a global limit across replicas."""

    def __init__(self, limit: int, window_s: float = 60.0) -> None:
        self.limit, self.window = limit, window_s
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, key: str) -> None:
        now = time.monotonic()
        with self._lock:
            q = self._hits[key]
            while q and now - q[0] > self.window:
                q.popleft()
            if len(q) >= self.limit:
                raise HTTPException(
                    429, "rate limit exceeded", headers={"Retry-After": str(int(self.window))}
                )
            q.append(now)


# ---------------------------------------------------------------------- app


def create_app(container: Container) -> FastAPI:
    st = container.settings
    tokens = TokenService(st.jwt_secret.get_secret_value(), st.jwt_ttl_s, st.jwt_issuer)
    chat_limiter = RateLimiter(st.rate_limit_per_minute)
    login_limiter = RateLimiter(10)
    bearer = HTTPBearer(auto_error=False)

    app = FastAPI(
        title="BioSentinel",
        version="0.1.0",
        docs_url=None if st.env == "prod" else "/docs",
        openapi_url=None if st.env == "prod" else "/openapi.json",
    )

    # ---------------------------------------------------------- middleware

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        resp = await call_next(request)
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["X-Frame-Options"] = "DENY"
        resp.headers["Referrer-Policy"] = "no-referrer"
        resp.headers["Cache-Control"] = "no-store"
        if st.env == "prod":
            resp.headers["Strict-Transport-Security"] = "max-age=63072000; includeSubDomains"
        return resp

    # ------------------------------------------------------ error mapping

    @app.exception_handler(NotFoundError)
    async def _nf(_, e):
        return JSONResponse({"detail": str(e) or "not found"}, 404)

    @app.exception_handler(PermissionDeniedError)
    async def _pd(_, e):
        return JSONResponse({"detail": "forbidden"}, 403)

    @app.exception_handler(AuthError)
    async def _ae(_, e):
        return JSONResponse({"detail": str(e)}, 401, headers={"WWW-Authenticate": "Bearer"})

    @app.exception_handler(ApprovalError)
    async def _ap(_, e):
        return JSONResponse({"detail": str(e)}, 409)

    @app.exception_handler(Exception)
    async def _unhandled(request: Request, e: Exception):
        log.exception("unhandled error on %s", request.url.path)
        return JSONResponse({"detail": "internal error"}, 500)

    # ------------------------------------------------------------ auth dep

    def current(
        creds: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
    ) -> Principal:
        if creds is None or creds.scheme.lower() != "bearer":
            raise AuthError("missing bearer token")
        claims = tokens.decode(creds.credentials)
        with container.db.session() as s:
            return UserService(s).principal_for(claims["sub"])

    Auth = Annotated[Principal, Depends(current)]

    # -------------------------------------------------------------- routes

    @app.get("/healthz")
    def healthz():
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz():
        try:
            with container.db.session() as s:
                s.execute(text("SELECT 1"))
        except Exception:
            raise HTTPException(503, "database unavailable") from None
        return {
            "status": "ready",
            "index_version": container.pipeline.retriever.index_version,
            "prompt": container.pipeline.prompt.tag,
        }

    @app.post("/auth/token", response_model=TokenOut)
    def login(request: Request, form: Annotated[OAuth2PasswordRequestForm, Depends()]):
        login_limiter.check(f"{request.client.host if request.client else '?'}:{form.username}")
        with container.db.session() as s:
            user = UserService(s).authenticate(form.username, form.password)
            audit.append(s, user.id, "auth.login", "user", user.id)
            return TokenOut(access_token=tokens.issue(user), expires_in=st.jwt_ttl_s)

    @app.get("/me")
    def me(p: Auth):
        return {
            "user_id": p.user_id,
            "username": p.username,
            "role": p.role.value,
            "permissions": sorted(x.value for x in p.permissions),
        }

    @app.post("/cases", response_model=CaseOut, status_code=201)
    def create_case(body: CaseIn, p: Auth):
        with container.db.session() as s:
            c = CaseStore(s).create(p, body.title)
            return CaseOut(id=c.id, title=c.title, owner_id=c.owner_id)

    @app.get("/cases", response_model=list[CaseOut])
    def list_cases(p: Auth):
        with container.db.session() as s:
            return [
                CaseOut(id=c.id, title=c.title, owner_id=c.owner_id) for c in CaseStore(s).list(p)
            ]

    @app.get("/cases/{case_id}/messages")
    def get_messages(case_id: str, p: Auth):
        with container.db.session() as s:
            store = CaseStore(s)
            store.get(p, case_id)
            return [
                {"role": m.role, "content": m.content, "at": m.created_at.isoformat()}
                for m in store.messages(case_id)
            ]

    @app.post("/cases/{case_id}/messages")
    def post_message(case_id: str, body: MessageIn, p: Auth):
        chat_limiter.check(p.user_id)
        return container.pipeline.handle(p, case_id, body.content).__dict__

    @app.post("/cases/{case_id}/messages/stream")
    def post_message_stream(case_id: str, body: MessageIn, p: Auth):
        chat_limiter.check(p.user_id)
        with container.db.session() as s:
            CaseStore(s).get(p, case_id)  # fail with 404 before opening the stream

        def events() -> Iterator[str]:
            try:
                for ev in container.pipeline.handle_stream(p, case_id, body.content):
                    yield f"data: {json.dumps(ev, default=str)}\n\n"
            except Exception:
                log.exception("stream failed")
                yield f"data: {json.dumps({'type': 'error', 'message': 'internal error'})}\n\n"

        return StreamingResponse(
            events(), media_type="text/event-stream", headers={"X-Accel-Buffering": "no"}
        )

    # ----------------------------------------------------------- approvals

    @app.get("/approvals")
    def pending(p: Auth):
        with container.db.session() as s:
            return [_hold_out(r) for r in ApprovalService(s, st.approval_ttl_s).list_pending(p)]

    @app.get("/approvals/{request_id}")
    def get_request(request_id: str, p: Auth):
        with container.db.session() as s:
            return _hold_out(ApprovalService(s, st.approval_ttl_s).get(p, request_id))

    @app.post("/approvals/{request_id}/approve")
    def approve(request_id: str, body: DecisionIn, p: Auth):
        with container.db.session() as s:
            return _hold_out(
                ApprovalService(s, st.approval_ttl_s).approve(p, request_id, body.note)
            )

    @app.post("/approvals/{request_id}/reject")
    def reject(request_id: str, body: DecisionIn, p: Auth):
        with container.db.session() as s:
            return _hold_out(ApprovalService(s, st.approval_ttl_s).reject(p, request_id, body.note))

    # ------------------------------------------------------- observability

    @app.get("/audit/verify")
    def audit_verify(p: Auth):
        require(p, Permission.AUDIT_READ)
        with container.db.session() as s:
            ok, bad = audit.verify_chain(s)
        return {"ok": ok, "first_bad_row": bad}

    @app.get("/traces")
    def traces(p: Auth, limit: int = 50):
        require(p, Permission.AUDIT_READ)
        return container.tracer.recent(min(limit, 200))

    return app


def build_default_app() -> FastAPI:  # pragma: no cover - used by `uvicorn --factory`
    from biosentinel.bootstrap import build_container
    from biosentinel.config import get_settings

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    return create_app(build_container(get_settings()))
