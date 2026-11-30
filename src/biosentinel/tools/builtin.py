"""The BioSentinel tools. Services come from ToolContext, never from model arguments."""

from __future__ import annotations

from typing import Any

from biosentinel.approvals.service import ApprovalError, ApprovalService
from biosentinel.auth.rbac import Permission
from biosentinel.db import Database
from biosentinel.guardrails.checks import looks_like_injection
from biosentinel.memory.store import CaseStore
from biosentinel.rag.retriever import Retriever
from biosentinel.tools.base import Tool, ToolContext, ToolError, ToolKind, ToolRegistry


def _search_rules(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    retriever: Retriever = ctx.services["retriever"]
    query = args["query"]
    if args.get("commodity"):
        query = f"{args['commodity']} {query}"
    results = []
    for hit in retriever.search(query):
        if looks_like_injection(hit.chunk.text):
            continue  # indirect prompt injection in a document: drop it (and it gets logged)
        ctx.retrieved[hit.chunk.id] = hit.chunk
        results.append(
            {
                "id": hit.chunk.id,
                "title": hit.chunk.title,
                "section": hit.chunk.section,
                "url": hit.chunk.url,
                "score": round(hit.score, 3),
                "text": hit.chunk.text,
            }
        )
    if not results:
        return {"results": [], "note": "No relevant guidance found. Say you don't know."}
    return {"results": results}


def _create_hold_request(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    db: Database = ctx.services["db"]
    evidence = list(args.get("evidence_ids", []))
    try:
        # Short, dedicated unit of work: no DB connection is held while the model thinks.
        with db.session() as s:
            svc = ApprovalService(s, ctx.services.get("approval_ttl_s", 24 * 3600))
            req, created = svc.create_hold(
                ctx.principal, ctx.case_id, args["container_id"], args["reason"], evidence
            )
    except ApprovalError as e:
        raise ToolError(str(e)) from e
    if req.id not in ctx.pending_requests:
        ctx.pending_requests.append(req.id)
    return {
        "status": "pending_approval",
        "request_id": req.id,
        "container_id": req.container_id,
        "duplicate": not created,
        "message": "Draft created. A supervisor must approve it. No hold has been placed.",
    }


def _get_case_history(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    db: Database = ctx.services["db"]
    with db.session() as s:
        store = CaseStore(s)
        store.get(ctx.principal, ctx.case_id)  # access check
        rows = store.messages(ctx.case_id, limit=min(int(args.get("limit", 10)), 20))
        return {"messages": [{"role": r.role, "content": r.content[:500]} for r in rows]}


def default_registry() -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(
        Tool(
            name="search_rules",
            description="Search Australian biosecurity import guidance. Returns passages with ids "
            "to cite as [id].",
            kind=ToolKind.READ,
            permission=Permission.RULES_READ,
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "minLength": 2, "maxLength": 300},
                    "commodity": {"type": "string", "maxLength": 100},
                },
                "required": ["query"],
                "additionalProperties": False,
            },
            handler=_search_rules,
        )
    )
    reg.register(
        Tool(
            name="create_hold_request",
            description="DRAFT a container hold request for supervisor approval. Does not place "
            "a hold. Container id must be ISO 6346 (e.g. CSQU3054383).",
            kind=ToolKind.WRITE,
            permission=Permission.HOLD_DRAFT,
            parameters={
                "type": "object",
                "properties": {
                    "container_id": {"type": "string", "pattern": "^[A-Za-z]{4}[0-9]{7}$"},
                    "reason": {"type": "string", "minLength": 10, "maxLength": 2000},
                    "evidence_ids": {
                        "type": "array",
                        "items": {"type": "string", "maxLength": 64},
                        "maxItems": 20,
                    },
                },
                "required": ["container_id", "reason"],
                "additionalProperties": False,
            },
            handler=_create_hold_request,
        )
    )
    reg.register(
        Tool(
            name="get_case_history",
            description="Get recent messages in the current inspection case.",
            kind=ToolKind.READ,
            permission=Permission.CASE_READ_OWN,
            parameters={
                "type": "object",
                "properties": {"limit": {"type": "integer", "minimum": 1, "maximum": 20}},
                "additionalProperties": False,
            },
            handler=_get_case_history,
        )
    )
    return reg
