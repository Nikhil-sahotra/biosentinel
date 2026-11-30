"""THE single entry point. Every model call — primary, small, fallback — goes through here,
so prompt, RAG, guardrails, RBAC and tracing can never be skipped (docs/PLAN.md §2).

    auth(case) → input guardrails → router → cache → context → agent loop (LLM ⇄ tools)
      → citation check → PII redaction → persist → trace
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from biosentinel.auth.rbac import Principal
from biosentinel.cache.semantic import SemanticCache
from biosentinel.config import Settings
from biosentinel.db import Database
from biosentinel.guardrails.checks import SentenceBuffer, check_citations, check_input
from biosentinel.guardrails.pii import Redactor
from biosentinel.llm.router import CANNED_GREETING, Tier, route
from biosentinel.llm.types import AllProvidersFailedError, LLMClient, LLMError, Message
from biosentinel.memory.store import CaseStore, build_context, needs_summary
from biosentinel.observability.tracing import Trace, Tracer
from biosentinel.prompts.registry import Prompt
from biosentinel.rag.chunking import Chunk
from biosentinel.rag.retriever import Retriever
from biosentinel.tools.base import ToolContext, ToolKind, ToolRegistry

log = logging.getLogger(__name__)

BLOCKED_REPLY = (
    "I can't help with that request. I can answer biosecurity import questions, "
    "triage inspection photos, and draft hold requests for supervisor approval."
)
UNVERIFIED_REPLY = (
    "I couldn't verify the sources for my answer, so I won't show it. "
    "Please check the guidance directly:"
)
STEP_LIMIT_REPLY = (
    "I couldn't complete this within the allowed number of steps. "
    "Please rephrase or break the request into smaller parts."
)
UNAVAILABLE_REPLY = (
    "The AI service is temporarily unavailable and no matching guidance was "
    "found. Please try again shortly or consult the guidance directly."
)


@dataclass
class Answer:
    text: str
    status: str  # ok | cached | blocked | degraded | unverified | step_limit | unavailable
    trace_id: str
    citations: list[dict[str, Any]] = field(default_factory=list)
    pending_requests: list[str] = field(default_factory=list)
    model_tier: str | None = None
    provider: str | None = None
    warnings: list[str] = field(default_factory=list)


class Pipeline:
    def __init__(
        self,
        *,
        settings: Settings,
        db: Database,
        llm: LLMClient,
        retriever: Retriever,
        tools: ToolRegistry,
        prompt: Prompt,
        tracer: Tracer,
        cache: SemanticCache | None = None,
        redactor: Redactor | None = None,
    ) -> None:
        self.settings = settings
        self.db = db
        self.llm = llm
        self.retriever = retriever
        self.tools = tools
        self.prompt = prompt
        self.tracer = tracer
        self.cache = cache
        self.redactor = redactor or Redactor()

    # ================================================================== public

    def handle(self, principal: Principal, case_id: str, message: str) -> Answer:
        trace = self.tracer.start(principal.user_id, case_id)
        trace.set(prompt=self.prompt.tag, index=self.retriever.index_version)
        try:
            answer = self._run(principal, case_id, message, trace)
            trace.set(status=answer.status, tier=answer.model_tier, provider=answer.provider)
            return answer
        except Exception as e:
            trace.set(status="error", error=type(e).__name__)
            raise
        finally:
            self.tracer.finish(trace)

    def handle_stream(
        self, principal: Principal, case_id: str, message: str
    ) -> Iterator[dict[str, Any]]:
        """Event stream for the UI: status → delta* → final.

        The answer is validated (citations, PII) *before* any text is released, then emitted
        sentence by sentence. Text is never shown and later retracted.
        """
        yield {"type": "status", "message": "Thinking…"}
        answer = self.handle(principal, case_id, message)
        buf = SentenceBuffer(self.redactor)
        for piece in buf.feed(answer.text):
            yield {"type": "delta", "text": piece}
        for piece in buf.flush():
            yield {"type": "delta", "text": piece}
        yield {"type": "final", "answer": answer.__dict__}

    # ================================================================= internal

    def _run(self, principal: Principal, case_id: str, message: str, trace: Trace) -> Answer:
        s = self.settings
        # 1 · authorisation for this case + load memory (short read-only session)
        with self.db.session() as sess:
            store = CaseStore(sess)
            store.get(principal, case_id)  # raises NotFoundError → 404
            history = store.messages(case_id, limit=s.history_turns * 2)
            summary_row = store.summary(case_id)
            summary = summary_row.summary if summary_row else None

        # 2 · input guardrails (before cache, before the model)
        with trace.span("guardrail.input") as sp:
            verdict = check_input(message, s.max_message_chars)
            sp.attrs["allowed"] = verdict.allowed
            sp.attrs["reasons"] = verdict.reasons
        user_text = self.redactor.redact(verdict.text).text  # minimise data sent/stored
        if not verdict.allowed:
            return self._finish(
                case_id,
                user_text,
                Answer(BLOCKED_REPLY, "blocked", trace.trace_id, warnings=verdict.reasons),
            )

        # 3 · router
        tier = route(user_text, history_turns=len(history))
        trace.set(route=tier.value)
        if tier is Tier.CANNED:
            return self._finish(
                case_id,
                user_text,
                Answer(CANNED_GREETING, "ok", trace.trace_id, model_tier=tier.value),
            )

        # 4 · cache: only first turn of a case (no conversational context to get wrong)
        scope = (principal.role.value, self.prompt.tag, self.retriever.index_version)
        cacheable = self.cache is not None and s.cache_enabled and not history
        if cacheable:
            with trace.span("cache.lookup") as sp:
                hit = self.cache.get(scope, user_text)
                sp.attrs["hit"] = hit is not None
            if hit:
                return self._finish(
                    case_id,
                    user_text,
                    Answer(
                        hit.answer,
                        "cached",
                        trace.trace_id,
                        citations=hit.citations,
                        model_tier=hit.meta.get("tier"),
                    ),
                )

        # 5 · context
        messages = build_context(
            self.prompt.text,
            history,
            user_text,
            summary=summary,
            max_turns=s.history_turns,
            char_budget=s.context_char_budget,
        )

        # 6 · agent loop
        ctx = ToolContext(
            principal,
            case_id,
            {"retriever": self.retriever, "db": self.db, "approval_ttl_s": s.approval_ttl_s},
        )
        model = s.model_large if tier is Tier.LARGE else s.model_small
        try:
            final, provider, used_write, steps_ok = self._agent_loop(messages, ctx, model, trace)
        except AllProvidersFailedError as e:
            log.error("llm.all_providers_failed: %s", e)
            return self._finish(case_id, user_text, self._degraded(user_text, trace))

        if not steps_ok:
            return self._finish(
                case_id,
                user_text,
                Answer(
                    STEP_LIMIT_REPLY,
                    "step_limit",
                    trace.trace_id,
                    pending_requests=ctx.pending_requests,
                    model_tier=tier.value,
                    provider=provider,
                ),
            )

        # 7 · output guardrails: citations must reference retrieved chunks; redact PII
        with trace.span("guardrail.output") as sp:
            report = check_citations(final, ctx.retrieved.keys())
            sp.attrs.update(cited=report.cited, unknown=report.unknown)
            red = self.redactor.redact(final)
            sp.attrs["pii_redacted"] = red.found
        citations = [_cite(ctx.retrieved[c]) for c in report.cited if c in ctx.retrieved]
        warnings: list[str] = []
        if not report.ok:
            fallback = [_cite(c) for c in ctx.retrieved.values()][:5]
            text = UNVERIFIED_REPLY + "".join(
                f"\n- {c['title']} — {c['section']} [{c['id']}]" for c in fallback
            )
            return self._finish(
                case_id,
                user_text,
                Answer(
                    text,
                    "unverified",
                    trace.trace_id,
                    citations=fallback,
                    pending_requests=ctx.pending_requests,
                    model_tier=tier.value,
                    provider=provider,
                    warnings=["unknown_citations"],
                ),
            )
        if ctx.retrieved and not report.has_citations and not used_write:
            warnings.append("uncited_answer")

        answer = Answer(
            red.text,
            "ok",
            trace.trace_id,
            citations=citations,
            pending_requests=ctx.pending_requests,
            model_tier=tier.value,
            provider=provider,
            warnings=warnings,
        )

        # 8 · cache store: rules-only, cited, no side effects
        if cacheable and not used_write and report.has_citations and not ctx.pending_requests:
            self.cache.put(scope, user_text, answer.text, citations, tier=tier.value)

        return self._finish(case_id, user_text, answer)

    def _agent_loop(
        self, messages: list[Message], ctx: ToolContext, model: str, trace: Trace
    ) -> tuple[str, str | None, bool, bool]:
        specs = self.tools.specs_for(ctx.principal)
        provider = None
        used_write = False
        for step in range(self.settings.max_agent_steps):
            with trace.span("llm.chat", step=step, model=model) as sp:
                resp = self.llm.chat(messages, tools=specs or None, model=model)
                provider = resp.provider
                sp.attrs.update(
                    provider=resp.provider,
                    finish=resp.finish_reason,
                    prompt_tokens=resp.usage.prompt_tokens,
                    completion_tokens=resp.usage.completion_tokens,
                    tool_calls=[tc.name for tc in resp.tool_calls],
                )
            if not resp.tool_calls:
                return (resp.content or "").strip(), provider, used_write, True
            messages.append(
                Message(role="assistant", content=resp.content, tool_calls=resp.tool_calls)
            )
            for call in resp.tool_calls:
                with trace.span("tool.call", tool=call.name) as sp:
                    result = self.tools.execute(ctx, call)
                    sp.attrs["ok"] = result.ok
                tool = self.tools.get(call.name)
                if tool and tool.kind is ToolKind.WRITE and result.ok:
                    used_write = True
                messages.append(
                    Message(
                        role="tool",
                        tool_call_id=call.id,
                        name=call.name,
                        content=result.to_model_content(),
                    )
                )
        return "", provider, used_write, False

    def _degraded(self, question: str, trace: Trace) -> Answer:
        """No LLM available: still grounded — show the best matching passages with citations."""
        with trace.span("rag.degraded"):
            hits = self.retriever.search(question, k=3)
        if not hits:
            return Answer(UNAVAILABLE_REPLY, "unavailable", trace.trace_id)
        lines = ["The AI summary is temporarily unavailable. The most relevant guidance is:"]
        for h in hits:
            snippet = h.chunk.text[:400].rstrip() + ("…" if len(h.chunk.text) > 400 else "")
            lines.append(f"\n**{h.chunk.title} — {h.chunk.section}** [{h.chunk.id}]\n{snippet}")
        return Answer(
            self.redactor.redact("\n".join(lines)).text,
            "degraded",
            trace.trace_id,
            citations=[_cite(h.chunk) for h in hits],
        )

    def _finish(self, case_id: str, user_text: str, answer: Answer) -> Answer:
        """Persist the turn (both sides PII-redacted) and summarise long cases."""
        with self.db.session() as sess:
            store = CaseStore(sess)
            store.add_message(case_id, "user", user_text)
            store.add_message(case_id, "assistant", answer.text)
        self._maybe_summarise(case_id)
        return answer

    def _maybe_summarise(self, case_id: str) -> None:
        s = self.settings
        with self.db.session() as sess:
            store = CaseStore(sess)
            rows = store.messages(case_id)
            current = store.summary(case_id)
            upto = current.upto_message_id if current else 0
            if not needs_summary(rows, s.history_turns, upto):
                return
            older = [r for r in rows[: -s.history_turns * 2] if r.id > upto]
            if not older:
                return
            transcript = "\n".join(f"{r.role}: {r.content}" for r in older)
            prev = current.summary if current else ""
        try:
            resp = self.llm.chat(
                [
                    Message(
                        role="system",
                        content="Summarise this biosecurity inspection "
                        "conversation in under 150 words. Keep container ids, commodities, "
                        "findings and decisions. Do not add facts.",
                    ),
                    Message(
                        role="user",
                        content=f"Previous summary:\n{prev}\n\nNew turns:\n{transcript}",
                    ),
                ],
                model=s.model_small,
            )
        except LLMError:
            log.warning("summary.failed case=%s", case_id)  # non-fatal; retry next turn
            return
        if resp.content:
            with self.db.session() as sess:
                CaseStore(sess).set_summary(
                    case_id, self.redactor.redact(resp.content).text, older[-1].id
                )


def _cite(chunk: Chunk) -> dict[str, Any]:
    return {"id": chunk.id, "title": chunk.title, "section": chunk.section, "url": chunk.url}
