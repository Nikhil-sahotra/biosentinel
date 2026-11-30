"""Layer 5: case-scoped conversation memory + context window budgeting."""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from biosentinel.auth.rbac import NotFoundError, Permission, Principal, require
from biosentinel.db import Case, CaseSummary, MessageRow
from biosentinel.llm.types import Message


class CaseStore:
    def __init__(self, session: Session) -> None:
        self.s = session

    def create(self, actor: Principal, title: str) -> Case:
        require(actor, Permission.CASE_READ_OWN)
        title = title.strip()[:200] or "Untitled inspection"
        case = Case(owner_id=actor.user_id, title=title)
        self.s.add(case)
        self.s.flush()
        return case

    def get(self, actor: Principal, case_id: str) -> Case:
        """404 (not 403) for other people's cases, so case ids can't be probed."""
        case = self.s.get(Case, case_id)
        if case is None:
            raise NotFoundError("case not found")
        if case.owner_id == actor.user_id and actor.can(Permission.CASE_READ_OWN):
            return case
        if actor.can(Permission.CASE_READ_ALL):
            return case
        raise NotFoundError("case not found")

    def list(self, actor: Principal, limit: int = 50) -> list[Case]:
        q = select(Case).order_by(Case.created_at.desc()).limit(limit)
        if not actor.can(Permission.CASE_READ_ALL):
            require(actor, Permission.CASE_READ_OWN)
            q = q.where(Case.owner_id == actor.user_id)
        return list(self.s.scalars(q))

    def add_message(self, case_id: str, role: str, content: str) -> MessageRow:
        row = MessageRow(case_id=case_id, role=role, content=content)
        self.s.add(row)
        self.s.flush()
        return row

    def messages(self, case_id: str, limit: int | None = None) -> list[MessageRow]:
        q = select(MessageRow).where(MessageRow.case_id == case_id)
        if limit is None:
            return list(self.s.scalars(q.order_by(MessageRow.id)))
        rows = list(self.s.scalars(q.order_by(MessageRow.id.desc()).limit(limit)))
        return rows[::-1]

    def summary(self, case_id: str) -> CaseSummary | None:
        return self.s.get(CaseSummary, case_id)

    def set_summary(self, case_id: str, text: str, upto_message_id: int) -> None:
        row = self.s.get(CaseSummary, case_id)
        if row is None:
            self.s.add(CaseSummary(case_id=case_id, summary=text, upto_message_id=upto_message_id))
        else:
            row.summary, row.upto_message_id = text, upto_message_id
        self.s.flush()


def build_context(
    system_prompt: str,
    history: list[MessageRow],
    new_message: str,
    *,
    summary: str | None = None,
    max_turns: int = 10,
    char_budget: int = 24_000,
) -> list[Message]:
    """[system, summary?, recent turns (newest kept first), new message] within a char budget.

    The system prompt and the new message are never dropped; old turns are dropped first.
    """
    head = [Message(role="system", content=system_prompt)]
    if summary:
        head.append(
            Message(
                role="system", content=f"Summary of earlier conversation in this case:\n{summary}"
            )
        )
    tail = [Message(role="user", content=new_message)]
    used = sum(len(m.content or "") for m in head + tail)

    kept: list[Message] = []
    for row in reversed(history[-max_turns * 2 :]):
        if row.role not in ("user", "assistant"):
            continue
        cost = len(row.content)
        if used + cost > char_budget:
            break
        kept.append(Message(role=row.role, content=row.content))
        used += cost
    return head + kept[::-1] + tail


def needs_summary(history: list[MessageRow], max_turns: int, summarised_upto: int) -> bool:
    unsummarised = [m for m in history if m.id > summarised_upto]
    return len(unsummarised) > max_turns * 2 + 4
