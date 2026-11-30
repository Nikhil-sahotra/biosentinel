"""Layer 5: case store access control and context budgeting."""

import pytest

from biosentinel.auth.rbac import NotFoundError
from biosentinel.db import MessageRow
from biosentinel.memory.store import CaseStore, build_context, needs_summary


def rows(n):
    return [
        MessageRow(
            id=i + 1, case_id="c", role="user" if i % 2 == 0 else "assistant", content=f"m{i}"
        )
        for i in range(n)
    ]


def test_case_access_rules(db, users):
    with db.session() as s:
        store = CaseStore(s)
        case = store.create(users["officer"], "  Grain  ")
        assert case.title == "Grain"
        assert store.get(users["officer"], case.id).id == case.id
        assert store.get(users["supervisor"], case.id).id == case.id
        for who in ("officer2", "admin"):
            with pytest.raises(NotFoundError):
                store.get(users[who], case.id)
        with pytest.raises(NotFoundError):
            store.get(users["officer"], "missing")
        store.create(users["officer2"], "Other")
        assert [c.title for c in store.list(users["officer"])] == ["Grain"]
        assert len(store.list(users["supervisor"])) == 2


def test_messages_and_summary(db, users):
    with db.session() as s:
        store = CaseStore(s)
        case = store.create(users["officer"], "x")
        for i in range(5):
            store.add_message(case.id, "user", f"m{i}")
        assert [m.content for m in store.messages(case.id, limit=2)] == ["m3", "m4"]
        assert len(store.messages(case.id)) == 5
        store.set_summary(case.id, "s1", 3)
        store.set_summary(case.id, "s2", 5)
        assert store.summary(case.id).summary == "s2"


def test_context_order_and_turn_limit():
    msgs = build_context("SYS", rows(30), "new?", summary="earlier", max_turns=2)
    assert msgs[0].role == "system" and msgs[0].content == "SYS"
    assert "earlier" in msgs[1].content
    assert [m.content for m in msgs[2:-1]] == ["m26", "m27", "m28", "m29"]
    assert msgs[-1].role == "user" and msgs[-1].content == "new?"


def test_context_budget_drops_oldest_but_keeps_system_and_question():
    history = [MessageRow(id=i, case_id="c", role="user", content="x" * 100) for i in range(10)]
    msgs = build_context("S" * 50, history, "Q" * 50, max_turns=10, char_budget=400)
    assert msgs[0].content == "S" * 50 and msgs[-1].content == "Q" * 50
    assert sum(len(m.content) for m in msgs) <= 400
    assert len(msgs) == 2 + 3


def test_tool_rows_are_not_replayed():
    history = [MessageRow(id=1, case_id="c", role="tool", content="raw tool output")]
    assert len(build_context("S", history, "Q")) == 2


def test_needs_summary():
    assert not needs_summary(rows(10), max_turns=5, summarised_upto=0)
    assert needs_summary(rows(20), max_turns=5, summarised_upto=0)
    assert not needs_summary(rows(20), max_turns=5, summarised_upto=10)
