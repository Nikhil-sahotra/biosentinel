"""Layer 10 (semantic cache) and Layer 12 (tracing)."""

import pytest

from biosentinel.cache.semantic import SemanticCache
from biosentinel.observability.tracing import Tracer
from biosentinel.rag.embeddings import HashingEmbedder
from tests.fakes import FakeClock

SCOPE = ("officer", "v1-abc", "idx1")


def make(clock=None, **kw):
    return SemanticCache(HashingEmbedder(), clock=clock or FakeClock(), **kw)


def test_exact_and_normalised_hit():
    c = make()
    c.put(SCOPE, "Do mangoes need a permit?", "Yes [c1]", [{"id": "c1"}])
    assert c.get(SCOPE, "do  MANGOES need a permit?").answer == "Yes [c1]"


def test_near_duplicate_hit_and_different_question_miss():
    c = make(threshold=0.8)
    c.put(SCOPE, "do fresh mangoes need an import permit", "Yes", [])
    assert c.get(SCOPE, "do fresh mangoes need an import permit?") is not None
    assert c.get(SCOPE, "is timber packaging required to be fumigated") is None


def test_scope_isolation_role_prompt_index():
    c = make()
    c.put(SCOPE, "q one here", "A", [])
    assert c.get(("supervisor", "v1-abc", "idx1"), "q one here") is None
    assert c.get(("officer", "v2-def", "idx1"), "q one here") is None
    assert c.get(("officer", "v1-abc", "idx2"), "q one here") is None


def test_ttl_expiry():
    clock = FakeClock()
    c = make(clock, ttl_s=10)
    c.put(SCOPE, "question text", "A", [])
    clock.advance(9)
    assert c.get(SCOPE, "question text") is not None
    clock.advance(2)
    assert c.get(SCOPE, "question text") is None


def test_lru_eviction():
    c = make(max_entries_per_scope=2)
    c.put(SCOPE, "first question", "1", [])
    c.put(SCOPE, "second question", "2", [])
    c.get(SCOPE, "first question")  # touch → most recent
    c.put(SCOPE, "third question", "3", [])
    assert c.get(SCOPE, "second question") is None
    assert c.get(SCOPE, "first question").answer == "1"


def test_trace_spans_timing_errors_and_redaction():
    exported = []
    tr = Tracer(keep_last=2, exporter=exported.append)
    t = tr.start("u1", "case1")
    with t.span("guardrail.input", text="mail jane@example.com") as sp:
        sp.attrs["verdict"] = "ok"
    with pytest.raises(ValueError), t.span("llm.chat"):
        raise ValueError("boom")
    t.set(status="ok")
    data = tr.finish(t)
    assert [s["name"] for s in data["spans"]] == ["guardrail.input", "llm.chat"]
    assert data["spans"][0]["attrs"]["text"] == "mail [EMAIL]"
    assert data["spans"][1]["error"] == "ValueError"
    assert data["total_ms"] >= 0 and exported == [data]
    assert tr.get(t.trace_id) == data


def test_tracer_keeps_last_n_and_survives_exporter_failure():
    def bad(_):
        raise RuntimeError("exporter down")

    tr = Tracer(keep_last=2, exporter=bad)
    ids = []
    for _ in range(3):
        t = tr.start("u")
        tr.finish(t)
        ids.append(t.trace_id)
    assert [x["trace_id"] for x in tr.recent()] == ids[:0:-1]
