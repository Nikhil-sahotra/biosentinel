"""Layer 11: retries, circuit breaker, fallback chain."""

import pytest

from biosentinel.llm.resilient import (
    BreakerState,
    CircuitBreaker,
    Provider,
    ResilientLLM,
    RetryPolicy,
)
from biosentinel.llm.types import (
    AllProvidersFailedError,
    ChatResponse,
    LLMAuthError,
    Message,
    NonRetryableLLMError,
    RetryableLLMError,
)
from tests.fakes import FakeClock, FakeLLM

MSG = [Message(role="user", content="hi")]


def provider(name, llm, clock=None, threshold=5, model=None):
    return Provider(
        name, llm, model or f"{name}-model", CircuitBreaker(threshold, 60, clock or FakeClock())
    )


def resilient(*providers, retries=2):
    return ResilientLLM(list(providers), RetryPolicy(max_retries=retries), sleep=lambda s: None)


# ------------------------------------------------------------------ breaker


def test_breaker_opens_after_threshold_then_half_opens():
    clock = FakeClock()
    b = CircuitBreaker(failure_threshold=3, recovery_s=60, clock=clock)
    for _ in range(2):
        b.record_failure()
    assert b.state is BreakerState.CLOSED
    b.record_failure()
    assert b.state is BreakerState.OPEN and not b.allow()
    clock.advance(60)
    assert b.state is BreakerState.HALF_OPEN
    assert b.allow() is True  # one probe
    assert b.allow() is False  # no second concurrent probe


def test_breaker_probe_success_closes_failure_reopens():
    clock = FakeClock()
    b = CircuitBreaker(1, 10, clock)
    b.record_failure()
    clock.advance(10)
    assert b.allow()
    b.record_failure()  # failed probe → open again, timer restarts
    assert b.state is BreakerState.OPEN
    clock.advance(10)
    assert b.allow()
    b.record_success()
    assert b.state is BreakerState.CLOSED and b.allow()


def test_success_resets_failure_count():
    b = CircuitBreaker(2, 10, FakeClock())
    b.record_failure()
    b.record_success()
    b.record_failure()
    assert b.state is BreakerState.CLOSED


def test_backoff_delay_is_bounded():
    p = RetryPolicy(base_delay_s=0.5, max_delay_s=2)
    for attempt in range(1, 10):
        assert 0 <= p.delay(attempt) <= 2


# ------------------------------------------------------------------ chat


def test_primary_success_no_fallback():
    a = FakeLLM([ChatResponse(content="A")])
    b = FakeLLM()
    out = resilient(provider("a", a), provider("b", b)).chat(MSG)
    assert out.content == "A" and out.provider == "a"
    assert b.calls == []
    assert a.calls[0]["model"] == "a-model"


def test_retries_transient_then_succeeds():
    a = FakeLLM([RetryableLLMError("503"), ChatResponse(content="A")])
    out = resilient(provider("a", a)).chat(MSG)
    assert out.content == "A" and len(a.calls) == 2


def test_falls_back_after_retries_exhausted():
    a = FakeLLM([RetryableLLMError("x")] * 3)
    b = FakeLLM([ChatResponse(content="B")])
    out = resilient(provider("a", a), provider("b", b)).chat(MSG)
    assert out.content == "B" and out.provider == "b"
    assert len(a.calls) == 3  # 1 + 2 retries


def test_fallback_receives_identical_messages_and_tools():
    """The twist: the fallback must get the same prompt/RAG/tools as the primary."""
    a = FakeLLM([RetryableLLMError("x")])
    b = FakeLLM([ChatResponse(content="B")])
    tools = [{"type": "function", "function": {"name": "t"}}]
    resilient(provider("a", a), provider("b", b), retries=0).chat(MSG, tools=tools)
    assert b.calls[0]["messages"] == a.calls[0]["messages"]
    assert b.calls[0]["tools"] == a.calls[0]["tools"] == tools


def test_non_retryable_error_is_raised_without_fallback():
    a = FakeLLM([NonRetryableLLMError("400 bad request")])
    b = FakeLLM()
    with pytest.raises(NonRetryableLLMError):
        resilient(provider("a", a), provider("b", b)).chat(MSG)
    assert b.calls == []


def test_auth_error_skips_to_next_provider_without_retry():
    a = FakeLLM([LLMAuthError("401")])
    b = FakeLLM([ChatResponse(content="B")])
    out = resilient(provider("a", a), provider("b", b)).chat(MSG)
    assert out.content == "B" and len(a.calls) == 1


def test_all_fail_raises_all_providers_failed():
    a = FakeLLM([RetryableLLMError("x")] * 3)
    b = FakeLLM([RetryableLLMError("y")] * 3)
    with pytest.raises(AllProvidersFailedError):
        resilient(provider("a", a), provider("b", b)).chat(MSG)


def test_open_circuit_skips_provider_entirely():
    clock = FakeClock()
    a = FakeLLM([RetryableLLMError("x")] * 10)
    b = FakeLLM([ChatResponse(content="B1"), ChatResponse(content="B2")])
    llm = resilient(provider("a", a, clock, threshold=1), provider("b", b), retries=0)
    assert llm.chat(MSG).content == "B1"  # a fails once → circuit opens
    assert llm.chat(MSG).content == "B2"  # a is skipped
    assert len(a.calls) == 1


def test_router_model_goes_first():
    a = FakeLLM()
    b = FakeLLM([ChatResponse(content="small")])
    out = resilient(provider("a", a), provider("b", b, model="small")).chat(MSG, model="small")
    assert out.content == "small" and a.calls == []


# ------------------------------------------------------------------ stream


def test_stream_falls_back_before_first_token():
    a = FakeLLM(stream_script=[RetryableLLMError("down")])
    b = FakeLLM(stream_script=[["he", "llo"]])
    assert list(resilient(provider("a", a), provider("b", b)).stream(MSG)) == ["he", "llo"]


def test_stream_does_not_switch_provider_mid_answer():
    a = FakeLLM(stream_script=[["partial", RetryableLLMError("cut")]])
    b = FakeLLM(stream_script=[["other"]])
    out = []
    with pytest.raises(RetryableLLMError):
        for d in resilient(provider("a", a), provider("b", b)).stream(MSG):
            out.append(d)
    assert out == ["partial"]
    assert len(b.calls) == 0


def test_stream_all_fail():
    a = FakeLLM(stream_script=[RetryableLLMError("down")])
    with pytest.raises(AllProvidersFailedError):
        list(resilient(provider("a", a)).stream(MSG))


def test_requires_a_provider():
    with pytest.raises(ValueError):
        ResilientLLM([])
