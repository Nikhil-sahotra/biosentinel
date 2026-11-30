"""Layer 11: timeouts (in the client), retries with backoff, circuit breakers, fallback chain.

`ResilientLLM` implements the same `LLMClient` protocol as a single provider, and it sits
*under* the pipeline. So whichever provider answers, the request already went through the same
prompt, RAG, guardrails and RBAC — the "fallback had none of it" failure can't happen.

Circuit state here is per process. With several API replicas each keeps its own breaker; that
is acceptable (each replica independently stops hammering a dead provider). A shared Redis
breaker is a drop-in later via the `CircuitBreaker` interface.
"""

from __future__ import annotations

import logging
import random
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from enum import Enum
from typing import Any

from biosentinel.llm.types import (
    AllProvidersFailedError,
    ChatResponse,
    LLMAuthError,
    LLMClient,
    Message,
    NonRetryableLLMError,
    RetryableLLMError,
)

log = logging.getLogger(__name__)


class BreakerState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    """Classic closed → open → half-open breaker. Thread-safe. Clock is injectable for tests."""

    def __init__(
        self,
        failure_threshold: int = 5,
        recovery_s: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.failure_threshold = failure_threshold
        self.recovery_s = recovery_s
        self._clock = clock
        self._failures = 0
        self._opened_at: float | None = None
        self._probe_in_flight = False
        self._lock = threading.Lock()

    @property
    def state(self) -> BreakerState:
        with self._lock:
            return self._state_unlocked()

    def _state_unlocked(self) -> BreakerState:
        if self._opened_at is None:
            return BreakerState.CLOSED
        if self._clock() - self._opened_at >= self.recovery_s:
            return BreakerState.HALF_OPEN
        return BreakerState.OPEN

    def allow(self) -> bool:
        """May a request go through right now? In half-open, only one probe at a time."""
        with self._lock:
            state = self._state_unlocked()
            if state is BreakerState.CLOSED:
                return True
            if state is BreakerState.HALF_OPEN and not self._probe_in_flight:
                self._probe_in_flight = True
                return True
            return False

    def record_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._opened_at = None
            self._probe_in_flight = False

    def record_failure(self) -> None:
        with self._lock:
            self._failures += 1
            if self._probe_in_flight or self._failures >= self.failure_threshold:
                self._opened_at = self._clock()  # (re)open
            self._probe_in_flight = False


@dataclass
class RetryPolicy:
    max_retries: int = 2
    base_delay_s: float = 0.5
    max_delay_s: float = 8.0

    def delay(self, attempt: int) -> float:
        """Exponential backoff with full jitter (attempt starts at 1)."""
        cap = min(self.max_delay_s, self.base_delay_s * (2 ** (attempt - 1)))
        return random.uniform(0, cap)  # noqa: S311 - jitter, not crypto


@dataclass
class Provider:
    name: str
    client: LLMClient
    model: str
    breaker: CircuitBreaker


class ResilientLLM:
    """Try providers in order; retry transient errors; skip circuit-open providers."""

    def __init__(
        self,
        providers: list[Provider],
        retry: RetryPolicy | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not providers:
            raise ValueError("at least one provider is required")
        self.providers = providers
        self.retry = retry or RetryPolicy()
        self._sleep = sleep

    def chat(
        self,
        messages: list[Message],
        *,
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        temperature: float = 0.1,
    ) -> ChatResponse:
        errors: list[str] = []
        for p in self._ordered(model):
            if not p.breaker.allow():
                errors.append(f"{p.name}: circuit open")
                continue
            for attempt in range(self.retry.max_retries + 1):
                try:
                    resp = p.client.chat(
                        messages, tools=tools, model=p.model, temperature=temperature
                    )
                except LLMAuthError as e:
                    # Config problem on this provider: count it, move on to the next.
                    p.breaker.record_failure()
                    errors.append(f"{p.name}: auth: {e}")
                    break
                except NonRetryableLLMError:
                    # Our request is bad; another provider will reject it too.
                    p.breaker.record_success()  # the provider itself is healthy
                    raise
                except RetryableLLMError as e:
                    errors.append(f"{p.name}#{attempt + 1}: {e}")
                    if attempt < self.retry.max_retries:
                        self._sleep(self.retry.delay(attempt + 1))
                        continue
                    p.breaker.record_failure()
                    break
                else:
                    p.breaker.record_success()
                    resp.provider = p.name
                    if p is not self.providers[0]:
                        log.warning("llm.fallback_used", extra={"provider": p.name})
                    return resp
        raise AllProvidersFailedError("; ".join(errors))

    def stream(
        self,
        messages: list[Message],
        *,
        model: str | None = None,
        temperature: float = 0.1,
    ) -> Iterator[str]:
        """Fail over only *before* the first token; once text is on screen we never restart
        on another provider (that would show the user two different answers glued together)."""
        errors: list[str] = []
        for p in self._ordered(model):
            if not p.breaker.allow():
                errors.append(f"{p.name}: circuit open")
                continue
            started = False
            try:
                for delta in p.client.stream(messages, model=p.model, temperature=temperature):
                    started = True
                    yield delta
            except (RetryableLLMError, LLMAuthError) as e:
                p.breaker.record_failure()
                if started:
                    raise
                errors.append(f"{p.name}: {e}")
                continue
            p.breaker.record_success()
            return
        raise AllProvidersFailedError("; ".join(errors))

    def _ordered(self, model: str | None) -> list[Provider]:
        """A requested model (from the router) goes first; the rest stay as fallbacks."""
        if model is None:
            return list(self.providers)
        first = [p for p in self.providers if p.model == model][:1]
        return first + [p for p in self.providers if p not in first]
