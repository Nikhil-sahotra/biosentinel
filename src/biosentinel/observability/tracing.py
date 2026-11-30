"""Layer 12: lightweight request tracing + structured JSON logs.

One trace per request with timed spans (guardrail, cache, retrieval, llm, tool, ...).
Span names follow OpenTelemetry style so an OTel/Langfuse exporter can replace the sink later.
All attribute strings are PII-redacted before they leave the process.
"""

from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from typing import Any

from biosentinel.guardrails.pii import redact

log = logging.getLogger("biosentinel.trace")


def _clean(value: Any) -> Any:
    if isinstance(value, str):
        return redact(value)[:2000]
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_clean(v) for v in value]
    return value


@dataclass
class Span:
    name: str
    start_ms: float
    duration_ms: float = 0.0
    attrs: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


@dataclass
class Trace:
    trace_id: str
    user_id: str
    case_id: str | None
    spans: list[Span] = field(default_factory=list)
    attrs: dict[str, Any] = field(default_factory=dict)
    _t0: float = field(default_factory=time.perf_counter, repr=False)

    @contextmanager
    def span(self, name: str, **attrs: Any) -> Iterator[Span]:
        start = time.perf_counter()
        sp = Span(name, round((start - self._t0) * 1000, 2), attrs=_clean(attrs))
        self.spans.append(sp)
        try:
            yield sp
        except Exception as e:
            sp.error = type(e).__name__
            raise
        finally:
            sp.duration_ms = round((time.perf_counter() - start) * 1000, 2)
            sp.attrs = _clean(sp.attrs)

    def set(self, **attrs: Any) -> None:
        self.attrs.update(_clean(attrs))

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("_t0", None)
        d["total_ms"] = round((time.perf_counter() - self._t0) * 1000, 2)
        return d


class Tracer:
    def __init__(
        self, keep_last: int = 500, exporter: Callable[[dict[str, Any]], None] | None = None
    ) -> None:
        self._recent: deque[dict[str, Any]] = deque(maxlen=keep_last)
        self._lock = threading.Lock()
        self._exporter = exporter

    def start(self, user_id: str, case_id: str | None = None) -> Trace:
        return Trace(uuid.uuid4().hex, user_id, case_id)

    def finish(self, trace: Trace) -> dict[str, Any]:
        data = trace.to_dict()
        with self._lock:
            self._recent.append(data)
        log.info(json.dumps({"event": "trace", **data}, default=str))
        if self._exporter:
            try:
                self._exporter(data)
            except Exception:  # an exporter outage must never break a request
                log.exception("trace exporter failed")
        return data

    def recent(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._recent)[-limit:][::-1]

    def get(self, trace_id: str) -> dict[str, Any] | None:
        with self._lock:
            return next((t for t in self._recent if t["trace_id"] == trace_id), None)
