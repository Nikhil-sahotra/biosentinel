"""Shared test doubles."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from biosentinel.llm.types import ChatResponse, Message


class FakeLLM:
    """Scripted LLM. Each item in `script` is a ChatResponse to return or an Exception to raise."""

    def __init__(
        self,
        script: list[ChatResponse | Exception] | None = None,
        stream_script: list[list[str] | Exception] | None = None,
    ) -> None:
        self.script = list(script or [])
        self.stream_script = list(stream_script or [])
        self.calls: list[dict[str, Any]] = []

    def chat(self, messages: list[Message], *, tools=None, model=None, temperature=0.1):
        self.calls.append({"messages": messages, "tools": tools, "model": model})
        if not self.script:
            return ChatResponse(content="(no more scripted replies)")
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item.model_copy(deep=True)

    def stream(self, messages, *, model=None, temperature=0.1) -> Iterator[str]:
        self.calls.append({"messages": messages, "model": model, "stream": True})
        item = self.stream_script.pop(0) if self.stream_script else ["ok"]
        if isinstance(item, Exception):
            raise item
        for part in item:
            if isinstance(part, Exception):
                raise part
            yield part


class FakeClock:
    def __init__(self, t: float = 1000.0) -> None:
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, s: float) -> None:
        self.t += s
