"""Typed messages and responses, so no layer above the client touches raw JSON."""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any, Literal, Protocol

from pydantic import BaseModel, Field

Role = Literal["system", "user", "assistant", "tool"]


class ToolCall(BaseModel):
    id: str
    name: str
    arguments: str = "{}"  # raw JSON string, exactly as the model produced it

    def parsed_arguments(self) -> dict[str, Any]:
        """Parse arguments; malformed JSON raises ValueError (caller reports it to the model)."""
        value = json.loads(self.arguments or "{}")
        if not isinstance(value, dict):
            raise ValueError("tool arguments must be a JSON object")
        return value


class Message(BaseModel):
    role: Role
    content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None

    def to_api(self) -> dict[str, Any]:
        out: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_calls:
            out["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": tc.arguments},
                }
                for tc in self.tool_calls
            ]
        if self.tool_call_id:
            out["tool_call_id"] = self.tool_call_id
        if self.name:
            out["name"] = self.name
        return out


class Usage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0


class ChatResponse(BaseModel):
    content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    finish_reason: str | None = None
    model: str | None = None
    provider: str | None = None
    usage: Usage = Field(default_factory=Usage)


# ---------------------------------------------------------------- errors


class LLMError(Exception):
    """Base class for provider failures."""


class RetryableLLMError(LLMError):
    """Transient: timeouts, connection errors, 429, 5xx. Safe to retry / fail over."""


class NonRetryableLLMError(LLMError):
    """The request itself is wrong (4xx). Retrying will not help."""


class LLMAuthError(NonRetryableLLMError):
    """401/403: bad or missing API key."""


class AllProvidersFailedError(LLMError):
    """Every provider in the fallback chain failed or is circuit-open."""


class LLMClient(Protocol):
    """What every provider (and every wrapper around providers) implements."""

    def chat(
        self,
        messages: list[Message],
        *,
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        temperature: float = 0.1,
    ) -> ChatResponse: ...

    def stream(
        self,
        messages: list[Message],
        *,
        model: str | None = None,
        temperature: float = 0.1,
    ) -> Iterator[str]: ...
