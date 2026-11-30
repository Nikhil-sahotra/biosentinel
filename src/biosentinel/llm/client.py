"""Layer 1: Agentaus client (OpenAI-compatible chat completions).

Observed API behaviour (verified against the live endpoint):
- Requests without a custom User-Agent are rejected by the WAF (Cloudflare 1010).
- If `stream` is omitted the server streams SSE anyway, so we always send it explicitly,
  and the parser accepts either JSON or SSE in case that changes.
- Tool calling uses the OpenAI `tools` / `tool_calls` format.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import httpx

from biosentinel.llm.types import (
    ChatResponse,
    LLMAuthError,
    LLMError,
    Message,
    NonRetryableLLMError,
    RetryableLLMError,
    ToolCall,
    Usage,
)


class AgentausClient:
    provider_name = "agentaus"

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://agentaus.com.au/api/v1",
        default_model: str = "agentaus.v1",
        *,
        connect_timeout_s: float = 5.0,
        read_timeout_s: float = 60.0,
        user_agent: str = "biosentinel/0.1",
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        if not api_key:
            raise LLMAuthError("AGENTAUS_API_KEY is not set")
        self.default_model = default_model
        self._http = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "User-Agent": user_agent,
            },
            timeout=httpx.Timeout(read_timeout_s, connect=connect_timeout_s),
            transport=transport,
        )

    # ------------------------------------------------------------------ public

    def chat(
        self,
        messages: list[Message],
        *,
        tools: list[dict[str, Any]] | None = None,
        model: str | None = None,
        temperature: float = 0.1,
    ) -> ChatResponse:
        body = self._body(messages, model, temperature, stream=False, tools=tools)
        try:
            resp = self._http.post("/chat/completions", json=body)
        except httpx.TimeoutException as e:
            raise RetryableLLMError(f"timeout: {e}") from e
        except httpx.TransportError as e:
            raise RetryableLLMError(f"transport error: {e}") from e
        self._raise_for_status(resp)
        ctype = resp.headers.get("content-type", "")
        if "text/event-stream" in ctype or resp.text.lstrip().startswith("data:"):
            return self._aggregate_sse(resp.text.splitlines(), body["model"])
        return self._parse_json(resp, body["model"])

    def stream(
        self,
        messages: list[Message],
        *,
        model: str | None = None,
        temperature: float = 0.1,
    ) -> Iterator[str]:
        body = self._body(messages, model, temperature, stream=True)
        try:
            with self._http.stream("POST", "/chat/completions", json=body) as resp:
                if resp.status_code >= 400:
                    resp.read()
                    self._raise_for_status(resp)
                for line in resp.iter_lines():
                    yield from self._content_deltas(line)
        except httpx.TimeoutException as e:
            raise RetryableLLMError(f"timeout: {e}") from e
        except httpx.TransportError as e:
            raise RetryableLLMError(f"transport error: {e}") from e

    def list_models(self) -> list[str]:
        resp = self._http.get("/models")
        self._raise_for_status(resp)
        return [m["id"] for m in resp.json().get("data", [])]

    def close(self) -> None:
        self._http.close()

    # ----------------------------------------------------------------- helpers

    def _body(
        self,
        messages: list[Message],
        model: str | None,
        temperature: float,
        *,
        stream: bool,
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": model or self.default_model,
            "messages": [m.to_api() for m in messages],
            "temperature": temperature,
            "stream": stream,
        }
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        return body

    @staticmethod
    def _raise_for_status(resp: httpx.Response) -> None:
        code = resp.status_code
        if code < 400:
            return
        detail = resp.text[:300]
        if code in (401, 403):
            raise LLMAuthError(f"{code}: {detail}")
        if code in (408, 409, 425, 429) or code >= 500:
            raise RetryableLLMError(f"{code}: {detail}")
        raise NonRetryableLLMError(f"{code}: {detail}")

    def _parse_json(self, resp: httpx.Response, model: str) -> ChatResponse:
        try:
            data = resp.json()
            choice = data["choices"][0]
            msg = choice.get("message") or {}
        except (ValueError, KeyError, IndexError, TypeError) as e:
            # A 200 with a garbage body is a provider fault: let fallback handle it.
            raise RetryableLLMError(f"malformed response: {resp.text[:200]}") from e
        tool_calls = [
            ToolCall(
                id=tc.get("id") or f"call_{i}",
                name=tc["function"]["name"],
                arguments=tc["function"].get("arguments") or "{}",
            )
            for i, tc in enumerate(msg.get("tool_calls") or [])
        ]
        return ChatResponse(
            content=msg.get("content"),
            tool_calls=tool_calls,
            finish_reason=choice.get("finish_reason"),
            model=data.get("model", model),
            provider=self.provider_name,
            usage=_usage(data.get("usage")),
        )

    def _aggregate_sse(self, lines: list[str], model: str) -> ChatResponse:
        """Fold an SSE chunk stream into one ChatResponse (content + tool call deltas)."""
        content: list[str] = []
        calls: dict[int, dict[str, str]] = {}
        finish: str | None = None
        usage = Usage()
        for line in lines:
            event = _parse_sse_line(line)
            if event is None:
                continue
            if event.get("usage"):
                usage = _usage(event["usage"])
            for choice in event.get("choices") or []:
                delta = choice.get("delta") or {}
                if delta.get("content"):
                    content.append(delta["content"])
                for tc in delta.get("tool_calls") or []:
                    slot = calls.setdefault(tc.get("index", 0), {"id": "", "name": "", "args": ""})
                    slot["id"] = tc.get("id") or slot["id"]
                    fn = tc.get("function") or {}
                    slot["name"] += fn.get("name") or ""
                    slot["args"] += fn.get("arguments") or ""
                finish = choice.get("finish_reason") or finish
        return ChatResponse(
            content="".join(content) or None,
            tool_calls=[
                ToolCall(id=c["id"] or f"call_{i}", name=c["name"], arguments=c["args"] or "{}")
                for i, c in sorted(calls.items())
            ],
            finish_reason=finish,
            model=model,
            provider=self.provider_name,
            usage=usage,
        )

    @staticmethod
    def _content_deltas(line: str) -> Iterator[str]:
        event = _parse_sse_line(line)
        if event is None:
            return
        for choice in event.get("choices") or []:
            text = (choice.get("delta") or {}).get("content")
            if text:
                yield text


def _parse_sse_line(line: str) -> dict[str, Any] | None:
    line = line.strip()
    if not line.startswith("data:"):
        return None
    payload = line[5:].strip()
    if not payload or payload == "[DONE]":
        return None
    try:
        return json.loads(payload)
    except json.JSONDecodeError as e:
        raise RetryableLLMError(f"malformed SSE chunk: {payload[:120]}") from e


def _usage(raw: dict[str, Any] | None) -> Usage:
    if not raw:
        return Usage()
    details = raw.get("prompt_tokens_details") or {}
    return Usage(
        prompt_tokens=raw.get("prompt_tokens") or raw.get("input_tokens") or 0,
        completion_tokens=raw.get("completion_tokens") or raw.get("output_tokens") or 0,
        cached_tokens=details.get("cached_tokens") or 0,
    )


__all__ = ["AgentausClient", "LLMError"]
