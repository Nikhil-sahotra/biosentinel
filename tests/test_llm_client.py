"""Layer 1: Agentaus client. HTTP is faked with httpx.MockTransport — no key, no network."""

import json

import httpx
import pytest

from biosentinel.llm.client import AgentausClient
from biosentinel.llm.types import (
    LLMAuthError,
    Message,
    NonRetryableLLMError,
    RetryableLLMError,
    ToolCall,
)


def make_client(handler) -> AgentausClient:
    return AgentausClient("test-key", "https://api.test/v1", transport=httpx.MockTransport(handler))


def json_reply(content="hello", tool_calls=None, status=200):
    msg = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return httpx.Response(
        status,
        json={
            "choices": [{"message": msg, "finish_reason": "stop", "index": 0}],
            "model": "agentaus",
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 2,
                "prompt_tokens_details": {"cached_tokens": 8},
            },
        },
    )


def test_missing_key_fails_fast():
    with pytest.raises(LLMAuthError):
        AgentausClient("")


def test_request_shape_and_headers():
    seen = {}

    def handler(req: httpx.Request):
        seen["url"] = str(req.url)
        seen["headers"] = req.headers
        seen["body"] = json.loads(req.content)
        return json_reply()

    out = make_client(handler).chat([Message(role="user", content="Hi")], model="m1")
    assert seen["url"] == "https://api.test/v1/chat/completions"
    assert seen["headers"]["authorization"] == "Bearer test-key"
    assert seen["headers"]["user-agent"].startswith("biosentinel/")  # WAF needs a real UA
    assert seen["body"]["stream"] is False  # must be explicit: server streams by default
    assert seen["body"]["model"] == "m1"
    assert seen["body"]["messages"] == [{"role": "user", "content": "Hi"}]
    assert "tools" not in seen["body"]
    assert out.content == "hello"
    assert out.usage.prompt_tokens == 10 and out.usage.cached_tokens == 8
    assert out.provider == "agentaus"


def test_tools_are_sent_and_tool_calls_parsed():
    tools = [{"type": "function", "function": {"name": "search_rules", "parameters": {}}}]

    def handler(req):
        body = json.loads(req.content)
        assert body["tools"] == tools and body["tool_choice"] == "auto"
        return json_reply(
            content=None,
            tool_calls=[
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "search_rules", "arguments": '{"query":"mango"}'},
                }
            ],
        )

    out = make_client(handler).chat([Message(role="user", content="x")], tools=tools)
    assert out.content is None
    assert out.tool_calls == [ToolCall(id="c1", name="search_rules", arguments='{"query":"mango"}')]
    assert out.tool_calls[0].parsed_arguments() == {"query": "mango"}


def test_assistant_tool_call_message_round_trips_to_api_format():
    m = Message(role="assistant", tool_calls=[ToolCall(id="c1", name="f", arguments="{}")])
    api = m.to_api()
    assert api["tool_calls"][0] == {
        "id": "c1",
        "type": "function",
        "function": {"name": "f", "arguments": "{}"},
    }
    t = Message(role="tool", content="{}", tool_call_id="c1").to_api()
    assert t["tool_call_id"] == "c1"


SSE_BODY = (
    'data: {"choices":[{"delta":{"content":"","role":"assistant"},"index":0}]}\n\n'
    'data: {"choices":[{"delta":{"content":"Hel"},"index":0}]}\n\n'
    'data: {"choices":[{"delta":{"content":"lo"},"index":0}]}\n\n'
    'data: {"choices":[{"delta":{},"finish_reason":"stop","index":0}]}\n\n'
    'data: {"choices":[],"usage":{"input_tokens":5,"output_tokens":2}}\n\n'
    "data: [DONE]\n\n"
)


def test_chat_accepts_sse_body_even_when_not_requested():
    def handler(req):
        return httpx.Response(200, text=SSE_BODY, headers={"content-type": "text/event-stream"})

    out = make_client(handler).chat([Message(role="user", content="x")])
    assert out.content == "Hello"
    assert out.finish_reason == "stop"
    assert out.usage.prompt_tokens == 5 and out.usage.completion_tokens == 2


def test_sse_tool_call_deltas_are_assembled():
    body = (
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c9","function":'
        '{"name":"search_","arguments":"{\\"q"}}]},"index":0}]}\n\n'
        'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":'
        '{"name":"rules","arguments":"\\":1}"}}]},"finish_reason":"tool_calls","index":0}]}\n\n'
        "data: [DONE]\n\n"
    )
    out = make_client(lambda r: httpx.Response(200, text=body)).chat(
        [Message(role="user", content="x")]
    )
    assert out.tool_calls == [ToolCall(id="c9", name="search_rules", arguments='{"q":1}')]


def test_stream_yields_deltas():
    def handler(req):
        assert json.loads(req.content)["stream"] is True
        return httpx.Response(200, text=SSE_BODY, headers={"content-type": "text/event-stream"})

    assert list(make_client(handler).stream([Message(role="user", content="x")])) == ["Hel", "lo"]


@pytest.mark.parametrize(
    "status,exc",
    [
        (401, LLMAuthError),
        (403, LLMAuthError),
        (400, NonRetryableLLMError),
        (422, NonRetryableLLMError),
        (429, RetryableLLMError),
        (500, RetryableLLMError),
        (503, RetryableLLMError),
    ],
)
def test_status_codes_map_to_error_classes(status, exc):
    client = make_client(lambda r: httpx.Response(status, text="nope"))
    with pytest.raises(exc):
        client.chat([Message(role="user", content="x")])


def test_stream_error_status_raises():
    client = make_client(lambda r: httpx.Response(503, text="down"))
    with pytest.raises(RetryableLLMError):
        list(client.stream([Message(role="user", content="x")]))


def test_timeout_is_retryable():
    def handler(req):
        raise httpx.ReadTimeout("slow", request=req)

    with pytest.raises(RetryableLLMError):
        make_client(handler).chat([Message(role="user", content="x")])


def test_connection_error_is_retryable():
    def handler(req):
        raise httpx.ConnectError("refused", request=req)

    with pytest.raises(RetryableLLMError):
        make_client(handler).chat([Message(role="user", content="x")])


def test_malformed_json_is_retryable():
    client = make_client(lambda r: httpx.Response(200, json={"unexpected": True}))
    with pytest.raises(RetryableLLMError):
        client.chat([Message(role="user", content="x")])


def test_malformed_tool_arguments_raise_value_error():
    with pytest.raises(ValueError):
        ToolCall(id="1", name="f", arguments="{not json").parsed_arguments()
    with pytest.raises(ValueError):
        ToolCall(id="1", name="f", arguments="[1,2]").parsed_arguments()


def test_list_models():
    client = make_client(lambda r: httpx.Response(200, json={"data": [{"id": "agentaus.v1"}]}))
    assert client.list_models() == ["agentaus.v1"]
