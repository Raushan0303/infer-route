"""OpenAIAdapter.stream() (OpenAI, Groq, vLLM): an SSE body in, provider-neutral events out.

Every upstream here is an httpx.MockTransport; nothing leaves the process.
"""
import json

import httpx
import pytest

from app.adapters.errors import FailureKind, ProviderError, ProviderUnreachable
from app.adapters.openai import OpenAIAdapter
from app.adapters.stream_events import RefusalDelta, StreamEnd, StreamStart, TextDelta, ToolCallDelta
from app.gateway.models import InferRouteRequest

KEY = "sk-openai-test-key"


def _chunk(delta: dict | None = None, finish_reason=None, **extra) -> dict:
    body = {"id": "chatcmpl-9", "object": "chat.completion.chunk", "created": 1, "model": "gpt-4o-2024-08-06"}
    if delta is not None or finish_reason is not None:
        body["choices"] = [{"index": 0, "delta": delta or {}, "finish_reason": finish_reason}]
    else:
        body["choices"] = []
    body.update(extra)
    return body


def _body(*chunks: dict, done: bool = True) -> bytes:
    text = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks)
    return (text + ("data: [DONE]\n\n" if done else "")).encode()


class Upstream:
    def __init__(self, response):
        self.response = response
        self.requests: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if isinstance(self.response, Exception):
            raise self.response
        return self.response

    @property
    def body(self) -> dict:
        return json.loads(self.requests[-1].content)


def _sse(*chunks: dict, done: bool = True) -> httpx.Response:
    return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=_body(*chunks, done=done))


def _adapter(upstream: Upstream, **kw) -> OpenAIAdapter:
    return OpenAIAdapter(base_url="https://api.openai.test/v1", api_key=KEY,
                         transport=httpx.MockTransport(upstream.handler), **kw)


def _req(**fields) -> InferRouteRequest:
    return InferRouteRequest.model_validate({"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}],
                                             "stream": True, **fields})


async def _events(upstream: Upstream, **fields) -> list:
    return [event async for event in _adapter(upstream).stream(_req(**fields))]


USAGE = {"prompt_tokens": 20, "completion_tokens": 4, "prompt_tokens_details": {"cached_tokens": 8}}


@pytest.mark.asyncio
async def test_text_and_usage_become_events_and_a_reply():
    up = Upstream(_sse(_chunk({"role": "assistant", "content": ""}), _chunk({"content": "Hi"}),
                       _chunk({"content": " there"}), _chunk({}, "stop"), _chunk(usage=USAGE)))
    events = await _events(up)
    assert events[0] == StreamStart(response_id="chatcmpl-9", model="gpt-4o-2024-08-06")
    assert events[1:3] == [TextDelta("Hi"), TextDelta(" there")]
    end = events[-1]
    assert isinstance(end, StreamEnd) and end.usage_reported
    assert (end.reply.content, end.reply.finish_reason, end.reply.model) == ("Hi there", "stop", "gpt-4o-2024-08-06")
    assert (end.reply.usage.input_tokens, end.reply.usage.output_tokens, end.reply.usage.cache_read_tokens) == (20, 4, 8)


@pytest.mark.asyncio
async def test_usage_is_always_asked_for_and_gateway_fields_stay_home():
    up = Upstream(_sse(_chunk({"content": "ok"}, "stop"), _chunk(usage=USAGE)))
    # The client asked for no usage; the gateway still needs it to bill the call.
    await _events(up, stream_options={"include_usage": False}, metadata={"run": "r1"}, namespace="docs")
    body = up.body
    assert body["stream"] is True and body["stream_options"] == {"include_usage": True}
    assert "metadata" not in body and "namespace" not in body


@pytest.mark.asyncio
async def test_tool_calls_pass_through_in_pieces():
    up = Upstream(_sse(
        _chunk({"role": "assistant", "content": None, "tool_calls": [
            {"index": 0, "id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": ""}}]}),
        _chunk({"tool_calls": [{"index": 0, "function": {"arguments": '{"city":'}}]}),
        _chunk({"tool_calls": [{"index": 0, "function": {"arguments": ' "Paris"}'}}]}),
        _chunk({}, "tool_calls"), _chunk(usage=USAGE)))
    events = await _events(up)
    calls = [e for e in events if isinstance(e, ToolCallDelta)]
    assert calls == [ToolCallDelta(index=0, id="call_1", name="get_weather"),
                     ToolCallDelta(index=0, arguments='{"city":'), ToolCallDelta(index=0, arguments=' "Paris"}')]
    reply = events[-1].reply
    assert reply.finish_reason == "tool_calls"
    assert json.loads(reply.tool_calls[0].function.arguments) == {"city": "Paris"}


@pytest.mark.asyncio
async def test_groq_usage_under_x_groq_is_read():
    up = Upstream(_sse(_chunk({"content": "ok"}), _chunk({}, "stop", x_groq={"usage": USAGE})))
    end = (await _events(up))[-1]
    assert end.usage_reported and end.reply.usage.input_tokens == 20


@pytest.mark.asyncio
async def test_a_server_that_sends_no_usage_is_marked_unmetered():
    end = (await _events(Upstream(_sse(_chunk({"content": "ok"}, "stop")))))[-1]
    assert end.usage_reported is False


@pytest.mark.asyncio
async def test_a_refusal_streams_as_a_refusal():
    up = Upstream(_sse(_chunk({"refusal": "I can't help with that."}), _chunk({}, "stop"), _chunk(usage=USAGE)))
    events = await _events(up)
    assert RefusalDelta("I can't help with that.") in events
    assert events[-1].reply.refusal == "I can't help with that."


@pytest.mark.asyncio
async def test_an_error_chunk_part_way_is_a_provider_error_after_the_start():
    up = Upstream(_sse(_chunk({"content": "par"}), {"error": {"message": f"boom {KEY}", "type": "server_error"}}))
    seen = []
    with pytest.raises(ProviderError) as e:
        async for event in _adapter(up).stream(_req()):
            seen.append(event)
    assert [type(x).__name__ for x in seen] == ["StreamStart", "TextDelta"]
    assert (e.value.kind, e.value.status) == (FailureKind.PROVIDER, 502)
    assert KEY not in e.value.message


@pytest.mark.asyncio
async def test_a_rate_limit_before_the_stream_keeps_its_retry_after():
    up = Upstream(httpx.Response(429, headers={"retry-after": "4"}, json={"error": {"message": "slow down"}}))
    with pytest.raises(ProviderError) as e:
        await _events(up)
    assert (e.value.kind, e.value.retry_after_s) == (FailureKind.RATE_LIMITED, 4)


@pytest.mark.asyncio
async def test_a_refused_connection_is_unreachable():
    with pytest.raises(ProviderUnreachable):
        await _events(Upstream(httpx.ConnectError("refused")))


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [
    _body(_chunk({"content": "half"})),  # [DONE] without a finish_reason
    _body(_chunk({"content": "half"}), done=False),  # the body just ends
    _body(done=True),  # nothing at all
])
async def test_a_stream_without_a_finish_reason_is_not_a_reply(body):
    up = Upstream(httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body))
    with pytest.raises(ProviderError) as e:
        await _events(up)
    assert e.value.kind == FailureKind.PROVIDER


@pytest.mark.asyncio
async def test_a_tool_call_without_an_id_is_unreadable():
    up = Upstream(_sse(_chunk({"tool_calls": [{"index": 0, "function": {"name": "f", "arguments": "{}"}}]}),
                       _chunk({}, "tool_calls")))
    with pytest.raises(ProviderError):
        await _events(up)


@pytest.mark.asyncio
async def test_stream_usage_can_be_turned_off_for_a_server_that_rejects_it():
    up = Upstream(_sse(_chunk({"content": "ok"}, "stop")))
    [e async for e in _adapter(up, stream_usage=False).stream(_req())]
    assert "stream_options" not in up.body


@pytest.mark.asyncio
async def test_a_stream_whose_reply_never_started_is_unanswered():
    with pytest.raises(ProviderError) as e:
        await _events(Upstream(httpx.ReadTimeout("slow")))
    assert (e.value.unanswered, e.value.status, e.value.model) == (True, 504, "gpt-4o")
