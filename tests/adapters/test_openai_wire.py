"""The OpenAI-compatible adapter at the edges of the wire: what a provider is sent, and what its odd answers cost.

Each test here pins something a caller or a bill would see: a planted bug at that place passed every other
test (ci/mutate.py). The ordinary cases are in test_openai_adapter.py and test_openai_stream.py.
"""
import asyncio
import json
import time
import zlib
from types import SimpleNamespace

import httpx
import pytest

from app.adapters import openai as openai_module
from app.adapters.errors import FailureKind, ProviderError
from app.adapters.openai import OpenAIAdapter
from app.adapters.stream_events import RefusalDelta, StillWriting, StreamStart, TextDelta, ToolCallDelta
from app.resilience.timeouts import ReadTimeouts
from tests.adapters.test_openai_adapter import KEY, Upstream, _adapter, _ok, _req
from tests.adapters.test_openai_stream import _chunk, _sse
from tests.gateway.conftest import harness  # noqa: F401 - the fixture

USAGE = {"prompt_tokens": 20, "completion_tokens": 4}


async def streamed(*chunks: dict, done: bool = True, **adapter) -> list:
    return [event async for event in _adapter(Upstream(_sse(*chunks, done=done)), **adapter).stream(_req(stream=True))]


# -- what is sent ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_field_the_caller_left_out_is_left_out_and_not_sent_as_null():
    # Servers differ on null: some take it for "not set", some answer 400.
    sent = {"response_format": {"type": "json_schema", "json_schema": {"name": "out", "schema": {"type": "object"}}},
            "tools": [{"type": "function", "function": {"name": "f"}}],
            "tool_choice": {"type": "function", "function": {"name": "f"}}}
    up = Upstream()
    await _adapter(up).complete(_req(**sent))
    assert {field: up.body[field] for field in sent} == sent
    assert "null" not in up.requests[-1].content.decode()


@pytest.mark.asyncio
async def test_a_plain_call_does_not_ask_for_a_stream_and_a_stream_asks_for_its_usage():
    up = Upstream()
    await _adapter(up).complete(_req())
    assert "stream" not in up.body and "stream_options" not in up.body
    up = Upstream(_sse(_chunk({"content": "hi"}), _chunk({}, "stop")))
    [_ async for _ in _adapter(up).stream(_req(stream=True))]
    assert up.body["stream"] is True and up.body["stream_options"] == {"include_usage": True}


@pytest.mark.asyncio
async def test_a_server_without_a_key_gets_no_authorization_header():
    up = Upstream()
    adapter = OpenAIAdapter("http://vllm.test/v1", "", transport=httpx.MockTransport(up.handler))
    await adapter.complete(_req())
    assert "authorization" not in up.requests[-1].headers
    await _adapter(up).complete(_req())
    assert up.requests[-1].headers["authorization"] == f"Bearer {KEY}"


@pytest.mark.asyncio
async def test_each_model_waits_as_long_as_its_setting_says():
    up = Upstream()
    adapter = _adapter(up, read_timeout=7, read_timeouts=ReadTimeouts(default_s=11, by_model=(("o3*", 600.0),)))
    for model, wait in (("o3-pro", 600.0), ("gpt-4o", 11)):
        await adapter.complete(_req(model=model))
        assert up.requests[-1].extensions["timeout"]["read"] == wait
    await _adapter(up, read_timeout=7).complete(_req())
    assert up.requests[-1].extensions["timeout"]["read"] == 7
    assert up.requests[-1].extensions["timeout"]["write"] == 30  # a server that stops reading is given up then


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_the_latency_of_a_reply_is_in_milliseconds(monkeypatch, stream):
    monkeypatch.setattr(openai_module, "time", SimpleNamespace(monotonic=iter([10.0, 12.5]).__next__))
    if stream:
        *_, end = await streamed(_chunk({"content": "hi"}), _chunk({}, "stop"))
        assert end.reply.latency_ms == 2500.0
    else:
        assert (await _adapter(Upstream()).complete(_req())).latency_ms == 2500.0


@pytest.mark.parametrize("mapping, model", [({"default": "a", "auto": "b"}, "a"), ({"auto": "b"}, "b"), ({}, "")])
def test_the_model_auto_stands_for(mapping, model):
    assert _adapter(Upstream(), model_mapping=mapping).default_model == model


# -- a plain reply ---------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("cached, written, billed_input", [
    (100, 0, 100), (60, 40, 100),  # the whole prompt was cached, and prompt_tokens counts it already
    (100, 1, 201), (60, 41, 201),  # more than the prompt: this server counts the cached tokens apart
])
async def test_a_prompt_that_was_cached_whole_is_not_counted_twice(cached, written, billed_input):
    up = Upstream(_ok(usage={"prompt_tokens": 100, "completion_tokens": 1,
                             "prompt_tokens_details": {"cached_tokens": cached, "cache_write_tokens": written}}))
    usage = (await _adapter(up).complete(_req())).usage
    assert (usage.input_tokens, usage.cache_read_tokens, usage.cache_write_tokens) == (billed_input, cached, written)


@pytest.mark.asyncio
@pytest.mark.parametrize("arguments, read", [({"a": 1}, '{"a": 1}'), (None, "{}"), ('{"a":1}', '{"a":1}')])
async def test_tool_arguments_sent_as_an_object_or_not_at_all_are_still_the_call_s(arguments, read):
    call = {"id": "c1", "function": {"name": "f", "arguments": arguments}}
    reply = await _adapter(Upstream(_ok({"content": None, "tool_calls": [call]}, "tool_calls"))).complete(_req())
    assert [c.function.arguments for c in reply.tool_calls] == [read]


@pytest.mark.asyncio
async def test_a_reply_says_which_model_wrote_it_and_the_one_asked_for_when_it_does_not_say():
    for model, answered in (("gpt-4o-2024-08-06", "gpt-4o-2024-08-06"), (None, "gpt-4o"), (7, "gpt-4o")):
        assert (await _adapter(Upstream(_ok(model=model))).complete(_req())).model == answered
        nothing = httpx.Response(200, json={"model": model, "choices": [], "usage": USAGE})
        with pytest.raises(ProviderError) as e:
            await _adapter(Upstream(nothing)).complete(_req())
        assert e.value.billed.model == answered  # priced at the rates of the model that ran


@pytest.mark.asyncio
async def test_a_reply_with_a_refusal_and_no_text_is_whole_and_its_missing_id_is_no_text():
    body = {"model": "gpt-4o", "usage": USAGE,
            "choices": [{"message": {"content": None, "refusal": "no"}, "finish_reason": None}]}
    reply = await _adapter(Upstream(httpx.Response(200, json=body))).complete(_req())
    assert (reply.refusal, reply.id, reply.content, reply.finish_reason) == ("no", "", None, "stop")


@pytest.mark.asyncio
@pytest.mark.parametrize("message", [{"content": "hi"}, {"content": None, "refusal": "no"}, {
    "content": None, "tool_calls": [{"id": "c", "function": {"name": "f", "arguments": "{}"}}]}])
async def test_a_reply_with_something_in_it_and_no_output_tokens_has_no_usage(message):
    # Priced as it stands, the answer would be free. "Not reported" is an unknown cost, and holds the cap.
    up = Upstream(_ok(message, usage={"prompt_tokens": 20, "completion_tokens": 0}))
    assert (await _adapter(up).complete(_req())).usage.reported is False


@pytest.mark.asyncio
async def test_the_openai_fields_of_a_reply_are_read_from_openai_only():
    body = {**json.loads(_ok().content), "system_fingerprint": "fp_1", "service_tier": "default"}
    body["usage"]["completion_tokens_details"] = {"reasoning_tokens": 3}
    for openai, read in ((True, ("fp_1", "default", {"reasoning_tokens": 3})), (False, (None, None, None))):
        reply = await _adapter(Upstream(httpx.Response(200, json=body)), openai_fields=openai).complete(_req())
        assert (reply.system_fingerprint, reply.service_tier, reply.completion_tokens_details) == read


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_the_latency_is_the_call_s_own_in_milliseconds(stream):
    class Slow(Upstream):
        async def answer(self, request):
            await asyncio.sleep(0.05)
            return self.handler(request)

    up = Slow(_sse(_chunk({"content": "hi"}), _chunk({}, "stop")) if stream else _ok())
    adapter = OpenAIAdapter("https://api.openai.test/v1", KEY, transport=httpx.MockTransport(up.answer))
    began = time.monotonic()
    if stream:
        reply = [event async for event in adapter.stream(_req(stream=True))][-1].reply
    else:
        reply = await adapter.complete(_req())
    assert 45 <= reply.latency_ms <= (time.monotonic() - began) * 1000


# -- a provider's error ----------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("body, message", [
    ({"error": "no such thing"}, "no such thing"), ({"error": {"message": "why"}}, "why"),
    ({"error": None}, "HTTP 404"), (None, "HTTP 404"), ({"error": {}}, "HTTP 404"), ([1], "HTTP 404")])
async def test_an_error_says_what_the_provider_said_or_its_status(body, message):
    with pytest.raises(ProviderError) as e:
        await _adapter(Upstream(httpx.Response(404, json=body))).complete(_req())
    assert (e.value.status, e.value.message) == (404, message)


@pytest.mark.asyncio
async def test_the_caller_reads_a_hosted_provider_s_words_and_never_ones_the_gateway_made_up():
    async def failed(base_url, body):
        adapter = OpenAIAdapter(base_url, KEY, transport=httpx.MockTransport(lambda _: httpx.Response(400, json=body)))
        with pytest.raises(ProviderError) as e:
            await adapter.complete(_req())
        return e.value.caller_text

    said = {"error": {"message": "temperature must be at most 2"}}
    assert "temperature must be at most 2" in await failed("https://api.openai.com/v1", said)
    assert await failed("http://10.0.0.7:8000/v1", said) is None  # a private server's words can name its insides
    assert await failed("https://api.openai.com/v1", {}) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_a_400_is_an_error_and_its_body_is_read_on_a_stream_too(stream):
    class Unread(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'{"error": {"message": "bad tools", "param": "tools"}}'

    adapter = _adapter(Upstream(httpx.Response(400, stream=Unread())))
    with pytest.raises(ProviderError) as e:
        if stream:
            [_ async for _ in adapter.stream(_req(stream=True))]
        else:
            await adapter.complete(_req())
    assert (e.value.kind, e.value.message, e.value.param) == (FailureKind.CALLER, "bad tools", "tools")


@pytest.mark.asyncio
@pytest.mark.parametrize("error, status", [
    ({"type": "rate_limit_error", "message": "slow down"}, 429), ({"code": "rate_limit_exceeded"}, 429),
    ({"type": "server_error", "message": "oops"}, 502), ("oops", 502), ({"message": ""}, 502)])
async def test_an_error_inside_a_stream_gets_the_status_its_type_stands_for(error, status):
    with pytest.raises(ProviderError) as e:
        await streamed(_chunk({"content": "hi"}), {"error": error})
    assert e.value.status == status and e.value.message


# -- a stream --------------------------------------------------------------------------


class Open(httpx.AsyncByteStream):
    """A response body that stays open after `parts`, or fails with `then`; it records being closed."""

    def __init__(self, *parts: bytes, then: Exception | None = None):
        self.parts, self.then, self.closed = parts, then, False

    async def __aiter__(self):
        for part in self.parts:
            yield part
        if self.then is not None:
            raise self.then
        await asyncio.Event().wait()

    async def aclose(self):
        self.closed = True


def line(chunk: dict) -> bytes:
    return f"data: {json.dumps(chunk)}\n\n".encode()


@pytest.mark.asyncio
async def test_a_stream_is_passed_on_as_it_comes_and_ends_at_done_with_its_connection_given_back():
    body = Open(line(_chunk({"content": "hi"})), line(_chunk({}, "stop")), b"data: [DONE]\n\n")  # and never closes
    events = []
    async with asyncio.timeout(30):
        async for event in _adapter(Upstream(httpx.Response(200, stream=body))).stream(_req(stream=True)):
            events.append(event)
    assert events[:2] == [StreamStart("chatcmpl-9", "gpt-4o-2024-08-06"), TextDelta("hi")]
    assert events[-1].reply.content == "hi" and body.closed


@pytest.mark.asyncio
@pytest.mark.parametrize("failure, status", [
    (httpx.ReadTimeout("quiet"), 504), (httpx.ReadError("reset"), 502), (httpx.WriteError("gone"), 502)])
async def test_a_stream_that_breaks_off_says_how(failure, status):
    body = Open(line(_chunk({"content": "hi"})), then=failure)
    with pytest.raises(ProviderError) as e:
        [_ async for _ in _adapter(Upstream(httpx.Response(200, stream=body))).stream(_req(stream=True))]
    assert body.closed and e.value.status == status
    # Once it started, its bill is the gateway's stream accounting's, from what was sent: not an attempt's as well.
    assert not e.value.billable


@pytest.mark.asyncio
@pytest.mark.parametrize("failure, status", [(httpx.ReadTimeout("quiet"), 504), (httpx.ReadError("reset"), 502)])
async def test_a_stream_that_breaks_off_before_its_first_chunk_may_be_billed(failure, status):
    # The provider answered 200 and is, or was, at work: sent to the next provider too, both would bill it.
    body = Open(then=failure)
    with pytest.raises(ProviderError) as e:
        [_ async for _ in _adapter(Upstream(httpx.Response(200, stream=body))).stream(_req(stream=True))]
    assert body.closed and (e.value.status, e.value.billable) == (status, True)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_a_reply_whose_compression_is_broken_is_the_provider_s_failure_not_the_gateway_s(harness, stream):  # noqa: F811
    # httpx raises a DecodingError, which is none of its transport errors: the caller read "an error inside the
    # gateway", and so did the operator, on the trail and in the log.
    packer = zlib.compressobj(wbits=31)
    begun = packer.compress(line(_chunk({"content": "hi"}))) + packer.flush(zlib.Z_SYNC_FLUSH)
    broken = httpx.Response(200, headers={"content-encoding": "gzip"},
                            stream=Open(begun, b"\xff not gzip", then=httpx.ReadError("over")))
    harness.providers(openai=("gpt-4o", ("gpt-4o*",), _adapter(Upstream(broken))))
    r = await harness.chat(model="gpt-4o", stream=stream)
    assert "gateway" not in r.text.lower()
    if stream:
        assert '"content":"hi"' in r.text and '"code":"stream_cut_off_maybe_billed"' in r.text
    else:
        assert r.status_code == 502 and r.headers["x-inferroute-billed"] == "maybe"
        [row] = harness.usage_rows  # the provider had the call, as when the connection drops there: booked, once
        assert (row["routing_decision"], row["cost_status"]) == ("attempt:unanswered", "unknown")


@pytest.mark.asyncio
async def test_the_first_fingerprint_and_tier_of_a_stream_are_the_reply_s_from_openai_only():
    chunks = [_chunk({"content": "h"}, system_fingerprint="fp_1", service_tier="default"),
              _chunk({"content": "i"}, system_fingerprint=None, service_tier=None), _chunk({}, "stop"),
              _chunk(usage={**USAGE, "completion_tokens_details": {"reasoning_tokens": 3}})]
    for openai, read in ((True, ("fp_1", "default", {"reasoning_tokens": 3})), (False, (None, None, None))):
        reply = (await streamed(*chunks, openai_fields=openai))[-1].reply
        assert (reply.system_fingerprint, reply.service_tier, reply.completion_tokens_details) == read


@pytest.mark.asyncio
async def test_a_stream_with_no_usage_has_zeros_that_are_said_to_be_no_report():
    end = (await streamed(_chunk({"content": "hi"}), _chunk({}, "stop")))[-1]
    assert (end.usage_reported, end.reply.usage.input_tokens, end.reply.usage.output_tokens) == (False, 0, 0)


@pytest.mark.asyncio
async def test_pieces_with_nothing_in_them_are_no_events():
    events = await streamed(_chunk({"role": "assistant", "content": "", "refusal": ""}), _chunk({"content": None}),
                            _chunk({"content": 7, "refusal": 7}), {**_chunk(), "choices": None}, _chunk({"content": "hi"}),
                            {**_chunk(), "choices": [{"index": 1, "delta": {"content": "another choice"}}, "odd"]},
                            {**_chunk(), "choices": [{"delta": {"refusal": "no"}}]}, _chunk({}, "stop"))
    assert [event for event in events[1:-1] if event != StillWriting()] == [TextDelta("hi"), RefusalDelta("no")]
    assert (events[-1].reply.content, events[-1].reply.refusal) == ("hi", "no")


def call(index=None, id=None, name=None, arguments=None) -> dict:
    piece = {"index": index, "id": id, "function": {"name": name, "arguments": arguments}}
    return _chunk({"tool_calls": [piece]})


@pytest.mark.asyncio
async def test_pieces_with_no_index_go_on_with_the_call_begun_last():
    events = await streamed(call(id="a", name="f"), call(arguments='{"x"'), call(id="b", name="g"),
                            call(arguments='{"y"'), call(arguments=":2}"), _chunk({}, "tool_calls"))
    calls = events[-1].reply.tool_calls
    assert [(c.id, c.function.name, c.function.arguments) for c in calls] == [("a", "f", '{"x"'), ("b", "g", '{"y":2}')]
    assert [event for event in events if isinstance(event, ToolCallDelta)] == [
        ToolCallDelta(0, id="a", name="f"), ToolCallDelta(0, arguments='{"x"'), ToolCallDelta(1, id="b", name="g"),
        ToolCallDelta(1, arguments='{"y"'), ToolCallDelta(1, arguments=":2}")]


@pytest.mark.asyncio
async def test_a_piece_that_drops_its_index_goes_on_with_the_call_begun_last():
    # The calls were numbered as they began; only the piece that follows is not.
    events = await streamed(call(0, "a", "f"), call(1, "b", "g"), call(arguments='{"y":2}'), _chunk({}, "tool_calls"))
    assert [(c.id, c.function.arguments) for c in events[-1].reply.tool_calls] == [("a", ""), ("b", '{"y":2}')]


@pytest.mark.asyncio
async def test_arguments_streamed_as_an_object_are_written_out():
    events = await streamed(call(0, "a", "f", {"x": 1}), _chunk({}, "tool_calls"))
    assert [c.function.arguments for c in events[-1].reply.tool_calls] == ['{"x": 1}']


# -- the probe, and the end ------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_probe_that_got_no_answer_says_down_and_close_closes_both_clients():
    class Transport(httpx.AsyncBaseTransport):
        closed = 0

        async def handle_async_request(self, request):
            raise httpx.ConnectError("refused")

        async def aclose(self):
            Transport.closed += 1

    adapter = OpenAIAdapter("https://api.openai.test/v1", KEY, transport=Transport())
    assert await adapter.health_check() is False
    await adapter.close()
    assert Transport.closed == 2  # the calls' connections and the probe's
