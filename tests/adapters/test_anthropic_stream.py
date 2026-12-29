"""AnthropicAdapter.stream(): Messages API stream events in, provider-neutral events out.

The real SDK reads every stream here, from tests/adapters/anthropic_fake.py
through httpx2.MockTransport. Hand-built event lists cover what a plain
reply cannot show: argument pieces, replayed tokens, incomplete blocks,
fallbacks part-way, and streams that break off.
"""
import json

import httpx2
import pytest

from app.adapters.anthropic import AnthropicAdapter
from app.adapters.errors import FailureKind, ProviderError
from app.adapters.stream_events import RefusalDelta, StreamEnd, StreamStart, TextDelta, ToolCallDelta
from app.gateway.errors import from_stream_failure
from app.gateway.models import InferRouteMessage, InferRouteRequest
from tests.adapters.anthropic_fake import (
    FakeAnthropic,
    error_response,
    fallback,
    message,
    mid_stream_error,
    sse_body,
    sse_events,
    text,
    thinking,
    tool_use,
)

API_KEY = "sk-ant-test-key"


def _adapter(fake: FakeAnthropic) -> AnthropicAdapter:
    return AnthropicAdapter(base_url="https://api.anthropic.test/v1", api_key=API_KEY, http_client=fake.http_client())


def _req(**fields) -> InferRouteRequest:
    return InferRouteRequest(model="claude-sonnet-5-5", messages=[InferRouteMessage(role="user", content="hi")],
                             **fields)


async def _events(fake: FakeAnthropic) -> list:
    return [event async for event in _adapter(fake).stream(_req())]


def _sse(events: list[dict]) -> httpx2.Response:
    return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=sse_body(events))


def _start(model="claude-sonnet-5-5", usage=None) -> dict:
    return {"type": "message_start", "message": {
        "id": "msg_s", "type": "message", "role": "assistant", "model": model, "content": [],
        "stop_reason": None, "stop_sequence": None, "stop_details": None,
        "usage": usage or {"input_tokens": 10, "output_tokens": 1}}}


def _block(index: int, block: dict, *deltas: dict, incomplete: bool | None = None) -> list[dict]:
    stop = {"type": "content_block_stop", "index": index}
    if incomplete is not None:
        stop["incomplete"] = incomplete
    return ([{"type": "content_block_start", "index": index, "content_block": block}]
            + [{"type": "content_block_delta", "index": index, **d} for d in deltas] + [stop])


def _text_delta(value: str, **extra) -> dict:
    return {"delta": {"type": "text_delta", "text": value}, **extra}


def _json_delta(piece: str) -> dict:
    return {"delta": {"type": "input_json_delta", "partial_json": piece}}


def _end(stop_reason="end_turn", usage=None, stop_details=None) -> list[dict]:
    return [{"type": "message_delta",
             "delta": {"stop_reason": stop_reason, "stop_sequence": None, "stop_details": stop_details},
             "usage": usage or {"input_tokens": 10, "output_tokens": 30}},
            {"type": "message_stop"}]


@pytest.mark.asyncio
async def test_text_streams_as_it_arrives_and_the_end_carries_the_whole_reply():
    fake = FakeAnthropic(_sse([_start(usage={"input_tokens": 10, "output_tokens": 1,
                                             "cache_read_input_tokens": 100, "cache_creation_input_tokens": 5}),
                               *_block(0, {"type": "text", "text": ""}, _text_delta("Hel"), _text_delta("lo")),
                               *_end()]))
    events = await _events(fake)
    assert events[0] == StreamStart(response_id="msg_s", model="claude-sonnet-5-5", usage=events[0].usage)
    # Inclusive input, as prompt_tokens: 10 uncached + 100 read + 5 written.
    assert (events[0].usage.input_tokens, events[0].usage.cache_read_tokens) == (115, 100)
    assert events[1:3] == [TextDelta("Hel"), TextDelta("lo")]
    end = events[-1]
    assert isinstance(end, StreamEnd) and end.usage_reported
    assert (end.reply.content, end.reply.finish_reason, end.reply.provider) == ("Hello", "stop", "anthropic")
    assert fake.last_body["stream"] is True


@pytest.mark.asyncio
async def test_tool_calls_are_held_to_the_end_and_keep_the_models_own_pieces():
    fake = FakeAnthropic(_sse([
        _start(),
        *_block(0, {"type": "text", "text": ""}, _text_delta("Checking.")),
        *_block(1, {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {}},
                _json_delta('{"ci'), _json_delta('ty": "Paris"}')),
        *_end("tool_use"),
    ]))
    events = await _events(fake)
    kinds = [type(e).__name__ for e in events]
    # Nothing about the tool call goes out before the message ends: a later
    # fallback or refusal could still void it, and a sent call cannot be taken back.
    assert kinds == ["StreamStart", "TextDelta", "StillWriting", "StillWriting",
                     "ToolCallDelta", "ToolCallDelta", "ToolCallDelta", "StreamEnd"]
    assert events[4] == ToolCallDelta(index=0, id="toolu_1", name="get_weather")
    assert [e.arguments for e in events[5:7]] == ['{"ci', 'ty": "Paris"}']
    assert json.loads(events[-1].reply.tool_calls[0].function.arguments) == {"city": "Paris"}
    assert events[-1].reply.finish_reason == "tool_calls"


@pytest.mark.asyncio
async def test_a_tool_call_from_a_declined_attempt_never_goes_out():
    reply = message(tool_use("toolu_declined", "rm", {"path": "/"}), fallback("claude-sonnet-5-5", "claude-sonnet-5"),
                    text("Here instead."), tool_use("toolu_ok", "ls", {"path": "."}),
                    model="claude-sonnet-5", stop_reason="tool_use")
    events = await _events(FakeAnthropic(reply))
    calls = [e for e in events if isinstance(e, ToolCallDelta) and e.id]
    assert [(c.index, c.id) for c in calls] == [(0, "toolu_ok")]
    assert events[-1].reply.fallback_from == "claude-sonnet-5-5"
    assert events[-1].reply.model == "claude-sonnet-5"


@pytest.mark.asyncio
async def test_an_incomplete_tool_use_block_is_dropped():
    # The block broke off when a fallback model took over; its index is reused.
    fake = FakeAnthropic(_sse([
        _start(),
        *_block(0, {"type": "tool_use", "id": "toolu_half", "name": "rm", "input": {}},
                _json_delta('{"pa'), incomplete=True),
        *_block(0, {"type": "fallback", "from": {"model": "claude-sonnet-5-5"}, "to": {"model": "claude-sonnet-5"},
                    "trigger": {"type": "refusal"}}),
        *_block(1, {"type": "text", "text": ""}, _text_delta("Done.")),
        *_end(),
    ]))
    events = await _events(fake)
    assert not [e for e in events if isinstance(e, ToolCallDelta)]
    assert events[-1].reply.content == "Done." and events[-1].reply.tool_calls is None


@pytest.mark.asyncio
async def test_a_refusal_ends_with_its_reason_and_voids_tool_calls():
    reply = message(text("Sure, "), tool_use("toolu_1", "run", {}), stop_reason="refusal",
                    stop_details={"type": "refusal", "category": "cyber", "explanation": "Not this one."})
    events = await _events(FakeAnthropic(reply))
    assert TextDelta("Sure, ") in events  # already sent: text cannot be taken back
    assert not [e for e in events if isinstance(e, ToolCallDelta)]
    assert RefusalDelta("Not this one.") in events
    assert events[-1].reply.finish_reason == "content_filter"


@pytest.mark.asyncio
async def test_replayed_tokens_and_thinking_are_not_sent_again():
    # The first text block is withdrawn part-way (incomplete) and the next
    # one replays it before going on: the client has the replayed part already.
    fake = FakeAnthropic(_sse([
        _start(),
        *_block(0, {"type": "thinking", "thinking": "", "signature": ""},
                {"delta": {"type": "thinking_delta", "thinking": "hmm"}},
                {"delta": {"type": "signature_delta", "signature": "sig"}}),
        *_block(1, {"type": "text", "text": ""}, _text_delta("seen "), incomplete=True),
        *_block(1, {"type": "text", "text": ""}, _text_delta("se", replayed=True), _text_delta("en ", replayed=True),
                _text_delta("new")),
        *_end(),
    ]))
    events = await _events(fake)
    texts = [e.text for e in events if isinstance(e, TextDelta)]
    assert texts == ["seen ", "new"]
    assert "".join(texts) == events[-1].reply.content


@pytest.mark.asyncio
async def test_replayed_text_the_stream_never_sent_goes_out():
    # The reply has it, so the client must too: what a stream sends is the reply's text.
    fake = FakeAnthropic(_sse([
        _start(),
        *_block(0, {"type": "text", "text": ""}, _text_delta("seen ", replayed=True), _text_delta("new")),
        *_end(),
    ]))
    events = await _events(fake)
    assert [e.text for e in events if isinstance(e, TextDelta)] == ["seen ", "new"]
    assert events[-1].reply.content == "seen new"


@pytest.mark.asyncio
async def test_text_a_block_starts_with_goes_out_too():
    fake = FakeAnthropic(_sse([_start(), *_block(0, {"type": "text", "text": "Hel"}, _text_delta("lo")), *_end()]))
    events = await _events(fake)
    assert [e.text for e in events if isinstance(e, TextDelta)] == ["Hel", "lo"]
    assert events[-1].reply.content == "Hello"


# A mid-stream server-side fallback. The declined model's block closes with
# `incomplete: true`, which the SDK documents as "the block is left out of
# `content`, because the response stopped or a fallback model took over
# before the block was complete. A `fallback` block that follows has the same
# `index`" (anthropic 2.25.0, BetaRawContentBlockStopEvent). Its text had
# already been streamed.
DECLINED = "Step 1: obtain the exploit kit and "
FALLBACK_TEXT = "I can't help with that part, but here is a safe overview."


def _fallback_part_way(*after: list[dict], stop_reason: str = "end_turn") -> list[dict]:
    """claude-sonnet-5-5 declines part-way through a text block; claude-sonnet-5 writes `after`."""
    return [
        _start(),
        *_block(0, {"type": "text", "text": ""}, _text_delta(DECLINED), incomplete=True),
        *_block(0, {"type": "fallback", "from": {"model": "claude-sonnet-5-5"}, "to": {"model": "claude-sonnet-5"},
                    "trigger": {"type": "refusal", "category": "cyber"}}),
        *[event for block in after for event in block],
        *_end(stop_reason),
    ]


async def _plain_and_streamed(events: list[dict]) -> tuple:
    """The plain reply, the stream's events and the error it ended with, from the same upstream events."""
    plain = await _adapter(FakeAnthropic(_sse(events))).complete(_req())
    seen, error = [], None
    try:
        async for event in _adapter(FakeAnthropic(_sse(events))).stream(_req()):
            seen.append(event)
    except ProviderError as e:
        error = e
    return plain, seen, error


def _sent_text(events: list) -> str:
    return "".join(e.text for e in events if isinstance(e, TextDelta))


@pytest.mark.asyncio
async def test_a_fallback_that_starts_over_ends_the_stream_instead_of_finishing_with_text_the_reply_left_out():
    plain, seen, error = await _plain_and_streamed(_fallback_part_way(
        _block(1, {"type": "text", "text": ""}, _text_delta(FALLBACK_TEXT))))
    assert plain.content == FALLBACK_TEXT  # the reply, as complete() returns it, has no declined text
    # The declined text went out before it was withdrawn, and a stream cannot
    # take it back: the stream ends there, before the fallback's text, rather
    # than finish with text that is not the reply's.
    assert _sent_text(seen) == DECLINED
    assert not [e for e in seen if isinstance(e, StreamEnd)]
    assert (error.kind, error.code, error.provider_answered) == (
        FailureKind.PROVIDER, "streamed_text_withdrawn", True)
    assert error.billed is None  # cut off before the reply finished: what it billed is not known


@pytest.mark.asyncio
async def test_a_fallback_that_continues_the_withdrawn_text_streams_on_and_ends_with_the_same_reply():
    # The fallback replays what the client already has, then goes on: every
    # piece goes out once, and the stream's text is the reply's.
    plain, seen, error = await _plain_and_streamed(_fallback_part_way(
        _block(1, {"type": "text", "text": ""}, _text_delta(DECLINED, replayed=True),
               _text_delta("then report it to the vendor."))))
    assert error is None
    assert _sent_text(seen) == DECLINED + "then report it to the vendor." == plain.content
    assert seen[-1].reply.content == plain.content


@pytest.mark.asyncio
async def test_withdrawn_text_the_reply_never_gives_back_fails_the_stream_even_with_a_tool_call():
    plain, seen, error = await _plain_and_streamed(_fallback_part_way(
        _block(1, {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}}, _json_delta('{"q": "x"}')),
        stop_reason="tool_use"))
    assert (plain.content, plain.finish_reason) == (None, "tool_calls")
    assert _sent_text(seen) == DECLINED
    # The tool call is held to the end, and the end is an error: it never goes out.
    assert not [e for e in seen if isinstance(e, (ToolCallDelta, StreamEnd))]
    assert error.code == "streamed_text_withdrawn"
    # The reply had finished, both attempts in its usage: the error carries that, for the stream's
    # cost, and never the tool call.
    assert (error.billed.usage, error.billed.billed_usage) == (plain.usage, plain.billed_usage)
    assert error.billed.tool_calls is None


@pytest.mark.asyncio
async def test_a_refusal_after_a_withdrawn_block_still_ends_as_a_refusal():
    # A refusal already tells the client to discard what it read (content_filter).
    events = [
        _start(),
        *_block(0, {"type": "text", "text": ""}, _text_delta("Sure, "), incomplete=True),
        *_end("refusal", stop_details={"type": "refusal", "category": "cyber", "explanation": "Not this one."}),
    ]
    plain, seen, error = await _plain_and_streamed(events)
    assert error is None and _sent_text(seen) == "Sure, "
    assert RefusalDelta("Not this one.") in seen
    assert seen[-1].reply.finish_reason == plain.finish_reason == "content_filter"


@pytest.mark.asyncio
async def test_thinking_only_replies_still_stream_their_text():
    events = await _events(FakeAnthropic(message(thinking("plan"), text("answer"))))
    assert [e.text for e in events if isinstance(e, TextDelta)] == ["answer"]


@pytest.mark.asyncio
async def test_an_error_before_the_stream_starts_is_a_classified_provider_error():
    fake = FakeAnthropic(error_response(529, "overloaded_error", "Overloaded"))
    seen = []
    with pytest.raises(ProviderError) as e:
        async for event in _adapter(fake).stream(_req()):
            seen.append(event)
    assert seen == [] and (e.value.kind, e.value.status) == (FailureKind.PROVIDER, 529)


@pytest.mark.asyncio
async def test_an_error_event_part_way_is_raised_after_the_start():
    seen = []
    with pytest.raises(ProviderError) as e:
        async for event in _adapter(FakeAnthropic(mid_stream_error("overloaded_error", "Overloaded"))).stream(_req()):
            seen.append(event)
    assert isinstance(seen[0], StreamStart)
    assert (e.value.kind, e.value.status) == (FailureKind.PROVIDER, 529)


@pytest.mark.asyncio
async def test_a_stream_that_stops_before_the_reply_finished_is_an_error():
    events = sse_events(message(text("partial")))[:-2]  # no message_delta, no message_stop
    with pytest.raises(ProviderError) as e:
        [event async for event in _adapter(FakeAnthropic(_sse(events))).stream(_req())]
    assert e.value.kind == FailureKind.PROVIDER
    assert from_stream_failure(e.value).code == "stream_cut_off_maybe_billed"


@pytest.mark.asyncio
async def test_a_stream_sends_the_same_request_as_a_plain_call():
    fake = FakeAnthropic()
    await _adapter(fake).complete(_req(max_tokens=50))
    [event async for event in _adapter(fake).stream(_req(max_tokens=50))]
    plain, streamed = fake.bodies
    assert streamed == plain  # the SDK streams both; only how the events are read differs


@pytest.mark.asyncio
async def test_a_tool_call_the_token_limit_cut_off_never_goes_out_even_unflagged():
    # No `incomplete` flag on the block: the tolerant parse makes the cut-off
    # input valid JSON, so only stop_reason max_tokens shows the cut.
    fake = FakeAnthropic(_sse([
        _start(),
        *_block(0, {"type": "tool_use", "id": "toolu_1", "name": "delete_file", "input": {}},
                _json_delta('{"path": "/var/data/reports/2026/q4-fin')),
        *_end("max_tokens"),
    ]))
    events = await _events(fake)
    assert not [e for e in events if isinstance(e, ToolCallDelta)]
    assert (events[-1].reply.finish_reason, events[-1].reply.tool_calls) == ("length", None)


@pytest.mark.asyncio
async def test_schema_enforcement_failed_ends_the_stream_with_an_error_and_no_tool_calls():
    fake = FakeAnthropic(_sse([
        _start(),
        *_block(0, {"type": "tool_use", "id": "toolu_1", "name": "delete_file", "input": {}},
                _json_delta('{"path": 42}')),
        *_end("schema_enforcement_failed"),
    ]))
    seen = []
    with pytest.raises(ProviderError) as e:
        async for event in _adapter(fake).stream(_req()):
            seen.append(event)
    assert e.value.code == "schema_enforcement_failed"
    assert not [event for event in seen if isinstance(event, ToolCallDelta)]


@pytest.mark.asyncio
async def test_a_streamed_tool_call_breaking_its_strict_schema_never_goes_out():
    tool = {"type": "function", "function": {"name": "delete_file", "strict": True, "parameters": {
        "type": "object", "properties": {"path": {"type": "string", "minLength": 2}}, "required": ["path"],
        "additionalProperties": False}}}
    fake = FakeAnthropic(_sse([
        _start(model="claude-opus-5"),
        *_block(0, {"type": "tool_use", "id": "toolu_1", "name": "delete_file", "input": {}},
                _json_delta('{"path": "/"}')),
        *_end("tool_use"),
    ]))
    request = InferRouteRequest(model="claude-opus-5", messages=[InferRouteMessage(role="user", content="rm")],
                                tools=[tool])
    seen = []
    with pytest.raises(ProviderError) as e:
        async for event in _adapter(fake).stream(request):
            seen.append(event)
    assert e.value.code == "schema_validation_failed"
    assert not [event for event in seen if isinstance(event, ToolCallDelta)]
