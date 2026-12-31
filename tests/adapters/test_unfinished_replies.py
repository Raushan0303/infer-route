"""A Claude reply that stopped arriving is not a finished answer, and may be billed (WIRE-P2, WIRE-P7).

A proxy or load balancer can end a stream cleanly in the middle of a reply:
no error, only no stop reason. Such a reply used to be served as finished,
with half a tool call made whole by a tolerant parser, cached for an hour,
and booked at an exact price nobody had reported.
"""
import json

import httpx2
import pytest

from app.adapters.errors import ProviderError
from app.adapters.stream_events import StillWriting, StreamStart, ToolCallDelta
from app.cache.coalescer import RequestCoalescer
from app.cache.exact_cache import ExactMatchCache
from app.cache.pipeline import CachePipeline
from app.gateway.errors import from_routing_failure
from tests.adapters.anthropic_fake import FakeAnthropic, message, mid_stream_error, sse_body, sse_events, text
from tests.adapters.test_anthropic_adapter import TOOLS, _adapter, _req
from tests.gateway.app_harness import SONNET, FakeAdapter
from tests.gateway.app_harness import reply as answer
from tests.gateway.conftest import harness  # noqa: F401 - the fixture

SSE = {"content-type": "text/event-stream"}


def _sse(events: list[dict]) -> httpx2.Response:
    return httpx2.Response(200, headers=SSE, content=sse_body(events))


def _half_a_sentence() -> httpx2.Response:
    return _sse(sse_events(message(text("Step 1: back up. Step 2:")))[:-2])  # no message_delta, no message_stop


def _half_a_tool_call() -> httpx2.Response:
    start = sse_events(message())[0]
    return _sse([start, {"type": "content_block_start", "index": 0, "content_block": {
        "type": "tool_use", "id": "toolu_1", "name": "delete_file", "input": {}}},
        {"type": "content_block_delta", "index": 0, "delta": {
            "type": "input_json_delta", "partial_json": '{"path": "/data", "older_than_days": 3'}}])


def _no_events() -> httpx2.Response:
    return httpx2.Response(200, headers=SSE, content=b"")


def _unreadable_tool_input() -> httpx2.Response:
    start = sse_events(message())[0]
    return _sse([start, {"type": "content_block_start", "index": 0, "content_block": {
        "type": "tool_use", "id": "toolu_1", "name": "delete_file", "input": {}}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": "}{"}}])


def _event_of_an_unknown_shape(case: str) -> httpx2.Response:
    """A whole reply but for one event that is not as documented (a proxy's, or a change of the API)."""
    start, opened, delta, closed, ending, stop = sse_events(message(text("half")))
    events = {
        "a delta for a block never opened": [start, {**delta, "index": 5}, ending, stop],
        "a message_delta without usage": [start, opened, delta, closed, {**ending, "usage": None}, stop],
        "a message_start without usage": [{**start, "message": {**start["message"], "usage": None}}, opened, delta,
                                          closed, ending, stop],
        "a message_start without a message": [{**start, "message": None}, opened, delta, closed, ending, stop],
        "a tool call without a name": [start, {**opened, "content_block": {"type": "tool_use", "id": "t", "input": {}}},
                                       closed, ending, stop],
    }
    return _sse(events[case])


UNKNOWN_SHAPES = ["a delta for a block never opened", "a message_delta without usage", "a message_start without usage",
                  "a message_start without a message", "a tool call without a name"]


def _first_event_unreadable() -> httpx2.Response:
    return httpx2.Response(200, headers=SSE, content=b"event: message_start\ndata: {broken\n\n")


async def _error(fake: FakeAnthropic) -> ProviderError:
    with pytest.raises(ProviderError) as failed:
        await _adapter(fake).complete(_req(tools=TOOLS))
    return failed.value


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", [_half_a_sentence, _half_a_tool_call, _no_events, _unreadable_tool_input])
async def test_a_reply_that_never_finished_is_an_attempt_of_unknown_cost(reply):
    error = await _error(FakeAnthropic(reply()))
    assert (error.status, error.unanswered, error.billed, error.model) == (502, True, None, "claude-sonnet-5-5")
    assert from_routing_failure(error).billed == "maybe"


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("reply", [*UNKNOWN_SHAPES, "no readable event"])
async def test_a_reply_nobody_can_read_is_paid_for_once(harness, reply, stream):  # noqa: F811
    # Whatever the SDK raises on it. Each used to count as free: the next provider was paid as well, or no row was kept.
    broken = _first_event_unreadable() if reply == "no readable event" else _event_of_an_unknown_shape(reply)
    second = FakeAdapter(answer("SECOND", provider="backup"))
    harness.providers(anthropic=(*SONNET, _adapter(FakeAnthropic(broken))),
                      backup=("claude-sonnet-5-5", ("claude-*",), second))
    harness.keys_mode()
    response = await harness.chat(await harness.issue("acme"), stream=stream)
    assert second.requests == []
    if response.status_code == 200:  # a stream that had begun says it in its last event
        assert '"billed":"maybe"' in response.text.replace(" ", "") and "SECOND" not in response.text
    else:
        assert (response.status_code, response.headers["x-inferroute-billed"]) == (502, "maybe")
    [row] = harness.usage_rows
    assert row["provider"] == "anthropic" and row["cost_status"] in ("unknown", "estimated")


@pytest.mark.asyncio
async def test_what_comes_before_the_reply_begins_is_not_streamed():
    start, opened, delta, *rest = sse_events(message(text("whole")))
    fake = FakeAnthropic(_sse([delta, start, opened, delta, *rest]))
    streamed = [event async for event in _adapter(fake).stream(_req())]
    assert isinstance(streamed[0], StreamStart)
    assert streamed[-1].reply.content == (await _adapter(fake).complete(_req())).content == "whole"


@pytest.mark.asyncio
async def test_the_log_says_where_reading_failed_and_never_what_the_reply_said(caplog):
    await _error(FakeAnthropic(_unreadable_tool_input()))
    assert "could not be read: ValueError at " in caplog.text and "}{" not in caplog.text


@pytest.mark.asyncio
async def test_a_request_that_never_left_is_free():
    adapter = _adapter(FakeAnthropic())
    await adapter.close()
    with pytest.raises(ProviderError) as failed:
        await adapter.complete(_req())
    assert (failed.value.status, failed.value.billable) == (502, False)


@pytest.mark.asyncio
@pytest.mark.parametrize("error_type", ["overloaded_error", "rate_limit_error", "invalid_request_error"])
async def test_an_error_after_the_reply_began_may_be_billed_on_a_plain_call_too(error_type):
    error = await _error(FakeAnthropic(mid_stream_error(error_type, "org-4711 is busy")))
    assert error.unanswered and from_routing_failure(error).billed == "maybe"
    assert "org-4711" not in error.message  # the provider's words go to the log


@pytest.mark.asyncio
@pytest.mark.parametrize("error_type,said", [
    ("overloaded_error", "Overloaded"), ("rate_limit_error", "slow down"), ("invalid_request_error", "bad thing"),
    ("not_found_error", "no such model"), ("billing_error", "no credit"),
    ("invalid_request_error", "prompt is too long: 210000 tokens"),  # has a code of its own on a refused call
])
async def test_the_code_of_a_stream_cut_off_says_maybe_billed_whatever_cut_it(harness, error_type, said):  # noqa: F811
    harness.providers(anthropic=(*SONNET, _adapter(FakeAnthropic(mid_stream_error(error_type, said)))))
    last = [line for line in (await harness.chat(stream=True)).text.split("\n") if line.startswith("data:")][-1]
    error = json.loads(last[len("data:"):])["error"]
    assert (error["code"], error["billed"]) == ("stream_cut_off_maybe_billed", "maybe")


@pytest.mark.asyncio
async def test_an_error_before_the_reply_began_costs_nothing_and_keeps_its_kind():
    error = await _error(FakeAnthropic(_sse([
        {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}])))
    assert (error.status, error.billable) == (529, False)


@pytest.mark.asyncio
@pytest.mark.parametrize("reply", [_half_a_tool_call, _no_events])
async def test_a_stream_never_hands_out_a_half_written_tool_call(reply):
    seen = []
    with pytest.raises(ProviderError):
        async for event in _adapter(FakeAnthropic(reply())).stream(_req(tools=TOOLS)):
            seen.append(event)
    assert all(isinstance(event, StreamStart | StillWriting) for event in seen)
    assert not any(isinstance(event, ToolCallDelta) for event in seen)


@pytest.mark.asyncio
async def test_an_unfinished_reply_is_not_cached_nor_booked_at_a_price(harness):  # noqa: F811
    fake = FakeAnthropic(_half_a_sentence(), message(text("The whole answer.")))
    routing = harness.providers(anthropic=(*SONNET, _adapter(fake)))
    harness.set_state(cache_pipeline=CachePipeline(ExactMatchCache(harness.redis), None, RequestCoalescer(), routing))
    harness.keys_mode()
    key = await harness.issue("acme")

    cut = await harness.chat(key)
    assert (cut.status_code, cut.headers["x-inferroute-billed"], cut.headers["x-should-retry"]) == (
        502, "maybe", "false")
    row = harness.usage_rows[0]
    assert (row["cost_usd"], row["cost_status"], row["routing_decision"]) == (None, "unknown", "attempt:unanswered")

    whole = (await harness.chat(key)).json()
    assert whole["x_routing"]["cache_status"] == "upstream"
    assert whole["choices"][0]["message"]["content"] == "The whole answer."
