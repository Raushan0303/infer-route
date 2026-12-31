"""What a streamed reply puts on the wire, chunk by chunk, and what its books are told (app/gateway/streaming.py).

ChatCompletionStream is driven by itself, with a scripted provider stream: test_stream_lifecycle.py checks how
a stream ends, and this file what is in it.
"""
import asyncio
import gc
import json
import time
import weakref
from types import SimpleNamespace

import anyio
import pytest

from app.adapters.errors import ProviderError
from app.adapters.stream_events import (
    ReasoningDelta,
    RefusalDelta,
    StreamEnd,
    StreamStart,
    TextDelta,
    ToolCallDelta,
)
from app.gateway import streaming
from app.gateway.models import InferRouteResponse, InferRouteUsage, ReasoningDetail
from app.gateway.streaming import ChatCompletionStream, EventStreamResponse
from app.routing.pricing import CallCost
from app.routing.routing_service import OpenedStream
from tests.virtual_time import run_in_virtual_time

USAGE = InferRouteUsage(input_tokens=10, output_tokens=2)


class Books:
    def summary(self, result):
        return CallCost(usd=0.5, status="priced"), {"strategy": "s"}

    async def settle(self, result):
        pass


async def streamed(*events, include_usage: bool = False, reply: InferRouteResponse | None = None,
                   usage_reported: bool = True) -> tuple[list[dict], ChatCompletionStream]:
    """The chunks a client gets for the provider's `events`, and the stream that sent them."""
    reply = reply or InferRouteResponse(content="x", model="claude-sonnet-5-5", provider="anthropic", usage=USAGE)

    async def provider():
        for event in events:
            yield event
        yield StreamEnd(reply, usage_reported=usage_reported)

    async def on_close(error):
        pass

    opened = OpenedStream("anthropic", StreamStart("msg_1", "claude-sonnet-5-5"), provider(), on_close)
    stream = ChatCompletionStream(opened, Books(), include_usage=include_usage, started_at=time.monotonic())
    text = "".join([part async for part in stream.body()])
    await stream.close()
    assert text.endswith("data: [DONE]\n\n")
    return [json.loads(line[len("data: "):]) for line in text.split("\n\n") if line.startswith("data: {")], stream


def deltas(chunks: list[dict]) -> list[dict]:
    return [chunk["choices"][0]["delta"] for chunk in chunks if chunk["choices"]]


@pytest.mark.asyncio
async def test_every_chunk_is_whole_and_names_the_first_choice():
    chunks, _ = await streamed(TextDelta("hi"))
    created = chunks[0]["created"]
    same = {"id": "msg_1", "object": "chat.completion.chunk", "created": created, "model": "claude-sonnet-5-5"}
    assert chunks == [
        {**same, "choices": [{"index": 0, "delta": delta, "finish_reason": reason}]}
        for delta, reason in (({"role": "assistant", "content": ""}, None), ({"content": "hi"}, None), ({}, "stop"))]


@pytest.mark.asyncio
@pytest.mark.parametrize("reported", [True, False])
async def test_with_include_usage_every_chunk_has_the_field_and_the_last_has_the_figures(reported):
    chunks, _ = await streamed(TextDelta("hi"), include_usage=True, usage_reported=reported)
    assert [chunk["usage"] for chunk in chunks[:-1]] == [None] * 3
    last = chunks[-1]
    assert last["choices"] == [] and (last["cost_usd"], last["x_routing"]) == (0.5, {"strategy": "s"})
    # A usage the provider did not report is unknown (null), never zeros a client would add up.
    assert (last["usage"] and last["usage"]["total_tokens"]) == (12 if reported else None)


@pytest.mark.asyncio
async def test_claude_s_thinking_goes_out_with_the_fields_it_has_and_no_others():
    # A client sends it back as it came, and a field that is null there is one Claude did not write.
    detail = ReasoningDetail(type="reasoning.text", text="hm", signature="sig", format="anthropic-claude-v1")
    chunks, _ = await streamed(ReasoningDelta([detail]), TextDelta("hi"))
    [sent] = deltas(chunks)[1]["reasoning_details"]
    assert sent == {key: value for key, value in detail.model_dump(mode="json").items() if value is not None}
    assert None not in sent.values()


@pytest.mark.asyncio
async def test_a_tool_call_begins_with_its_id_and_name_and_goes_on_with_arguments():
    chunks, stream = await streamed(ToolCallDelta(0, id="c1", name="look"), ToolCallDelta(0, arguments='{"a"'),
                                    ToolCallDelta(0, arguments=":1}"))
    assert [delta["tool_calls"] for delta in deltas(chunks)[1:-1]] == [
        [{"index": 0, "id": "c1", "type": "function", "function": {"name": "look", "arguments": ""}}],
        [{"index": 0, "function": {"arguments": '{"a"'}}],
        [{"index": 0, "function": {"arguments": ":1}"}}]]
    assert stream.result.relayed_bytes == len("look") + len('{"a":1}')  # what a stream cut here is billed by


@pytest.mark.asyncio
@pytest.mark.parametrize("letter", ["\U00010000", "\U0010ffff", "\U0001f600"])
async def test_a_letter_cut_between_two_events_arrives_whole(letter):
    first, second = (chr(int.from_bytes(half, "big")) for half in
                     (letter.encode("utf-16-be")[:2], letter.encode("utf-16-be")[2:]))
    for kind, field in ((TextDelta, "content"), (RefusalDelta, "refusal")):
        chunks, stream = await streamed(kind("a" + first), kind(second + "b"))
        assert "".join(delta.get(field) or "" for delta in deltas(chunks)) == f"a{letter}b"
        assert stream.result.relayed_bytes == len(f"a{letter}b".encode())


@pytest.mark.asyncio
async def test_half_a_letter_whose_other_half_never_comes_ends_the_text_it_was_in():
    half = "\ud83d"
    chunks, _ = await streamed(TextDelta("a" + half), RefusalDelta("b" + half), ToolCallDelta(0, id="c", name="f"),
                               ToolCallDelta(0, arguments="{}"), ToolCallDelta(1, id="d", name="g"),
                               ToolCallDelta(1, arguments='"' + half))
    sent = deltas(chunks)
    assert "".join(delta.get("content") or "" for delta in sent) == "a\ufffd"
    assert "".join(delta.get("refusal") or "" for delta in sent) == "b\ufffd"
    arguments = {0: "", 1: ""}
    for call in (call for delta in sent for call in delta.get("tool_calls") or ()):
        arguments[call["index"]] += call["function"]["arguments"]
    assert arguments == {0: "{}", 1: '"\ufffd'}


@pytest.mark.asyncio
async def test_the_time_to_the_first_token_starts_when_the_request_arrived():
    _, stream = await streamed(TextDelta("hi"))
    result = stream.result
    assert result.time_to_first_token_s == result.first_content_at - result.started_at
    assert 0 <= result.time_to_first_token_s <= time.monotonic() - result.started_at
    _, silent = await streamed()
    assert silent.result.time_to_first_token_s is None  # nothing was said: not 0 seconds


def test_a_silent_provider_s_client_hears_a_comment_every_keepalive_s(monkeypatch):
    async def silence() -> str:
        clock = asyncio.get_running_loop().time
        monkeypatch.setattr(streaming, "time", SimpleNamespace(monotonic=clock, time=lambda: 1_800_000_000.0))

        async def provider():
            await asyncio.sleep(10.25)
            yield StreamEnd(InferRouteResponse(content="", model="m", provider="p", usage=USAGE))

        async def on_close(error):
            pass

        stream = ChatCompletionStream(OpenedStream("p", StreamStart("r", "m"), provider(), on_close), Books(),
                                      include_usage=False, started_at=clock(), keepalive_s=0.5)
        text = "".join([part async for part in stream.body()])
        await stream.close()
        return text

    # A proxy that drops a quiet connection counts from the last byte: no gap is longer than the setting.
    assert run_in_virtual_time(silence()).count(streaming.KEEPALIVE) == 20


def _scripted(events, books: Books, closes: list | None = None, **options) -> ChatCompletionStream:
    """A stream of the provider's `events`: an Event is waited for, and an exception breaks it off there."""
    async def provider():
        for event in events:
            if isinstance(event, asyncio.Event):
                await event.wait()
            elif isinstance(event, Exception):
                raise event
            else:
                yield event
        await asyncio.sleep(0)
        yield StreamEnd(InferRouteResponse(content="x", model="m", provider="p", usage=USAGE))

    async def on_close(error):
        if closes is not None:
            closes.append(error)

    return ChatCompletionStream(OpenedStream("p", StreamStart("r", "m"), provider(), on_close), books,
                                include_usage=False, started_at=time.monotonic(), **options)


@pytest.mark.asyncio
async def test_a_long_reply_whose_reader_left_is_read_to_its_end_billed_and_forgotten():
    settled = []

    class Kept(Books):
        async def settle(self, result):
            settled.append((result.outcome, result.usage))

    stream = _scripted((TextDelta("word ") for _ in range(1000)), Kept())
    body = stream.body()
    await anext(body)  # the role chunk: the client reads nothing more, and the provider writes on
    for _ in range(300):  # until the events read ahead for the client are as many as are kept
        await asyncio.sleep(0)
    await body.aclose()
    await stream.close()  # the client has left
    finishing = weakref.ref(next(iter(streaming._here(streaming._finishing))))
    async with asyncio.timeout(30):
        await streaming.finishing_streams_done()
    assert settled == [("client_closed", USAGE)]  # from the usage the provider reported at the very end

    gone = weakref.ref(stream)
    del stream, body
    await asyncio.sleep(0)
    gc.collect()
    assert gone() is None and finishing() is None  # a gateway that kept each one would grow with every client that leaves


@pytest.mark.asyncio
async def test_a_stream_past_the_gateway_s_limit_says_it_timed_out():
    stream = _scripted((), Books(), keepalive_s=0, max_s=-1.0)  # its time was over before the provider wrote
    text = "".join([part async for part in stream.body()])
    await stream.close()
    error = json.loads(text.split("data: ")[-1])["error"]
    assert "504" in error["message"] and "limit of -1 s" in error["message"]


class Settled(Books):
    """Books that record how each stream they settle ended."""

    def __init__(self):
        self.outcomes: list[str] = []

    async def settle(self, result):
        self.outcomes.append(result.outcome)


@pytest.mark.asyncio
async def test_a_stream_that_fails_after_its_client_left_still_counts_against_the_provider():
    books, closes, failure = Settled(), [], ProviderError.unavailable("p", "the provider's stream broke off")
    stream = _scripted([TextDelta("hi"), failure], books, closes)
    body = stream.body()
    await anext(body)
    await body.aclose()
    await stream.close()
    async with asyncio.timeout(30):
        await streaming.finishing_streams_done()
    assert books.outcomes == ["client_closed"]
    assert closes == [failure]  # what the provider's breaker learns from


@pytest.mark.asyncio
async def test_a_client_gone_before_the_first_byte_is_settled_with_finishing_turned_off_too():
    books, closes = Settled(), []
    stream = _scripted([TextDelta("hi")], books, closes, finish_after_client_leaves=False)
    await stream.close()  # the body was never started, so nothing was being read
    assert books.outcomes == ["client_closed"] and closes == [None]


@pytest.mark.asyncio
async def test_a_call_cancelled_mid_stream_is_settled_before_it_ends():
    # The gateway cancels a response by its cancel scope (a deadline, a middleware): what ends the stream must
    # not be cancelled with it, or the call is never billed.
    books, closes, never = Settled(), [], asyncio.Event()
    stream = _scripted([TextDelta("hi"), never], books, closes, finish_after_client_leaves=False)
    sent = []

    async def send(message):
        sent.append(message)
        if len(sent) == 3:  # the head, the role and "hi"
            scope.cancel()

    async def receive():
        await asyncio.Event().wait()

    with anyio.CancelScope() as scope:
        await EventStreamResponse(stream, headers={})(
            {"type": "http", "asgi": {"spec_version": "2.4"}}, receive, send)
    assert scope.cancelled_caught
    assert books.outcomes == ["client_closed"] and closes == [None]


def test_shutdown_ends_the_streams_still_finishing_without_a_wait():
    async def shutdown() -> tuple[list[str], float]:
        books = Settled()
        stream = _scripted([TextDelta("hi"), asyncio.Event()], books)
        await stream.close()  # its client left: it finishes in the background, and never will
        began = asyncio.get_running_loop().time()
        await streaming.stop_finishing_streams()
        return books.outcomes, asyncio.get_running_loop().time() - began

    assert run_in_virtual_time(shutdown()) == (["client_closed"], 0.0)


async def _all_of(stream: ChatCompletionStream) -> list[str]:
    return [part async for part in stream.body()]


def test_the_end_of_a_stream_waits_fifteen_seconds_for_books_that_hang():
    # Its books may need the budget store, then a row the disk refused (usage_writer.USAGE_INSERT_TIMEOUT_S, 5 s).
    # A client that has its whole answer waits no longer than this for its connection to end.
    async def books_that_take(seconds: float) -> tuple[list[str], float]:
        class Slow(Settled):
            async def settle(self, result):
                await asyncio.sleep(seconds)
                await super().settle(result)

        books, began = Slow(), asyncio.get_running_loop().time()
        stream = _scripted([TextDelta("hi")], books)
        assert (await _all_of(stream))[-1].endswith("data: [DONE]\n\n")
        await stream.close()
        return books.outcomes, asyncio.get_running_loop().time() - began

    assert run_in_virtual_time(books_that_take(14.0)) == (["finished"], pytest.approx(14.0))
    assert run_in_virtual_time(books_that_take(20.0)) == ([], pytest.approx(15.0))


# --- Chunks that wait are written together ------------------------------------------------------------

LONG = [TextDelta(f"w{n} ") for n in range(150)] + [  # more than the queue holds
    ToolCallDelta(0, id="c", name="f"), *(ToolCallDelta(0, arguments=part) for part in ('{"a"', ":1", "}")),
    TextDelta("half \ud83d"), TextDelta("\ude00 whole"), RefusalDelta("no")]


async def _written(monkeypatch, *, behind: bool, last=None) -> tuple[list[str], streaming.StreamResult]:
    """What the body writes when each event finds it waiting, or (behind) when it finds many of them there."""
    monkeypatch.setattr(streaming.time, "time", lambda: 1_800_000_000.0)

    async def provider():
        for event in LONG:
            yield event
            if not behind:
                await asyncio.sleep(0.001)
        yield last or StreamEnd(InferRouteResponse(content="x", model="m", provider="p", usage=USAGE))

    async def on_close(error):
        pass

    async def events():
        async for event in provider():
            if isinstance(event, Exception):
                raise event
            yield event

    stream = ChatCompletionStream(OpenedStream("p", StreamStart("r", "m"), events(), on_close), Books(),
                                  include_usage=True, started_at=time.monotonic())
    writes = [part async for part in stream.body()]
    await stream.close()
    return writes, stream.result


@pytest.mark.parametrize("last", [None, ProviderError.unavailable("p", "the provider's stream broke off")],
                         ids=["finished", "broke-off"])
def test_a_stream_that_fell_behind_sends_the_same_bytes_in_fewer_writes(monkeypatch, last):
    """PERF-R3-STREAMS: a write for every chunk kept a process that was behind behind."""
    # In virtual time the next event comes once the body waits: a real millisecond can be over before it does.
    on_time, told = run_in_virtual_time(_written(monkeypatch, behind=False, last=last))
    behind, told_behind = run_in_virtual_time(_written(monkeypatch, behind=True, last=last))
    assert "".join(behind) == "".join(on_time)
    assert len(on_time) > len(LONG) and len(behind) < 10
    assert told.usage == told_behind.usage and told.relayed_bytes == told_behind.relayed_bytes > 0
    assert (told.outcome, told.finish_reason) == (told_behind.outcome, told_behind.finish_reason)


@pytest.mark.asyncio
async def test_what_came_before_an_event_the_gateway_cannot_write_still_goes_out(monkeypatch):
    written = ChatCompletionStream._content_chunk

    def breaks_at_w7(self, event):
        if event == TextDelta("w7 "):
            raise RuntimeError("a bug")
        return written(self, event)

    monkeypatch.setattr(ChatCompletionStream, "_content_chunk", breaks_at_w7)
    writes, result = await _written(monkeypatch, behind=True)
    assert "w6 " in "".join(writes) and "w8 " not in "".join(writes) and '"error"' in writes[-1]
    assert result.outcome == "upstream_error" and isinstance(result.error, RuntimeError)


@pytest.mark.asyncio
@pytest.mark.parametrize("taken,relayed", [(1, 0), (2, 0), (3, len("first"))])
async def test_a_write_the_client_left_in_counts_as_nothing_it_got(taken, relayed):
    """Up to 64 events leave in one write, and all of them were counted, and billed by, before it went out."""
    more, never = asyncio.Event(), asyncio.Event()

    async def provider():
        yield TextDelta("first")
        await more.wait()
        for _ in range(20):
            yield TextDelta("lost ")
        await never.wait()

    async def on_close(error):
        pass

    stream = ChatCompletionStream(OpenedStream("p", StreamStart("r", "m"), provider(), on_close), Books(),
                                  include_usage=False, started_at=time.monotonic(), finish_after_client_leaves=False)
    body = stream.body()
    for number in range(taken):  # the role, "first", then the twenty in one write
        if number == 2:
            more.set()
            await asyncio.sleep(0.01)
        chunk = await anext(body)
    assert chunk.count("lost") == (20 if taken == 3 else 0)
    await body.aclose()  # the client left while the last of them was going out
    await stream.close()
    assert stream.result.relayed_bytes == relayed


@pytest.mark.asyncio
async def test_the_usage_chunk_and_the_books_see_the_same_bytes():
    """A half letter goes out with the closing chunks, whose usage chunk may state a cost by the bytes."""
    seen = []

    class Seeing(Books):
        def summary(self, result):
            seen.append(result.relayed_bytes)
            return super().summary(result)

    async def provider():
        yield TextDelta("ab\ud83d")
        yield StreamEnd(InferRouteResponse(content="x", model="m", provider="p", usage=USAGE), usage_reported=False)

    async def on_close(error):
        pass

    stream = ChatCompletionStream(OpenedStream("p", StreamStart("r", "m"), provider(), on_close), Seeing(),
                                  include_usage=True, started_at=time.monotonic())
    assert "[DONE]" in "".join([part async for part in stream.body()])
    await stream.close()
    assert seen == [stream.result.relayed_bytes] and seen[0] > 2
