"""How a streamed reply ends: exactly once, however it ends, with the books written after the reply.

ChatCompletionStream and EventStreamResponse driven directly over ASGI, with
a scripted provider stream, so each way a stream can end is exact.
"""
import asyncio
import json
import time

import pytest

from app.adapters.errors import FailureKind, ProviderError
from app.adapters.stream_events import StreamEnd, StreamStart, TextDelta
from app.gateway.models import InferRouteResponse, InferRouteUsage
from app.gateway import streaming
from app.gateway.streaming import (
    ChatCompletionStream,
    EventStreamResponse,
    finishing_streams_done,
    stop_finishing_streams,
)
from app.routing.pricing import CallCost
from app.routing.routing_service import OpenedStream

SCOPE = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"}, "method": "POST", "path": "/",
         "headers": []}
START = StreamStart("msg_1", "claude-sonnet-5-5", usage=InferRouteUsage(input_tokens=10, output_tokens=0))
REPLY = InferRouteResponse(content="hi", model="claude-sonnet-5-5", provider="anthropic",
                           usage=InferRouteUsage(input_tokens=10, output_tokens=2))


class Books:
    """Records each settlement, and how many ASGI messages had gone out by then."""

    def __init__(self, sent: list | None = None, fail: bool = False):
        self.settled = []
        self._sent = sent if sent is not None else []
        self._fail = fail

    def summary(self, result):
        return CallCost(usd=0.0, status="priced"), {}

    async def settle(self, result):
        self.settled.append((result.outcome, len(self._sent)))
        if self._fail:
            raise RuntimeError("usage store bug")


def opened(*events, closes: list) -> OpenedStream:
    async def provider():
        for event in events:
            if isinstance(event, BaseException):
                raise event
            if isinstance(event, asyncio.Event):
                await event.wait()
                continue
            yield event

    async def on_close(error):
        closes.append(error)

    return OpenedStream("anthropic", START, provider(), on_close)


def response(stream: ChatCompletionStream) -> EventStreamResponse:
    return EventStreamResponse(stream, headers={})


async def receive():
    await asyncio.Event().wait()  # spec 2.4: the server never reports a disconnect this way


@pytest.mark.asyncio
async def test_the_books_are_written_once_after_the_last_chunk_went_out():
    sent, closes = [], []
    books = Books(sent)
    stream = ChatCompletionStream(opened(TextDelta("hi"), StreamEnd(REPLY), closes=closes), books,
                                  include_usage=False, started_at=time.monotonic())

    async def send(message):
        sent.append(message)

    await response(stream)(SCOPE, receive, send)
    assert sent[-1] == {"type": "http.response.body", "body": b"", "more_body": False}
    assert books.settled == [("finished", len(sent))]  # after the client had all of it
    assert closes == [None]
    await stream.close()
    assert len(books.settled) == 1  # closing again changes nothing


@pytest.mark.asyncio
async def test_a_client_gone_before_the_first_chunk_still_closes_the_provider_and_settles():
    closes = []
    books = Books()
    stream = ChatCompletionStream(opened(TextDelta("hi"), StreamEnd(REPLY), closes=closes), books,
                                  include_usage=False, started_at=time.monotonic())

    async def send(message):
        raise OSError("the client went away")  # before even the status line

    with pytest.raises(Exception):
        await response(stream)(SCOPE, receive, send)
    await finishing_streams_done(timeout_s=5)  # package 6: the provider's reply is read to its end first
    assert [outcome for outcome, _ in books.settled] == ["client_closed"]
    assert stream.result.reply == REPLY  # billed from the reply the provider finished
    assert closes == [None]  # a client leaving is no failure of the provider's


@pytest.mark.asyncio
async def test_a_cancelled_request_still_settles():
    closes, sent = [], []
    stalled = asyncio.Event()
    books = Books(sent)
    stream = ChatCompletionStream(opened(TextDelta("hi"), stalled, StreamEnd(REPLY), closes=closes), books,
                                  include_usage=False, started_at=time.monotonic())

    async def send(message):
        sent.append(message)

    task = asyncio.create_task(response(stream)(SCOPE, receive, send))
    while len(sent) < 3:  # the status line, the role chunk, "hi"
        await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    # Package 6: the provider is still writing a reply it will bill, so the stream is finished in the
    # background and settled from that reply, not at once with an estimate.
    assert books.settled == [] and closes == []
    stalled.set()
    await finishing_streams_done(timeout_s=5)
    assert [outcome for outcome, _ in books.settled] == ["client_closed"]
    assert stream.result.reply == REPLY and stream.result.usage == REPLY.usage
    assert closes == [None]


@pytest.mark.asyncio
async def test_shutdown_ends_a_stream_still_finishing_after_its_client_left_and_it_settles():
    closes, sent = [], []
    stalled = asyncio.Event()  # never set: the provider would write for good
    books = Books(sent)
    stream = ChatCompletionStream(opened(TextDelta("hi"), stalled, StreamEnd(REPLY), closes=closes), books,
                                  include_usage=False, started_at=time.monotonic())

    async def send(message):
        sent.append(message)

    task = asyncio.create_task(response(stream)(SCOPE, receive, send))
    while len(sent) < 3:
        await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await stop_finishing_streams()
    assert [outcome for outcome, _ in books.settled] == ["client_closed"]  # with what it knew: an estimate
    assert stream.result.reply is None and closes == [None]


@pytest.mark.asyncio
async def test_a_stream_left_the_moment_shutdown_begins_still_settles():
    # Cancelled before its first step, the finishing task never ran: no row, no charge, the hold left to expire.
    books, closes = Books(), []
    stream = ChatCompletionStream(opened(TextDelta("hi"), asyncio.Event(), closes=closes), books,
                                  include_usage=False, started_at=time.monotonic())
    await stream.close()
    await stop_finishing_streams()
    assert [outcome for outcome, _ in books.settled] == ["client_closed"] and closes == [None]


class SlowBooks(Books):
    """A settlement that takes a few steps of the loop, as a store's does, and counts only when it got to its end."""

    async def settle(self, result):
        for _ in range(5):
            await asyncio.sleep(0)
        await super().settle(result)


@pytest.mark.asyncio
@pytest.mark.parametrize("finish", [True, False], ids=["finished-for-the-bill", "cut-off"])
async def test_a_request_cancelled_again_and_again_still_settles_once(finish):
    """A server made to stop cancels the request's own task, which a shield of anyio's does not keep out: the row of a
    stream whose books were half written was lost, and so was its place."""
    steps = 0
    while True:
        closes, sent = [], []
        books = SlowBooks(sent)
        stream = ChatCompletionStream(opened(TextDelta("hi"), StreamEnd(REPLY), closes=closes), books,
                                      include_usage=False, started_at=time.monotonic(), finish_after_client_leaves=finish)

        async def send(message, sent=sent):
            sent.append(message)

        task = asyncio.create_task(response(stream)(SCOPE, receive, send))
        for _ in range(steps):
            await asyncio.sleep(0)
        if task.done():
            break
        while not task.done():
            task.cancel()
            await asyncio.sleep(0)
        if steps:  # else it never began, and the response with it
            await stop_finishing_streams()
            assert (len(books.settled), closes) == (1, [None]), steps
        steps += 1
    assert steps > 10


@pytest.mark.asyncio
async def test_with_finishing_off_a_cancelled_request_settles_at_once():
    closes, sent = [], []
    books = Books(sent)
    stream = ChatCompletionStream(opened(TextDelta("hi"), asyncio.Event(), StreamEnd(REPLY), closes=closes), books,
                                  include_usage=False, started_at=time.monotonic(), finish_after_client_leaves=False)

    async def send(message):
        sent.append(message)

    task = asyncio.create_task(response(stream)(SCOPE, receive, send))
    while len(sent) < 3:
        await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert [outcome for outcome, _ in books.settled] == ["client_closed"]
    assert closes == [None]


@pytest.mark.asyncio
async def test_a_provider_failure_part_way_reaches_the_breaker():
    failure = ProviderError("anthropic", FailureKind.PROVIDER, 529, "Overloaded")
    closes = []
    books = Books()
    stream = ChatCompletionStream(opened(TextDelta("hi"), failure, closes=closes), books,
                                  include_usage=False, started_at=time.monotonic())
    sent = []

    async def send(message):
        sent.append(message)

    await response(stream)(SCOPE, receive, send)
    body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body").decode()
    assert '"code":"stream_cut_off_maybe_billed"' in body and "[DONE]" not in body  # changed on purpose (package 6)
    assert closes == [failure] and [o for o, _ in books.settled] == ["upstream_error"]


@pytest.mark.asyncio
async def test_a_gateway_bug_part_way_is_an_internal_error_that_leaks_nothing():
    closes, sent = [], []
    stream = ChatCompletionStream(opened(TextDelta("hi"), KeyError("secret detail"), closes=closes), Books(),
                                  include_usage=False, started_at=time.monotonic())

    async def send(message):
        sent.append(message)

    await response(stream)(SCOPE, receive, send)
    body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body").decode()
    assert '"code":"internal_error"' in body and "secret detail" not in body


@pytest.mark.asyncio
async def test_a_failing_settlement_is_logged_not_raised(caplog):
    closes, sent = [], []
    stream = ChatCompletionStream(opened(StreamEnd(REPLY), closes=closes), Books(fail=True),
                                  include_usage=False, started_at=time.monotonic())

    async def send(message):
        sent.append(message)

    await response(stream)(SCOPE, receive, send)  # does not raise
    assert "Settling a stream" in caplog.text


@pytest.mark.asyncio
async def test_a_gateway_bug_in_the_body_ends_the_providers_stream_and_settles_at_once():
    # Package 6: the body failing on its own is not a client that left. The stream ends there, as before:
    # the provider's stream is closed and the books are written at once, not after the provider finishes.
    closes, sent = [], []
    books = Books(sent)
    stalled = asyncio.Event()  # never set: the provider would go on writing
    stream = ChatCompletionStream(opened(TextDelta("hi"), TextDelta("there"), stalled, StreamEnd(REPLY),
                                         closes=closes), books, include_usage=False, started_at=time.monotonic())
    event = stream._chunks.event

    def formatter_with_a_bug(item):
        if item == TextDelta("there"):
            raise RuntimeError("a bug formatting a chunk")
        return event(item)

    stream._chunks.event = formatter_with_a_bug

    async def send(message):
        sent.append(message)

    async with asyncio.timeout(5):
        await response(stream)(SCOPE, receive, send)
    body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body").decode()
    assert '"code":"internal_error"' in body and "[DONE]" not in body
    assert [outcome for outcome, _ in books.settled] == ["upstream_error"]
    assert len(closes) == 1 and stream._reader.done()  # the provider's stream was ended, not read on
    assert not [task for task in streaming._finishing if not task.done()]  # nothing left finishing


def _body_of(sent: list) -> str:
    return b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body").decode()


async def _set_later(event: asyncio.Event, seconds: float) -> None:
    await asyncio.sleep(seconds)
    event.set()


@pytest.mark.asyncio
async def test_a_silent_provider_gets_keep_alive_comments_so_idle_proxies_keep_the_stream():
    # G2: while the model thinks, nothing else would reach the client, and a proxy that closes idle
    # connections (often after 60 s) would cut the stream. An SSE comment line keeps bytes flowing.
    closes, sent = [], []
    thinking = asyncio.Event()
    stream = ChatCompletionStream(opened(TextDelta("hi"), thinking, TextDelta(" there"), StreamEnd(REPLY),
                                         closes=closes), Books(sent), include_usage=False,
                                  started_at=time.monotonic(), keepalive_s=0.01)

    async def send(message):
        sent.append(message)
        if _body_of(sent).count(": keep-alive") >= 3:
            thinking.set()  # the silence ends once three went out, however slow the machine

    await response(stream)(SCOPE, receive, send)
    body = _body_of(sent)
    silent = body[body.index('"hi"'):body.index('" there"')]
    assert silent.count(": keep-alive\n\n") >= 3
    assert body.endswith("data: [DONE]\n\n") and ": keep-alive" not in body[body.index('" there"'):]


@pytest.mark.asyncio
@pytest.mark.parametrize("keepalive_s,thinking_s", [(5.0, 0.0), (0.0, 0.2)], ids=["flowing", "turned-off"])
async def test_no_keep_alive_comment_while_events_flow_or_when_turned_off(keepalive_s, thinking_s):
    closes, sent = [], []
    thinking = asyncio.Event()
    stream = ChatCompletionStream(opened(TextDelta("hi"), thinking, StreamEnd(REPLY), closes=closes),
                                  Books(sent), include_usage=False, started_at=time.monotonic(),
                                  keepalive_s=keepalive_s)

    async def send(message):
        sent.append(message)

    wake = asyncio.create_task(_set_later(thinking, thinking_s))
    await response(stream)(SCOPE, receive, send)
    await wake
    assert ": keep-alive" not in _body_of(sent)


@pytest.mark.asyncio
async def test_a_stream_past_its_longest_run_ends_with_an_error_event_that_says_maybe_billed():
    # stream_max_s: the provider was writing a reply it bills, so the error event says maybe, and the
    # provider's breaker is not blamed for the gateway's own limit.
    closes, sent = [], []
    books = Books(sent)
    forever = asyncio.Event()
    stream = ChatCompletionStream(opened(TextDelta("hi"), forever, StreamEnd(REPLY), closes=closes), books,
                                  include_usage=False, started_at=time.monotonic(), keepalive_s=0, max_s=0.2)

    async def send(message):
        sent.append(message)

    async with asyncio.timeout(5):
        await response(stream)(SCOPE, receive, send)
    events = [json.loads(line[len("data: "):]) for line in _body_of(sent).split("\n\n") if line.startswith("data: {")]
    error = events[-1]["error"]
    assert (error["code"], error["billed"]) == ("stream_cut_off_maybe_billed", "maybe")
    assert "0.2 s" in error["message"] and "[DONE]" not in _body_of(sent)
    assert [outcome for outcome, _ in books.settled] == ["upstream_error"]
    [closed_with] = closes
    assert closed_with.provider_answered  # the breaker hears of no provider failure


async def _left_mid_stream(provider_events: tuple, books: Books) -> ChatCompletionStream:
    """A stream whose client left after its first chunk: it is now finishing in the background."""
    closes, sent = [], []
    stream = ChatCompletionStream(opened(*provider_events, closes=closes), books, include_usage=False,
                                  started_at=time.monotonic(), keepalive_s=0)

    async def send(message):
        sent.append(message)

    task = asyncio.create_task(response(stream)(SCOPE, receive, send))
    while len(sent) < 3:
        await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    return stream


@pytest.mark.asyncio
async def test_shutdown_lets_a_finishing_stream_end_within_the_grace_and_ends_the_rest():
    soon, never = asyncio.Event(), asyncio.Event()
    quick_books, stuck_books = Books(), Books()
    quick = await _left_mid_stream((TextDelta("hi"), soon, StreamEnd(REPLY)), quick_books)
    stuck = await _left_mid_stream((TextDelta("hi"), never, StreamEnd(REPLY)), stuck_books)
    asyncio.get_running_loop().call_later(0.05, soon.set)
    started = time.monotonic()
    await streaming.drain_finishing_streams(grace_s=0.5)
    assert time.monotonic() - started < 2
    assert quick.result.reply == REPLY  # ended within the grace: billed from the provider's usage
    assert stuck.result.reply is None  # ended by shutdown: settled with what it knew
    assert len(quick_books.settled) == len(stuck_books.settled) == 1
    assert not [task for task in streaming._finishing if not task.done()]
