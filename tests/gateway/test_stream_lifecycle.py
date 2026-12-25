"""How a streamed reply ends: exactly once, however it ends, with the books written after the reply.

ChatCompletionStream and EventStreamResponse driven directly over ASGI, with
a scripted provider stream, so each way a stream can end is exact.
"""
import asyncio
import time

import pytest

from app.adapters.errors import FailureKind, ProviderError
from app.adapters.stream_events import StreamEnd, StreamStart, TextDelta
from app.gateway.models import InferRouteResponse, InferRouteUsage
from app.gateway.streaming import ChatCompletionStream, EventStreamResponse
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
    assert [outcome for outcome, _ in books.settled] == ["client_closed"]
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
    assert '"code":"upstream_error"' in body and "[DONE]" not in body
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
