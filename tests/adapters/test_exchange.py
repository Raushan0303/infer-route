"""Which closes leave a request unread: from the steps httpcore reports, and when each came.

A server that closes an idle kept connection as a request arrives closes it
within a round trip of the request starting to go out, and never reads it. A
server that read the request and worked on it, then dropped the connection,
closes it later, and may have run the call. Only the first is sent again.
"""
import h11
import httpcore
import pytest

from app.adapters.exchange import IDLE_CLOSE_WINDOW_S, Exchange, _ObservedStream

# What httpcore raises when the server closes before any byte of answer.
DISCONNECTED = httpcore.RemoteProtocolError("Server disconnected without sending a response.")


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class ClosedStream:
    """A connection's stream the server closed: `head` (maybe nothing) is all it gives before the end."""

    def __init__(self, head: bytes) -> None:
        self._left = [head] if head else []

    async def read(self, max_bytes: int, timeout: float | None = None) -> bytes:  # noqa: ASYNC109 - httpcore's stream interface names it
        return self._left.pop(0) if self._left else b""


async def _closed_before_its_answer(after_s: float, *, kept: bool = True, written: bool = True,
                                    reported_after_s: float = 0.0, error: Exception = DISCONNECTED,
                                    head: bytes = b"", reads_observed: bool = True) -> Exchange:
    """One request whose answer's head never came whole: the read failed `after_s` after the request went out.

    httpcore reports the request written `reported_after_s` after it started
    going out: anyio yields to the event loop after each write, and a loop
    busy just then holds the report back. The connection's stream reads
    `head` and then the end, as the network backend reports it
    (observe_answer_bytes); reads_observed=False leaves it unreported.
    """
    clock = Clock()
    exchange = Exchange(clock)
    record = exchange.extensions["trace"]
    if not kept:
        await record("connection.connect_tcp.started", {})
        await record("connection.connect_tcp.complete", {})
    await record("http11.send_request_headers.started", {})
    await record("http11.send_request_headers.complete", {})
    await record("http11.send_request_body.started", {})
    clock.now += reported_after_s
    if written:
        await record("http11.send_request_body.complete", {})
    else:  # httpcore swallows a write error and reads on: a server may answer early
        await record("http11.send_request_body.failed", {"exception": httpcore.WriteError("broken pipe")})
    await record("http11.receive_response_headers.started", {})
    if reads_observed:
        stream = _ObservedStream(ClosedStream(head))
        while await stream.read(4096):
            pass
    clock.now += after_s - reported_after_s
    await record("http11.receive_response_headers.failed", {"exception": error})
    return exchange


@pytest.mark.asyncio
@pytest.mark.parametrize("after_s", [0.0001, IDLE_CLOSE_WINDOW_S], ids=["a round trip", "the window"])
async def test_a_kept_connection_closed_as_the_request_arrived_left_it_unread(after_s):
    assert (await _closed_before_its_answer(after_s)).closed_unread


@pytest.mark.asyncio
@pytest.mark.parametrize("after_s", [IDLE_CLOSE_WINDOW_S + 0.001, 1.0, 120.0])
async def test_a_kept_connection_closed_after_the_server_held_the_request_may_have_run_it(after_s):
    # A reply that is not streamed sends nothing until it is done: a server
    # (or a proxy in front of it) that dropped the connection while the model
    # wrote is silent all along, and the provider may bill the call.
    assert not (await _closed_before_its_answer(after_s)).closed_unread


@pytest.mark.asyncio
async def test_a_busy_loop_after_the_write_does_not_make_a_late_close_look_early():
    # The loop was busy for 0.9999 s after the request went out, so httpcore
    # reported it written that late; the close came 0.0001 s after the report,
    # 1 s after the request left. The server had the request all that time.
    exchange = await _closed_before_its_answer(1.0, reported_after_s=0.9999)
    assert not exchange.closed_unread


@pytest.mark.asyncio
async def test_a_request_that_never_went_out_whole_was_not_read_however_late_the_close():
    assert (await _closed_before_its_answer(30.0, written=False)).closed_unread


@pytest.mark.asyncio
async def test_a_new_connection_that_closed_at_once_may_have_run_the_request():
    assert not (await _closed_before_its_answer(0.0001, kept=False)).closed_unread


@pytest.mark.asyncio
async def test_an_answer_whose_head_is_not_http_is_unreadable_not_unread():
    error = httpcore.RemoteProtocolError("malformed head")
    error.__cause__ = h11.RemoteProtocolError("bad Content-Length")
    exchange = await _closed_before_its_answer(0.0001, error=error)
    assert exchange.unreadable and not exchange.closed_unread


@pytest.mark.asyncio
async def test_a_transport_that_reports_no_steps_keeps_the_cautious_reading():
    assert not Exchange().closed_unread  # httpx.MockTransport: the request may have run


@pytest.mark.asyncio
@pytest.mark.parametrize("head", [b"H", b"HTTP/1.1 200 OK\r\n"], ids=["one byte", "a status line"])
async def test_a_close_after_part_of_the_answer_came_back_may_have_run_the_request(head):
    # R2C2-01: the server wrote part of its answer, so it had read the request.
    assert not (await _closed_before_its_answer(0.0001, head=head)).closed_unread


@pytest.mark.asyncio
async def test_a_close_whose_reads_were_not_observed_may_have_run_the_request():
    # Nobody can say whether a byte came back: the cautious reading.
    assert not (await _closed_before_its_answer(0.0001, reads_observed=False)).closed_unread
