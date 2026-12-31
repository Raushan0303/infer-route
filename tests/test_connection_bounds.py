"""What a client can have the server hold before there is a request to look at (app/serve.py GatewayConnection).

It needs no key for this, and no limit of the gateway's saw it: 50 MB of headers were 0.5 to 2.4 GB of memory, and
37 MB of small requests sent ahead of their replies 3 GB.
"""
import asyncio
import contextlib
import logging
import re
from types import SimpleNamespace

import pytest
from starlette.requests import Request
from starlette.responses import PlainTextResponse
from uvicorn.server import ServerState

from app.serve import MAX_HEAD_BYTES, MAX_HEADERS, MAX_REQUESTS_AHEAD, production_config
from tests.gateway.test_reply_held import PATIENCE, asked, served, timers
from tests.virtual_time import run_in_virtual_time

HEAD = b"POST / HTTP/1.1\r\nHost: test\r\n"
GET = b"GET / HTTP/1.1\r\nHost: test\r\n\r\n"


async def _sizes(scope, receive, send):
    """Says how much came: of headers, and of the body."""
    request = Request(scope, receive)
    body = await request.body()
    await PlainTextResponse(f"{sum(len(name) + len(value) for name, value in request.headers.raw)} {len(body)}")(scope, receive, send)


async def _answers(*parts: bytes, port: int, answers: int = 1) -> list[bytes]:
    """The bodies of the first replies; fewer when the connection was closed before."""
    reader, writer = await asked(port, b"")
    got = []
    try:
        for part in parts:
            writer.write(part)
            await writer.drain()
            await asyncio.sleep(0)
        for _ in range(answers):
            head = await reader.readuntil(b"\r\n\r\n")
            length = int(head.lower().partition(b"content-length: ")[2].partition(b"\r\n")[0])
            got.append(head[9:13] + await reader.readexactly(length))
    except (ConnectionError, asyncio.IncompleteReadError):
        pass
    finally:
        writer.close()
    return got


def _headers(size: int) -> bytes:
    lines = b"".join(b"x-%05d: %s\r\n" % (i, b"v" * 988) for i in range(size // 1000))
    return lines + b"x-last: " + b"v" * (size - len(lines) - 10) + b"\r\n"


@pytest.mark.asyncio
@pytest.mark.parametrize("line, end, body", [(HEAD, b"Content-Length: 3\r\n\r\nabc", 3), (b"GET / HTTP/1.1\r\nHost: test\r\n", b"\r\n", 0)])
async def test_headers_up_to_the_bound_are_taken_and_as_often_as_the_connection_is_used(line, end, body):
    headers = _headers(MAX_HEAD_BYTES - len(line) - len(end))
    request = line + headers + end
    async with served(_sizes) as port:
        answers = await _answers(*[request[:1000], request[1000:]] * 3, port=port, answers=3)
    assert len(answers) == 3 and len(set(answers)) == 1
    status, of_headers, of_body = map(int, answers[0].split())
    assert (status, of_body) == (200, body) and 60_000 < of_headers < MAX_HEAD_BYTES


@pytest.mark.asyncio
async def test_as_many_headers_as_the_bound_are_taken_and_no_more():
    """Each may be five bytes: 256 KB of them were about 6 MB of memory, on every connection."""
    async with served(_sizes) as port:
        for more, status in ((MAX_HEADERS - 1, b"200 "), (MAX_HEADERS, b"400 ")):
            [answer] = await _answers(b"GET / HTTP/1.1\r\nHost: test\r\n" + b"a: b\r\n" * more + b"\r\n", port=port)
            assert answer.startswith(status)


@pytest.mark.asyncio
@pytest.mark.parametrize("sent", [HEAD + _headers(600_000), HEAD + b"x-long: " + b"a" * 600_000, b"GET /" + b"a" * 600_000,
                                  HEAD + b"Transfer-Encoding: chunked\r\n\r\n3\r\nabc\r\n0\r\n" + _headers(600_000)],
                         ids=["many headers", "a long one", "a long address", "headers after the body"])
async def test_what_is_no_body_and_never_ends_is_refused(sent):
    """Nothing after it is read, so the answer may be lost on the way: what matters is that the connection is closed."""
    async with served(_sizes) as port:
        reader, writer = await asked(port, b"")
        try:
            for start in range(0, len(sent), 10_000):
                writer.write(sent[start:start + 10_000])
                await writer.drain()
            async with asyncio.timeout(20):
                answer = await reader.read(-1)
        except ConnectionError:
            answer = b""
        assert not answer or answer.startswith(b"HTTP/1.1 400 ") and b"headers are too large" in answer
        writer.close()


@pytest.mark.asyncio
async def test_a_large_body_is_no_head_however_it_is_sent():
    body = b"a" * 3_000_000
    chunks = b"".join(b"%x\r\n%b\r\n" % (len(body[i:i + 9_000]), body[i:i + 9_000]) for i in range(0, len(body), 9_000))
    async with served(_sizes) as port:
        whole = await _answers(HEAD + b"Content-Length: 3000000\r\n\r\n", body, port=port)
        in_chunks = await _answers(HEAD + b"Transfer-Encoding: chunked\r\n\r\n", chunks, b"0\r\n\r\n", port=port)
    assert [answer.rpartition(b" ")[2] for answer in whole + in_chunks] == [b"3000000"] * 2


@pytest.mark.asyncio
async def test_a_few_requests_may_be_sent_ahead_and_no_more():
    async with served(_sizes) as port:
        ahead = await _answers(GET * (1 + MAX_REQUESTS_AHEAD), port=port, answers=1 + MAX_REQUESTS_AHEAD)
        assert ahead == [b"200 8 0"] * (1 + MAX_REQUESTS_AHEAD)
        reader, writer = await asked(port, GET * 10_000)
        try:
            async with asyncio.timeout(20):
                answer = await reader.read(-1)  # to its end: the connection was closed
        except ConnectionError:
            answer = b""
        assert answer.count(b"HTTP/1.1 200") <= 1 + MAX_REQUESTS_AHEAD
        writer.close()


class Socket(asyncio.Transport):
    """A connection's other side: what was answered, and whether it was closed, or given up with what was unsent."""

    def __init__(self, reads: bool = True):
        super().__init__({"socket": SimpleNamespace(getpeername=lambda: ("127.0.0.1", 1), getsockname=lambda: ("127.0.0.1", 2),
                                                    fileno=lambda: -1)})
        self.answered, self.closed, self.reads, self.aborted = b"", False, reads, False

    def get_write_buffer_size(self) -> int:
        return 0 if self.reads or self.aborted else len(self.answered)

    def abort(self) -> None:
        self.closed = self.aborted = True

    def write(self, data) -> None:
        self.answered += data

    def close(self) -> None:
        self.closed = True

    def is_closing(self) -> bool:
        return self.closed

    def pause_reading(self) -> None:
        """The server asks for it past one request sent ahead, or much of a body."""

    resume_reading = pause_reading


@contextlib.asynccontextmanager
async def _connection(app=None, *, reads: bool = True):
    """The server's side of one connection, whose calls do not end by themselves."""
    async def waits(scope, receive, send):
        await asyncio.Event().wait()

    app = app or waits
    config, state, connection = production_config(app), ServerState(), Socket(reads)
    config.load()
    protocol = config.http_protocol_class(config=config, server_state=state, app_state={})
    protocol.connection_made(connection)
    try:
        yield protocol, connection
    finally:
        protocol.connection_lost(None)
        for task in state.tasks:
            task.cancel()
        await asyncio.gather(*state.tasks, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize("before", [b"", GET, HEAD + b"Content-Length: 3\r\n\r\nabc"],
                         ids=["the first", "after a request", "after a body"])
async def test_a_head_may_have_64_kib_and_not_a_byte_more(before, monkeypatch):
    warned = []
    monkeypatch.setattr(logging.getLogger("uvicorn.error"), "warning", lambda message, *args: warned.append(message))
    async with _connection() as (protocol, connection):
        if before:
            protocol.data_received(before)
        protocol.data_received(HEAD + _headers(64 * 1024 - len(HEAD)))  # and it goes on
        assert not connection.closed and not connection.answered
        protocol.data_received(b"a")
        assert connection.closed and warned == ["Request headers are too large."]
        assert connection.answered[:12] == (b"" if before else b"HTTP/1.1 400")  # a call without its reply runs there


@pytest.mark.asyncio
@pytest.mark.parametrize("taken, one_more, answer", [(HEAD + b"a: b\r\n" * 199, b"a: b\r\n" + b"c", b"HTTP/1.1 400"),
                                                     (GET * 17, GET, b"")],
                         ids=["200 headers", "16 requests behind the one that runs"])
async def test_as_many_as_that_and_not_one_more(taken, one_more, answer):
    async with _connection() as (protocol, connection):
        protocol.data_received(taken)
        assert not connection.closed
        protocol.data_received(one_more)
        assert connection.closed and connection.answered[:12] == answer


@pytest.mark.asyncio
async def test_what_is_wrong_in_two_ways_is_answered_once():
    async with _connection() as (protocol, connection):
        protocol.data_received(HEAD + b"a: b\r\n" * 200 + _headers(MAX_HEAD_BYTES))
        assert connection.closed and connection.answered.count(b"HTTP/1.1 400") == 1


BODY_BROKEN_OFF = HEAD + b"Transfer-Encoding: chunked\r\n\r\n3\r\nabc\r\n"


@pytest.mark.asyncio
@pytest.mark.parametrize("before, sent_of_reply, answered", [
    (b"", 0, [b"400"]),
    (GET, 10, [b"200", b"400"]),  # the reply before it is whole
    (BODY_BROKEN_OFF, 0, [b"400"]),  # what is wrong is in the body of the call that runs
    (GET, 0, []),  # it may have been paid for
    (GET, 5, [b"200"]),
    (BODY_BROKEN_OFF, 5, [b"200"]),
    (GET + BODY_BROKEN_OFF, 0, []),
], ids=["nothing", "a reply", "half a body", "a call that runs", "half a reply", "half a reply to half a body", "a call and half a body"])
async def test_a_400_is_never_read_as_another_request_s_answer(before, sent_of_reply, answered):
    """17 requests sent while a large reply went out: the 400 was written inside that reply."""
    async def app(scope, receive, send):
        if sent_of_reply:
            await send({"type": "http.response.start", "status": 200, "headers": [(b"content-length", b"10")]})
            await send({"type": "http.response.body", "body": b"a" * sent_of_reply, "more_body": sent_of_reply < 10})
        if sent_of_reply < 10:
            await asyncio.Event().wait()

    async with _connection(app) as (protocol, connection):
        if before:
            protocol.data_received(before)
            for _ in range(5):
                await asyncio.sleep(0)  # the call runs
        assert not connection.closed
        protocol.data_received(b"no HTTP\r\n\r\n")
        assert connection.closed
        assert re.findall(rb"HTTP/1\.1 (\d+)", connection.answered) == answered


@pytest.mark.parametrize("sent, then, closed_first", [
    (GET, None, True),  # unused for 5 s
    (GET * 3, None, True),
    (GET * (2 + MAX_REQUESTS_AHEAD), None, True),
    (GET[:-2] + b"Connection: close\r\n\r\n", None, True),
    (GET, "shutdown", True),
    (GET, "pause_writing", False),
], ids=["one", "three", "one too many ahead", "the last by its own words", "a stop", "the next reply cannot begin"])
def test_a_client_that_takes_none_of_its_small_replies_is_let_go_of(sent, then, closed_first):
    """Each way to close a connection first sends what is unsent, so for such a client none of them ended. No layer of
    the gateway is here: a refusal, or the answer to a browser's preflight, is timed like any reply."""
    async def scenario() -> None:
        async with _connection(_sizes, reads=False) as (protocol, connection):
            protocol.data_received(sent)
            await asyncio.sleep(1)
            assert connection.answered.count(b"HTTP/1.1 200")
            if then:
                getattr(protocol, then)()
            if then == "pause_writing":
                protocol.data_received(GET)
            await asyncio.sleep(PATIENCE - 2)
            assert connection.closed == closed_first and not connection.aborted
            await asyncio.sleep(2)
            assert connection.aborted

    run_in_virtual_time(scenario())


def test_a_client_that_hangs_up_leaves_no_timer_behind():
    async def scenario() -> None:
        async with _connection(_sizes, reads=False) as (protocol, connection):
            protocol.data_received(GET[:-2] + b"Connection: close\r\n\r\n")
            await asyncio.sleep(1)
            assert connection.answered and timers() == 1
            protocol.connection_lost(None)
            assert not timers()

    run_in_virtual_time(scenario())
