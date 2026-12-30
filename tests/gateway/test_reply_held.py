"""A large reply counts, and its call lasts, until its client has read it (app/gateway/reply.py, SEC-R6-1).

The server said that a call was over as soon as it had the last byte of its reply. A tenant that read none of its
replies held 8.6 MB for each, past every limit, for as long as it kept the connections open.

These run against the server as production builds it, over a real socket: what the client has not taken is seen there
alone. Where time matters it is the loop's own, moved by hand (tests/virtual_time.py).
"""
import asyncio
import contextlib
import fcntl
import hashlib
import socket
import struct
import termios
from collections.abc import AsyncIterator
from types import SimpleNamespace

import pytest
from starlette.responses import Response, StreamingResponse
from uvicorn.server import ServerState

from app.auth.keys import Limits
from app.core.config import settings
from app.gateway.body import BodiesInFlight
from app.gateway.middleware import BodySizeLimitMiddleware
from app.gateway.reply import PIECE_BYTES, ReplyInPieces, bytes_not_taken
from app.main import app, bodies_in_flight
from app.serve import production_config
from tests.gateway.app_harness import ADMIN_TOKEN, reply, until
from tests.virtual_time import run_in_virtual_time

LARGE = 24 * 1024 * 1024  # more than the sockets of both sides hold


@pytest.fixture
def bodies() -> BodiesInFlight:
    """The real app's."""
    assert not bodies_in_flight.total, "a test before this one left a call open"
    return bodies_in_flight


@contextlib.asynccontextmanager
async def served(asgi) -> AsyncIterator[int]:
    config = production_config(asgi)
    config.load()
    state = ServerState()
    server = await asyncio.get_running_loop().create_server(
        lambda: config.http_protocol_class(config=config, server_state=state, app_state={}), "127.0.0.1", 0)
    try:
        yield server.sockets[0].getsockname()[1]
    finally:
        server.close()
        for connection in list(state.connections):
            connection.transport.abort()
        await until(lambda: not state.tasks)


async def asked(port: int, request: bytes) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
    """A client that has sent its request and reads nothing by itself."""
    client = socket.socket()
    client.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 16 * 1024)
    client.setblocking(False)
    await asyncio.get_running_loop().sock_connect(client, ("127.0.0.1", port))
    reader, writer = await asyncio.open_connection(sock=client, limit=16 * 1024)
    writer.write(request)
    return reader, writer


def chat(key: str) -> bytes:
    body = b'{"model":"claude-sonnet-5-5","messages":[{"role":"user","content":"hi"}]}'
    return (f"POST /v1/chat/completions HTTP/1.1\r\nHost: test\r\nAuthorization: Bearer {key}\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n").encode() + body


@pytest.mark.asyncio
async def test_a_reply_nobody_reads_holds_its_call_and_its_bytes_and_no_other_tenant(harness, bodies):
    harness.keys_mode()
    harness.sonnet(reply(content="a" * LARGE), reply(), reply())
    slow = await harness.issue("slow", limits=Limits(max_in_flight=1))
    other = await harness.issue("other")
    async with served(app) as port:
        reader, writer = await asked(port, chat(slow))
        head = await reader.readuntil(b"\r\n\r\n")
        assert head.startswith(b"HTTP/1.1 200") and bodies.total > LARGE
        refused = await harness.chat(slow)
        assert (refused.status_code, refused.json()["error"]["code"]) == (429, "tenant_concurrency_limit")
        assert (await harness.chat(other)).status_code == 200
        length = int(head.lower().partition(b"content-length: ")[2].partition(b"\r\n")[0])
        assert b"a" * 1000 in await reader.readexactly(length)  # it reads after all, and has all of it
        await until(lambda: not bodies.total)
        assert (await harness.chat(slow)).status_code == 200
        writer.close()


@pytest.mark.asyncio
async def test_a_tenant_that_reads_no_reply_is_refused_every_route_and_nobody_else_is(harness, bodies, monkeypatch):
    """A call without a body has nothing to count before its reply: /v1/usage gives up to 3 MB, ten times a second."""
    harness.keys_mode()
    harness.sonnet(reply(content="a" * LARGE))
    slow, other = await harness.issue("slow"), await harness.issue("other")

    async def models(key: str) -> int:
        return (await harness.request("GET", "/v1/models", key=key)).status_code

    async with served(app) as port:
        reader, writer = await asked(port, chat(slow))
        await reader.readuntil(b"\r\n\r\n")
        assert await models(slow) == 200  # 24 of its 128 MiB
        monkeypatch.setattr(settings, "max_body_bytes_in_flight_per_tenant", LARGE)
        refused = await harness.request("GET", "/v1/models", key=slow)
        assert (refused.status_code, refused.json()["error"]["code"]) == (429, "tenant_concurrency_limit")
        assert refused.headers["retry-after"] == "1"
        assert await models(other) == await models(ADMIN_TOKEN) == 200
        writer.transport.abort()
        await until(lambda: not bodies.total)
        assert await models(slow) == 200


@pytest.mark.asyncio
async def test_a_client_that_goes_away_amid_its_reply_gives_back_its_place(harness, bodies):
    harness.keys_mode()
    harness.sonnet(reply(content="a" * LARGE), reply())
    key = await harness.issue("acme", limits=Limits(max_in_flight=1))
    async with served(app) as port:
        reader, writer = await asked(port, chat(key))
        await reader.readuntil(b"\r\n\r\n")
        assert bodies.total > LARGE and (await harness.chat(key)).status_code == 429
        writer.transport.abort()
        await until(lambda: not bodies.total)
        assert (await harness.chat(key)).status_code == 200


@pytest.mark.asyncio
async def test_a_client_that_never_reads_is_let_go_of_and_its_place_is_free(harness, bodies, monkeypatch):
    monkeypatch.setattr(settings, "body_read_timeout_s", 0.3)
    harness.keys_mode()
    harness.sonnet(reply(content="a" * LARGE), reply())
    key = await harness.issue("acme", limits=Limits(max_in_flight=1))
    async with served(app) as port:
        reader, writer = await asked(port, chat(key))
        await until(lambda: bodies.total > LARGE)
        await until(lambda: not bodies.total)
        assert (await harness.chat(key)).status_code == 200
        with contextlib.suppress(ConnectionError):  # the connection is closed: what is left of the reply never comes
            assert len(await reader.read(-1)) < LARGE
        writer.close()


async def _broken_off():
    yield b"a" * 3 * PIECE_BYTES
    raise RuntimeError("amid the reply")


async def _in_chunks():
    for size in (10, 3 * PIECE_BYTES + 1, PIECE_BYTES, 0, 7):
        yield b"c" * size


REPLIES = {
    "none": lambda: Response(status_code=204),
    "small": lambda: Response(b"b" * 100, media_type="text/plain"),
    "one piece": lambda: Response(b"b" * PIECE_BYTES, media_type="text/plain"),
    "one byte more": lambda: Response(bytes(range(256)) * 256 + b"!", headers={"x-own": "kept"}),
    "large": lambda: Response(bytes(range(256)) * 20_000, media_type="application/json", status_code=404),
    "in chunks": lambda: StreamingResponse(_in_chunks(), media_type="text/csv"),
    "broken off": lambda: StreamingResponse(_broken_off(), headers={"content-length": str(5 * PIECE_BYTES)}),
    "an event stream": lambda: StreamingResponse(_in_chunks(), media_type="text/event-stream"),
}


def _dechunked(raw: bytes) -> bytes:
    """A reply without a length has chunks of its own on the wire, as its pieces come: they are not its content."""
    head, _, rest = raw.partition(b"\r\n\r\n")
    if b"transfer-encoding: chunked" not in head.lower():
        return raw
    whole = b""
    while rest:
        size, _, rest = rest.partition(b"\r\n")
        whole, rest = whole + rest[:int(size, 16)], rest[int(size, 16) + 2:]
    return head + b"\r\n\r\n" + whole


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["GET", "HEAD"])
@pytest.mark.parametrize("shape", REPLIES)
async def test_a_client_gets_the_same_bytes_and_headers_as_without_it(shape, method):
    async def plain(scope, receive, send):
        await REPLIES[shape]()(scope, receive, send)

    async def read(asgi) -> bytes:
        async with served(asgi) as port:
            reader, writer = await asked(port, f"{method} / HTTP/1.1\r\nHost: test\r\nConnection: close\r\n\r\n".encode())
            raw = await reader.read(-1)
            writer.close()
        date = raw.partition(b"date: ")[2].partition(b"\r\n")[0]
        return _dechunked(raw.replace(date, b"", 1) if date else raw)

    counted = BodySizeLimitMiddleware(plain)
    with_it, without = await read(counted), await read(plain)
    assert hashlib.sha256(with_it).hexdigest() == hashlib.sha256(without).hexdigest(), (with_it[:300], without[:300])
    assert not counted.bodies.total


class Client:
    """A connection whose client takes `takes` bytes every `every` seconds of the loop's time, or none."""

    def __init__(self, *, takes: int = 0, every: float = 10.0):
        self.takes, self.every = takes, every
        self.buffered = 0
        self.messages: list[dict] = []
        self.aborted_at: float | None = None

    def get_write_buffer_size(self) -> int:
        return self.buffered

    def get_extra_info(self, name: str) -> SimpleNamespace:
        return SimpleNamespace(fileno=lambda: -1)

    def abort(self) -> None:
        self.aborted_at = asyncio.get_running_loop().time()

    async def send(self, message: dict) -> None:
        """As uvicorn's: it waits while the server's buffer is full, and says nothing of a client that has gone."""
        while self.buffered > 16 * 1024 and self.aborted_at is None:
            await asyncio.sleep(self.every)
            self.buffered -= min(self.takes, self.buffered)
        if self.aborted_at is None:
            self.messages.append(message)
            self.buffered += len(message.get("body", b""))


def _send(client: Client, body: bytes, content_type: str = "application/json", *, stop_after: float = 1_000_000.0):
    """Sends one reply in the loop's own time. How long it took, and what was counted meanwhile and is at the end."""
    counted = [0]

    async def scenario() -> float:
        loop = asyncio.get_running_loop()
        began = loop.time()
        sent = ReplyInPieces(client.send, lambda more: counted.append(counted[-1] + more), client)
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(stop_after):
                await sent({"type": "http.response.start", "status": 200,
                            "headers": [(b"content-type", content_type.encode())]})
                await sent({"type": "http.response.body", "body": body})
        took = loop.time() - began
        await asyncio.sleep(10 * settings.body_read_timeout_s)  # nothing of it is left to wake up
        return took

    return run_in_virtual_time(scenario()), counted


def test_a_client_that_always_takes_something_is_never_let_go_of():
    """0.1 KB in a second: a piece takes it ten minutes, and the whole reply more than an hour."""
    client, body = Client(takes=10_000, every=100.0), bytes(range(256)) * 2_000
    took, counted = _send(client, body)
    assert took > 3_600 and client.aborted_at is None
    assert b"".join(m.get("body", b"") for m in client.messages) == body and not client.messages[-1].get("more_body")
    assert max(counted) == len(body) and counted[-1] == 0


def test_a_client_that_takes_nothing_is_let_go_of_after_the_time_a_body_gets():
    client = Client()
    took, counted = _send(client, b"a" * 1_000_000)
    assert took <= 2 * settings.body_read_timeout_s and client.aborted_at is not None
    assert max(counted) == 1_000_000 and counted[-1] == 0


def test_a_client_that_stops_reading_midway_is_let_go_of():
    client = Client(takes=200_000)
    client.send, whole = (lambda message, send=client.send: _stops_reading(client, send, message)), 1_000_000
    took, counted = _send(client, b"a" * whole)
    assert client.aborted_at is not None and counted[-1] == 0
    assert 0 < sum(len(m.get("body", b"")) for m in client.messages) < whole


async def _stops_reading(client: Client, send, message: dict) -> None:
    if len(client.messages) == 5:
        client.takes = 0
    await send(message)


def test_an_event_stream_waits_as_long_as_its_client():
    client, event = Client(takes=100_000, every=1_000.0), b"data: " + b"a" * 500_000
    took, counted = _send(client, event, "text/event-stream; charset=utf-8")
    assert took > 3_000 and client.aborted_at is None
    assert b"".join(m.get("body", b"") for m in client.messages) == event
    assert max(counted) == len(event) and counted[-1] == 0


def test_a_usual_event_goes_on_as_it_came():
    client, event = Client(), b"data: {}\n\n"
    _, counted = _send(client, event, "text/event-stream")
    assert client.messages[1:] == [{"type": "http.response.body", "body": event}] and counted == [0]


def test_a_reply_of_one_piece_is_not_cut_up_nor_counted():
    client, body = Client(), b"a" * PIECE_BYTES
    took, counted = _send(client, body)
    assert took == 0 and counted == [0] and client.messages[1:] == [{"type": "http.response.body", "body": body}]


def test_a_byte_more_goes_out_in_two_pieces():
    client, body = Client(takes=100_000), b"a" * (64 * 1024 + 1)
    _, counted = _send(client, body)
    assert [len(m["body"]) for m in client.messages[1:]] == [64 * 1024, 1, 0] and max(counted) == len(body)


def test_what_a_client_has_not_taken_is_here_and_in_the_kernel(monkeypatch):
    client = Client()
    client.buffered = 1_000
    assert bytes_not_taken(client) == 1_000  # the kernel does not say: the connection is gone, or this is no Linux
    in_the_kernel = {(termios.TIOCOUTQ, struct.pack("i", 0)): struct.pack("i", 300_000)}
    monkeypatch.setattr(fcntl, "ioctl", lambda fd, *asked: in_the_kernel[asked])
    assert bytes_not_taken(client) == 301_000


def test_a_call_that_is_ended_while_its_client_reads_gives_back_what_it_counted():
    """A stop of the process cancels the call at the piece it waits for."""
    client = Client(takes=10_000, every=100.0)
    took, counted = _send(client, b"a" * 1_000_000, stop_after=50.0)
    assert took == 50.0 and max(counted) == 1_000_000 and counted[-1] == 0 and client.aborted_at is None


def test_the_operator_is_never_shut_out_by_replies_left_unread():
    bodies = BodiesInFlight()
    bodies.add("someone", announced=settings.max_body_bytes_in_flight_per_tenant, arrived=0)
    refusal = bodies.refusal_for(SimpleNamespace(tenant_id="someone", is_tenant=True))
    assert refusal is not None and refusal.status == 429
    assert bodies.refusal_for(SimpleNamespace(tenant_id="someone", is_tenant=False)) is None
    bodies.add("someone", announced=-1, arrived=0)
    assert bodies.refusal_for(SimpleNamespace(tenant_id="someone", is_tenant=True)) is None
