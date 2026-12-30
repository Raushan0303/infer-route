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
import json
import socket
import struct
import termios
import weakref
from collections.abc import AsyncIterator
from types import SimpleNamespace

import pytest
from starlette.requests import Request
from starlette.responses import Response, StreamingResponse
from uvicorn.server import ServerState

from app.auth.keys import Limits
from app.core.config import settings
from app.gateway import usage
from app.gateway.body import BodiesInFlight, BodyHold
from app.gateway.middleware import BodySizeLimitMiddleware
from app.gateway.errors import GatewayError
from app.gateway.reply import PIECE_BYTES, ReplyInPieces, TimedReplies, bytes_not_taken
from app.gateway.tenancy import tenant_id_for_name
from app.main import app, bodies_in_flight
from app.serve import production_config
from tests.gateway.app_harness import reply, until
from tests.virtual_time import run_in_virtual_time

LARGE = 24 * 1024 * 1024  # more than the sockets of both sides hold


@pytest.fixture
def bodies() -> BodiesInFlight:
    """The real app's."""
    assert not bodies_in_flight.total, "a test before this one left a call open"
    return bodies_in_flight


@contextlib.asynccontextmanager
async def served(asgi, state: ServerState | None = None) -> AsyncIterator[int]:
    config = production_config(asgi)
    config.load()
    state = state or ServerState()
    server = await asyncio.get_running_loop().create_server(
        lambda: config.http_protocol_class(config=config, server_state=state, app_state={}), "127.0.0.1", 0)
    # As much as the kernel keeps for a client that reads nothing. Linux gives a fast one some MB.
    server.sockets[0].setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 128 * 1024)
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


@pytest.mark.asyncio
async def test_a_client_that_reads_none_of_its_small_replies_is_let_go_of(harness, monkeypatch):
    """None of them is large, but the server has the next one wait to begin once enough are unread: for ever, with the
    call's place among its tenant's."""
    monkeypatch.setattr(settings, "body_read_timeout_s", 0.3)
    harness.keys_mode()
    harness.sonnet(reply(content="a" * 60_000))
    key, state = await harness.issue("acme", limits=Limits(max_in_flight=1)), ServerState()
    async with served(app, state) as port:
        _, writer = await asked(port, chat(key) * 16)
        await until(lambda: state.connections)
        await until(lambda: not state.connections and not state.tasks)
        assert state.total_requests < 16 and (await harness.chat(key)).status_code == 200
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

    def __init__(self, *, takes: int = 0, every: float = 10.0, unread: int = 0):
        self.takes, self.every = takes, every
        self.buffered = unread  # of earlier replies
        self.messages: list[dict] = []
        self.aborted_at: float | None = None

    def get_write_buffer_size(self) -> int:
        return self.buffered

    def get_extra_info(self, name: str) -> SimpleNamespace:
        return SimpleNamespace(fileno=lambda: -1)

    def abort(self) -> None:
        assert self.aborted_at is None, "let go of twice"
        self.aborted_at, self.buffered = asyncio.get_running_loop().time(), 0

    async def _reads_once(self) -> None:
        await asyncio.sleep(self.every)
        self.buffered -= min(self.takes, self.buffered)

    async def reads_on(self, seconds: float) -> None:
        """As it did, while no call waits for it."""
        for _ in range(round(seconds / self.every)):
            await self._reads_once()

    async def send(self, message: dict) -> None:
        """As uvicorn's: it waits while the server's buffer is full, and says nothing of a client that has gone."""
        waited = 0
        while self.buffered > 16 * 1024 and self.aborted_at is None:
            waited += 1
            assert waited < 10_000, "it waits for ever"
            await self._reads_once()
        if self.aborted_at is None:
            self.messages.append(message)
            self.buffered += len(message.get("body", b""))


def _send(client: Client, body: bytes, content_type: str = "application/json", *, stop_after: float = 1_000_000.0,
          announced: bool = False):
    """Sends one reply in the loop's own time. How long it took, and what was counted meanwhile and is at the end."""
    counted = [0]

    async def scenario() -> float:
        loop = asyncio.get_running_loop()
        began = loop.time()
        length = [(b"content-length", str(len(body)).encode())] if announced else []

        async def app(scope, receive, send) -> None:
            sent = ReplyInPieces(send, counted.append)
            await sent({"type": "http.response.start", "status": 200,
                        "headers": [(b"content-type", content_type.encode()), *length]})
            await sent({"type": "http.response.body", "body": body})

        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout(stop_after):
                await TimedReplies(app, client)({"type": "http"}, None, client.send)
        took = loop.time() - began
        await client.reads_on(10 * settings.body_read_timeout_s)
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


def test_a_client_that_takes_something_and_then_no_more_is_let_go_of():
    """The time begins anew with what it took, not for good."""
    client = Client(takes=30_000, every=100.0, unread=100_000)
    client.send = lambda message, send=client.send: _takes_once(client, send, message)
    took, _ = _send(client, b"")
    assert 2 * settings.body_read_timeout_s <= client.aborted_at - 1_000 <= 3 * settings.body_read_timeout_s


async def _takes_once(client: Client, send, message: dict) -> None:
    asyncio.get_running_loop().call_later(client.every + 1, setattr, client, "takes", 0)
    await send(message)


def test_the_last_piece_has_to_be_taken_too():
    """The call is over once the client has nearly all of the reply. One that leaves the last piece is let go of."""
    client = Client(takes=PIECE_BYTES)
    client.send = lambda message, send=client.send: _leaves_the_last(client, send, message)
    took, counted = _send(client, b"a" * 2 * PIECE_BYTES)
    assert took >= settings.body_read_timeout_s and client.aborted_at is not None
    assert max(counted) == 2 * PIECE_BYTES and counted[-1] == 0


async def _leaves_the_last(client: Client, send, message: dict) -> None:
    if message.get("body") == b"":
        client.takes = 0
    await send(message)


@pytest.mark.parametrize("content_type", ["application/json", "text/event-stream"])
def test_a_reply_that_cannot_begin_counts_and_its_client_is_let_go_of(content_type):
    """Earlier replies on its connection are unread. 80 such connections held 222 MiB that were counted as nothing."""
    client = Client(unread=100_000)
    took, counted = _send(client, b"a" * 1_000_000, content_type, announced=True)
    assert settings.body_read_timeout_s <= took <= 2 * settings.body_read_timeout_s and client.aborted_at is not None
    assert not client.messages and counted == [0, 1_000_000, 0]


def test_a_reply_waits_for_a_client_that_reads_the_ones_before():
    client, body = Client(takes=1_000, every=100.0, unread=100_000), b"a" * 100
    took, counted = _send(client, body, announced=True)
    assert took > 60 * settings.body_read_timeout_s and client.aborted_at is None and counted == [0]
    assert [m.get("body") for m in client.messages] == [None, body]


def test_a_reply_that_is_ended_before_it_began_is_not_counted_on():
    client = Client(unread=100_000)
    bodies, call = BodiesInFlight(), Call(client=client)
    assert run_in_virtual_time(call.ended_after(50.0, bodies)) == 1_000_000 and not bodies.total and not bodies.unread_by("acme")


@pytest.mark.parametrize("sent, declared", [(b"", 1_000_000_000), (b"[" * 1_000, 0)], ids=["too large", "too deep"])
def test_a_refusal_that_cannot_begin_lets_its_client_go_too(sent, declared):
    client, bodies = Client(unread=100_000), BodiesInFlight()
    run_in_virtual_time(Call(method="POST", client=client)(bodies, sent, declared=declared))
    assert client.aborted_at is not None and not client.messages and not bodies.total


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


def timers() -> int:
    """What the loop would still wake up for."""
    return sum(not timer.cancelled() for timer in asyncio.get_running_loop()._scheduled)


class Calls:
    """Calls on one connection, each a reply of `size` bytes: sent whole, and unread unless the client reads."""

    def __init__(self, client: Client):
        self.client = client
        self.replies = TimedReplies(self._app, client)

    async def _app(self, scope, receive, send) -> None:
        await asyncio.sleep(scope["thinks"])
        await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", scope["content_type"])]})
        await send({"type": "http.response.body", "body": b"a" * scope["size"], "more_body": True})
        await asyncio.sleep(scope["pauses"])
        await send({"type": "http.response.body", "body": b""})
        await asyncio.sleep(scope["tidies_up"])

    async def __call__(self, size: int, *, thinks: float = 0, pauses: float = 0, tidies_up: float = 0,
                       content_type: bytes = b"application/json") -> None:
        scope = {"type": "http", "size": size, "thinks": thinks, "pauses": pauses, "tidies_up": tidies_up,
                 "content_type": content_type}
        await self.replies(scope, None, self.client.send)


def _on_one_connection(client: Client, scenario) -> None:
    async def run() -> None:
        await scenario(Calls(client), asyncio.get_running_loop())

    run_in_virtual_time(run())


PATIENCE = settings.body_read_timeout_s


def test_small_replies_that_no_call_waits_for_are_timed_too():
    """150 connections of one tenant kept 107 KiB each, in no count, for as long as they stayed."""
    client = Client()

    async def scenario(call: Calls, loop) -> None:
        for _ in range(2):
            await call(8_000)
            await asyncio.sleep(PATIENCE - 1)  # each one has the client's time begin anew
        assert client.aborted_at is None and timers() == 1
        await asyncio.sleep(1)
        assert client.aborted_at == loop.time() and not timers()

    _on_one_connection(client, scenario)


def test_a_client_that_reads_slowly_between_its_calls_keeps_its_connection():
    """A byte in a second."""
    client = Client(takes=100, every=100.0)

    async def scenario(call: Calls, loop) -> None:
        await call(60_000)
        await client.reads_on(60_000)
        assert client.aborted_at is None and not client.buffered
        await asyncio.sleep(PATIENCE)
        assert not timers()

    _on_one_connection(client, scenario)


def test_a_client_that_took_all_of_an_earlier_reply_is_timed_from_the_last():
    """The amount is that of the last reply: compared with an earlier one it would seem that nothing was taken."""
    client = Client(takes=100, every=10.0)

    async def scenario(call: Calls, loop) -> None:
        await call(100)
        await client.reads_on(PATIENCE - 20)
        assert not client.buffered
        await call(10_000)
        await client.reads_on(10 * PATIENCE)
        assert client.aborted_at is None and not client.buffered

    _on_one_connection(client, scenario)


def test_a_connection_with_nothing_unsent_is_not_timed():
    client = Client()

    async def scenario(call: Calls, loop) -> None:
        await call(0)
        assert not timers() and client.aborted_at is None

    _on_one_connection(client, scenario)


@pytest.mark.parametrize("next_call", [{"size": 100, "pauses": 1_000, "content_type": b"text/event-stream"}, {"size": 100, "thinks": 1_000}],
                         ids=["a paused event stream", "a slow model"])
def test_the_next_call_is_not_cut_for_what_is_unread_before_it(next_call):
    client = Client()

    async def scenario(call: Calls, loop) -> None:
        await call(10_000)
        await asyncio.sleep(PATIENCE - 1)
        await call(**next_call)
        assert client.aborted_at is None and [len(m.get("body", b"")) for m in client.messages] == [0, 10_000, 0, 0, 100, 0]
        ended = loop.time()
        await asyncio.sleep(2 * PATIENCE)
        assert client.aborted_at == ended + PATIENCE and not timers()

    _on_one_connection(client, scenario)


def test_a_call_that_ends_after_the_next_has_begun_does_not_time_that_one():
    """uvicorn begins it when the last byte is out, and an app may have more to do then."""
    client = Client()

    async def scenario(call: Calls, loop) -> None:
        async with asyncio.TaskGroup() as group:
            group.create_task(call(10_000, tidies_up=5))
            await asyncio.sleep(1)
            group.create_task(call(100, pauses=1_000, content_type=b"text/event-stream"))
        assert client.aborted_at is None and loop.time() == 2_001
        await asyncio.sleep(PATIENCE)
        assert client.aborted_at == loop.time()

    _on_one_connection(client, scenario)


class Call:
    """A call of the tenant `who` through the layer that counts, whose reply waits until it is read."""

    def __init__(self, who: str = "acme", method: str = "GET", *, size: int = 1_000_000, client: Client | None = None,
                 is_tenant: bool = True):
        self.principal = SimpleNamespace(tenant_id=who, is_tenant=is_tenant)
        self.method, self.size, self.client = method, size, client
        self.status = 0
        self.code = ""
        self.read = asyncio.Event()

    async def send(self, message: dict) -> None:
        if message["type"] == "http.response.start":
            self.status = message["status"]
        elif self.status >= 400:
            self.code = json.loads(message["body"])["error"]["code"]
        elif not message.get("more_body"):
            await self.read.wait()

    async def __call__(self, bodies: BodiesInFlight, sent: bytes = b"", *, declared: int = 0) -> None:
        async def app(scope, receive, send) -> None:
            if self.method == "POST":
                await Request(scope, receive).body()
            await Response(b"a" * self.size)(scope, receive, send)

        async def receive() -> dict:
            return {"type": "http.request", "body": sent, "more_body": False}

        scope = {"type": "http", "method": self.method, "path": "/v1/chat/completions",
                 "headers": [(b"content-length", str(declared or len(sent)).encode())],
                 "state": {"principal": self.principal}}
        counted = BodySizeLimitMiddleware(app, bodies=bodies)
        if self.client is None:
            await counted(scope, receive, self.send)
        else:
            await TimedReplies(counted, self.client)(scope, receive, self.client.send)

    async def ended_after(self, seconds: float, bodies: BodiesInFlight) -> int:
        """What was counted then."""
        task = asyncio.create_task(self(bodies))
        await asyncio.sleep(seconds)
        counted = bodies.total
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        return counted


@contextlib.asynccontextmanager
async def _calls_left_unread(bodies: BodiesInFlight, *calls: Call) -> AsyncIterator[None]:
    """One after the other, each until it has its answer; at the end all are read, and nothing is counted then."""
    async with asyncio.TaskGroup() as group:
        for call in calls:
            group.create_task(call(bodies))
            await until(lambda call=call: call.status)
        yield
        for call in calls:
            call.read.set()
    assert not bodies.total and not any(bodies.unread_by(call.principal.tenant_id) for call in calls)


MIB = 1024 * 1024


@pytest.fixture
def small_limits(monkeypatch) -> None:
    """A 32nd of the real ones, 128 and 320 MiB: the test's memory is the laptop's."""
    monkeypatch.setattr(settings, "max_body_bytes_in_flight_per_tenant", 4 * MIB)
    monkeypatch.setattr(settings, "max_body_bytes_in_flight", 10 * MIB)


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["GET", "HEAD"])
async def test_a_tenant_s_unread_replies_are_held_to_its_share(method, small_limits):
    """1,000 groups of /v1/usage are 3 MB, asked for ten times a second and never read."""
    bodies = BodiesInFlight()
    unread = [Call(method=method, size=MIB) for _ in range(4)]
    more, small, chat, other = Call(method=method, size=65_537), Call(method=method, size=65_536), Call(method="POST"), Call("other")
    async with _calls_left_unread(bodies, *unread, more, small, chat, other):
        assert [call.status for call in unread] == [200] * 4 and bodies.unread_by("acme") == 4 * MIB + chat.size
        assert (more.status, more.code) == (429, "tenant_concurrency_limit")
        assert small.status == chat.status == other.status == 200  # a chat is paid for by now, and is not refused here


@pytest.mark.asyncio
async def test_a_tenant_that_holds_nothing_finds_room_beside_any_number_that_read_nothing(small_limits):
    """Six tenants held 2.6 times the process's limit, and from the third on another's chat was a 503."""
    bodies, one = BodiesInFlight(), MIB // 2
    calls = [Call(f"tenant {i // 12}", size=one) for i in range(6 * 12)]
    quiet = Call("quiet", "POST")
    async with _calls_left_unread(bodies, *calls):
        unread = [[call.status for call in calls[i:i + 12]].count(200) for i in range(0, len(calls), 12)]
        assert unread == [8, 6, 3, 1, 1, 0] and bodies.total == 19 * one  # of 20
        assert {call.code for call in calls} == {"", "tenant_concurrency_limit", "gateway_overloaded"}
        task = asyncio.create_task(quiet(bodies, b'"' + b"a" * 150_000 + b'"'))
        await until(lambda: quiet.status)
        quiet.read.set()
        await task
        assert quiet.status == 200


def report_of_300_kb(monkeypatch) -> None:
    """GET /v1/usage has one, and asks no database."""
    async def nothing(*args, **kwargs):
        return [], []

    monkeypatch.setattr(usage, "fetch_usage", nothing)
    monkeypatch.setattr(usage, "_storage_view", nothing)
    monkeypatch.setattr(usage, "summarize", lambda rows: ({}, [{"model": "m" * 300_000}]))


@pytest.mark.asyncio
async def test_a_usage_report_too_many_is_a_429_like_any_other(harness, bodies, monkeypatch):
    report_of_300_kb(monkeypatch)
    harness.keys_mode()
    key, tenant = await harness.issue("acme"), tenant_id_for_name("acme")
    assert (await harness.request("GET", "/v1/usage", key=key)).status_code == 200
    bodies.add_unread(tenant, settings.max_body_bytes_in_flight_per_tenant)
    try:
        refused = await harness.request("GET", "/v1/usage", key=key)
        small = await harness.request("GET", "/v1/models", key=key)
    finally:
        bodies.add_unread(tenant, -settings.max_body_bytes_in_flight_per_tenant)
    assert (refused.status_code, refused.json()["error"]["code"]) == (429, "tenant_concurrency_limit")
    assert refused.headers["retry-after"] == "1" and refused.headers["x-request-id"] and small.status_code == 200
    assert not bodies.total and not bodies.unread_by(tenant)


@pytest.mark.asyncio
async def test_what_a_tenant_s_bodies_hold_refuses_none_of_its_replies():
    """One chat of 22 MiB with an emoji counts as 132 MiB, and every other route was a 429 for its tenant meanwhile."""
    bodies, usage = BodiesInFlight(), [Call(size=3 * MIB), Call(size=3 * MIB)]
    bodies.add("acme", announced=132 * MIB, arrived=132 * MIB)
    async with _calls_left_unread(bodies, *usage):
        assert [call.status for call in usage] == [200, 200]
        bodies.add("acme", announced=-132 * MIB, arrived=-132 * MIB)


@pytest.mark.asyncio
async def test_a_small_reply_and_the_operator_s_go_out_when_nothing_is_left():
    bodies = BodiesInFlight()
    bodies.add("others", announced=0, arrived=320 * MIB)
    small, large, operator = Call(size=256 * 1024), Call(size=256 * 1024 + 1), Call("admin", size=3 * MIB, is_tenant=False)
    async with _calls_left_unread(bodies, large, small, operator):
        assert (large.status, large.code) == (503, "gateway_overloaded") and small.status == operator.status == 200
        bodies.add("others", announced=0, arrived=-320 * MIB)


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [3 * MIB, 6 * MIB], ids=["less than a tenant may hold", "more"])
async def test_what_the_operator_left_unread_refuses_none_of_its_calls(size, small_limits):
    """Its POST /v1/admin/keys was a 503 while its own report was unread and nothing was left. A tenant's is one."""
    bodies = BodiesInFlight()
    bodies.add("others", announced=0, arrived=10 * MIB)
    report, issue = Call("admin", size=size, is_tenant=False), Call("admin", "POST", size=100, is_tenant=False)
    chat, refused = Call("acme", "POST", size=size), Call("acme", "POST", size=100)
    async with _calls_left_unread(bodies, report, issue, chat, refused):
        assert report.status == issue.status == chat.status == 200 and refused.status in (429, 503)
        assert bodies.total == (10 * MIB + 2 * size) and not bodies.unread_by("admin")  # and it counts in all
        bodies.add("others", announced=0, arrived=-10 * MIB)


@pytest.mark.asyncio
async def test_a_lone_reply_is_not_refused_however_large(small_limits):
    """It is over the tenant's limit, and leaves less than it takes. With nothing else held there is room for it."""
    bodies, large = BodiesInFlight(), Call(size=6 * MIB)
    async with _calls_left_unread(bodies, large):
        assert (large.status, large.code) == (200, "") and bodies.total == 6 * MIB


@pytest.mark.asyncio
async def test_a_large_reply_goes_out_while_it_leaves_as_much_as_it_takes():
    bodies = BodiesInFlight()
    bodies.add("others", announced=0, arrived=300 * MIB)
    half, more = Call(size=10 * MIB), Call("other", size=5 * MIB + 1)
    async with _calls_left_unread(bodies, half, more):
        assert (half.status, more.status) == (200, 503)
        bodies.add("others", announced=0, arrived=-300 * MIB)


@pytest.mark.asyncio
async def test_a_reply_that_is_refused_is_gone_before_its_answer_waits():
    """The 429 may wait for earlier replies to be read, and would keep the megabytes that it stands for."""
    class Megabytes(Response):
        pass

    held: list[weakref.ref] = []
    bodies = BodiesInFlight()
    bodies.add_unread("acme", 128 * MIB)

    async def app(scope, receive, send) -> None:
        reply = Megabytes(b"a" * MIB)
        held.append(weakref.ref(reply))
        await reply(scope, receive, send)

    sent = []

    async def send(message: dict) -> None:
        sent.append((message.get("status"), held[0]()))

    scope = {"type": "http", "method": "GET", "path": "/", "headers": [], "state": {
        "principal": SimpleNamespace(tenant_id="acme", is_tenant=True)}}
    await BodySizeLimitMiddleware(app, bodies=bodies)(scope, None, send)
    assert sent == [(429, None), (None, None)]


@pytest.mark.asyncio
async def test_a_tenant_with_replies_unread_is_the_one_refused_when_nothing_is_left():
    """A small body always fits otherwise. Without this a tenant's chats of 1 MB each went past the process's limit, as
    their own is all that held them."""
    bodies = BodiesInFlight()
    bodies.add("others", announced=0, arrived=320 * MIB)
    bodies.add("some", announced=100 * MIB, arrived=0)  # its bodies are not weighed for a small one
    little, more = Call("some", "POST", size=256 * 1024), Call("some", "POST")
    much, refused = Call("many", "POST", size=256 * 1024 + 1), Call("many", "POST")
    async with _calls_left_unread(bodies, little, more, much, refused):
        assert little.status == more.status == much.status == 200
        assert (refused.status, refused.code) == (503, "gateway_overloaded")
        bodies.add("some", announced=-100 * MIB, arrived=0)
        bodies.add("others", announced=0, arrived=-320 * MIB)


def test_a_small_body_is_one_of_up_to_256_kib_whatever_its_tenant_s_others_hold():
    bodies = BodiesInFlight()
    bodies.add("acme", announced=100 * MIB, arrived=100 * MIB)
    bodies.add("others", announced=0, arrived=220 * MIB)
    hold = BodyHold(bodies, SimpleNamespace(tenant_id="acme", is_tenant=True))
    hold.grow_to(announced=256 * 1024, arrived=256 * 1024)
    with pytest.raises(GatewayError) as refused:
        hold.grow_to(announced=256 * 1024 + 1, arrived=256 * 1024 + 1)
    assert refused.value.status == 503


def test_a_body_given_back_takes_its_reply_with_it():
    bodies = BodiesInFlight()
    hold = BodyHold(bodies, SimpleNamespace(tenant_id="acme", is_tenant=True))
    hold.grow_to(announced=10, arrived=10)
    hold.hold_reply(100_000)
    assert (bodies.total, bodies.held_by("acme"), bodies.unread_by("acme")) == (100_010, 100_010, 100_000)
    hold.give_back()
    hold.hold_reply(0)  # as its last piece does
    assert (bodies.total, bodies.held_by("acme"), bodies.unread_by("acme")) == (0, 0, 0)


def test_a_reply_its_route_has_counted_is_unread_all_the_same():
    bodies = BodiesInFlight()
    hold = BodyHold(bodies, SimpleNamespace(tenant_id="acme", is_tenant=True))
    hold.grow_by(100_000)
    hold.reply_counted = True
    hold.hold_reply(100_000)
    assert (bodies.total, bodies.unread_by("acme")) == (100_000, 100_000)
    hold.hold_reply(0)
    assert (bodies.total, bodies.unread_by("acme")) == (100_000, 0)
