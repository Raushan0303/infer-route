"""A real HTTP/1.1 server on 127.0.0.1, for what only a real connection shows.

httpx.MockTransport never opens a connection, so it cannot show what happens
to one the pool kept from an earlier call. This server can. For each request
it calls `reply(served, body)`, where `served` counts the requests already
answered on that connection and `body` is the request's JSON, and writes
back the bytes it gets. None means close the connection without a byte of
answer, after reading the request whole: a server whose keep-alive timer
fires as a request arrives, or one that is restarting, does exactly that.
"reset" closes it with a TCP reset instead. Held(seconds, then) works on the
request for that long first, as a model writing its reply does, and then
does `then`: a server that crashes, or a proxy that drops the connection,
while the call runs.

It runs on every Python in the CI matrix (3.11 to 3.13), so it ends the
connections it still has on its own: asyncio.Server.close_clients() is new
in Python 3.13.

loopback() serves on the test's own event loop. loopback_on_own_thread()
serves on a thread and loop of its own, for a test that stalls its loop on
purpose: the server goes on reading, holding and closing meanwhile, as a
real provider does.

The test network guard (tests/conftest.py) lets loopback connections through.
"""
import asyncio
import concurrent.futures
import contextlib
import json
import socket
import struct
import threading
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass


class Abrupt(bytes):
    """Bytes the server writes and then closes the connection on."""


@dataclass(frozen=True)
class Held:
    """Work on the request for `seconds`, then do `then`: write bytes, close (None) or "reset"."""
    seconds: float
    then: bytes | str | None = None


Reply = Callable[[int, dict], bytes | str | Held | None]


def answer(body: bytes | dict, content_type: str = "application/json") -> bytes:
    """A whole 200 answer that keeps the connection open."""
    if isinstance(body, dict):
        body = json.dumps(body).encode()
    return (b"HTTP/1.1 200 OK\r\ncontent-type: " + content_type.encode()
            + b"\r\ncontent-length: " + str(len(body)).encode() + b"\r\n\r\n" + body)


# An answer whose head is not HTTP: h11 refuses its Content-Length.
MALFORMED_HEAD = Abrupt(b"HTTP/1.1 200 OK\r\ncontent-length: not-a-number\r\n\r\n{}")
# A head that promises 100 bytes, then a body cut off after 4.
CUT_OFF_BODY = Abrupt(b'HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: 100\r\n\r\n{"id')


def kept_once(first: bytes) -> Reply:
    """Answer each connection's first request; close it, unanswered, on its next one."""
    return lambda served, body: first if served == 0 else None


async def _read_request(reader: asyncio.StreamReader) -> dict:
    head = await reader.readuntil(b"\r\n\r\n")
    length = next((int(line.split(b":", 1)[1]) for line in head.split(b"\r\n")
                   if line.lower().startswith(b"content-length:")), 0)
    return json.loads(await reader.readexactly(length) or b"null")


class LoopbackServer:

    def __init__(self, reply: Reply):
        self._reply = reply
        self.received: list[dict] = []  # each request's JSON body, in arrival order
        self.connections = 0
        self.url = ""
        # Each open connection's handler, and the writer that closes the connection.
        self._open: dict[asyncio.Task, asyncio.StreamWriter] = {}

    def accept(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        """Serve a new connection, kept track of from the moment it is accepted, so close() can end it."""
        handler = asyncio.get_running_loop().create_task(self._serve(reader, writer))
        self._open[handler] = writer
        handler.add_done_callback(lambda done: self._open.pop(done, None))

    async def close(self) -> None:
        """End every connection still open (a client's pool keeps them between calls), and its handler."""
        for handler, writer in list(self._open.items()):
            handler.cancel()  # a handler holding a request (Held) is asleep, not reading
            writer.close()  # in case the handler had not started, so its own close never runs
        await asyncio.gather(*self._open, return_exceptions=True)

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.connections += 1
        served = 0
        try:
            while True:
                body = await _read_request(reader)
                self.received.append(body)
                if not await self._respond(writer, self._reply(served, body)):
                    return
                served += 1
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()

    async def _respond(self, writer: asyncio.StreamWriter, out: bytes | str | Held | None) -> bool:
        """Do what `reply` said for one request; False when the connection ends with it."""
        if isinstance(out, Held):
            await asyncio.sleep(out.seconds)
            out = out.then
        if out is None:
            return False
        if out == "reset":
            writer.get_extra_info("socket").setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            return False
        writer.write(out)
        await writer.drain()
        return not isinstance(out, Abrupt)


@contextlib.asynccontextmanager
async def loopback(reply: Reply) -> AsyncIterator[LoopbackServer]:
    server = LoopbackServer(reply)
    listener = await asyncio.start_server(server.accept, "127.0.0.1", 0)
    server.url = f"http://127.0.0.1:{listener.sockets[0].getsockname()[1]}"
    try:
        yield server
    finally:
        listener.close()
        # From Python 3.12 on, wait_closed() also waits for every connection to end.
        await server.close()
        await listener.wait_closed()


@contextlib.asynccontextmanager
async def loopback_on_own_thread(reply: Reply) -> AsyncIterator[LoopbackServer]:
    """loopback() on a thread and event loop of its own. `reply` runs on that thread.

    Read `received` once the block is left: the server's thread has stopped by
    then. A failure on that thread is raised here, as loopback() would raise
    it: left on the thread, it would only be a warning.
    """
    started: concurrent.futures.Future = concurrent.futures.Future()
    failures: list[BaseException] = []

    async def serve() -> None:
        stop = asyncio.Event()
        async with loopback(reply) as server:
            started.set_result((server, asyncio.get_running_loop(), stop))
            await stop.wait()

    def run() -> None:
        try:
            asyncio.run(serve())
        except BaseException as error:
            failures.append(error)
            if not started.done():  # it never started: the test fails instead of waiting
                started.set_exception(error)

    thread = threading.Thread(target=run, name="loopback-server", daemon=True)
    thread.start()
    server, loop, stop = await asyncio.wrap_future(started)
    try:
        yield server
    finally:
        loop.call_soon_threadsafe(stop.set)
        await asyncio.to_thread(thread.join, 10)
    if failures:
        raise failures[0]
    if thread.is_alive():
        raise RuntimeError("the loopback server's thread did not stop within 10 s")
