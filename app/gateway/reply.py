"""A reply counts, and its call lasts, until its client has read it (SEC-R6-1).

The server keeps what it was given of a reply until the client takes it, and says that a call is over as soon as it has
the last byte. So a large reply handed over whole was over at once: the call gave back its place among those in flight
and the memory it counted for, and the reply stayed in memory for as long as nobody read it. 200 searches of one tenant,
of 8.6 MB each, took the process from 219 to 2,585 MiB; the same goes for any reply, a cached one that costs nothing too.

So a large one goes out in pieces, each once the client has taken nearly all of those before. Until the last has gone
the call goes on, and the reply counts in the memory in flight, from before its first byte: it may have to wait for
earlier replies on its connection to be read. A model's or a tool's was paid for by now, so it is never refused for
that: what its tenant sends next is. What a GET asks for can be asked for again, so it is refused in the place of its
reply (BodyHold.refusal_of_reply).

A client that never reads would hold its place for good. So one that takes nothing at all for as long as a request body may
take to arrive (settings.body_read_timeout_s) is let go of, and its connection closed: while a reply waits for it, and
after the last one too, when small replies that no call waits for are what it leaves in memory (TimedReplies). A slow one
that always takes something is not, however long the whole takes. An event stream has a time of its own
(settings.stream_max_s), and its client may well pause.
"""
import asyncio
import contextlib
import fcntl
import logging
import struct
import termios
from collections.abc import Callable

from starlette.datastructures import Headers
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.core.config import settings

logger = logging.getLogger("inferroute")

# As much as the server buffers before it has the next piece wait (uvicorn's HIGH_WATER_LIMIT). A smaller reply is
# handed over whole: a client that leaves it unread holds that much with its connection.
PIECE_BYTES = 64 * 1024


def announced_length(start: Message) -> int:
    """The size a reply gives before it begins, or 0: a stream has none."""
    length = Headers(raw=start.get("headers", [])).get("content-length", "")
    return int(length) if length.isdigit() else 0


def bytes_not_taken(connection: asyncio.Transport) -> int:
    """What the client has left to take of what was sent to it: in this process, and in the kernel, which holds up to
    some MB for a client that was fast and is slow now.

    Only Linux tells the kernel's part. On another system a client that takes less than that in the time it has is let
    go of, though it reads.
    """
    in_the_kernel = 0
    with contextlib.suppress(OSError, ValueError):  # closed meanwhile, or not Linux
        asked = fcntl.ioctl(connection.get_extra_info("socket").fileno(), termios.TIOCOUTQ, struct.pack("i", 0))
        in_the_kernel = struct.unpack("i", asked)[0]
    return connection.get_write_buffer_size() + in_the_kernel


class ReplyInPieces:
    """`send` for one reply. `count` hears the bytes held of a large one: all before it begins, 0 when it has gone."""

    def __init__(self, send: Send, count: Callable[[int], None]):
        self._send = send
        self._count = count
        self._counted = 0

    def _hold(self, size: int) -> None:
        size = size if size > PIECE_BYTES else 0
        if size != self._counted:
            self._counted = size
            self._count(size)

    async def __call__(self, message: Message) -> None:
        if message["type"] == "http.response.start":
            self._hold(announced_length(message))
            await self._send(message)  # it waits, as every piece does, while earlier replies on its connection are unread
            return
        body = message.get("body", b"")
        self._hold(len(body))
        if len(body) <= PIECE_BYTES:
            await self._send(message)
            return
        try:
            for start in range(0, len(body), PIECE_BYTES):
                await self._send({**message, "body": body[start:start + PIECE_BYTES], "more_body": True})
            if not message.get("more_body", False):
                await self._send({**message, "body": b""})  # and so once the last piece is nearly gone too
        finally:
            self._hold(0)


class _Patience:
    """A client's time to take something of what was sent to it, settings.body_read_timeout_s, and as long again each time
    that it did. When it took nothing, its connection is closed."""

    def __init__(self, connection: asyncio.Transport):
        self._connection = connection
        self._wait(bytes_not_taken(connection))

    def _wait(self, left: int) -> None:
        self._timer = asyncio.get_running_loop().call_later(settings.body_read_timeout_s, self._look, left)

    def _look(self, left_before: int) -> None:
        if not self._connection.get_write_buffer_size():
            return  # nothing is left in this process
        left = bytes_not_taken(self._connection)
        if left < left_before:
            self._wait(left)
            return
        logger.info("The client took nothing of its reply for %g s, so its connection was closed", settings.body_read_timeout_s)
        self._connection.abort()  # and the server drops what is still sent on it, so a call goes on to its end

    def end(self) -> None:
        self._timer.cancel()


class TimedReplies:
    """The app as one connection calls it (app/serve.py), its client timed whenever it leaves something in this process's
    memory: while a reply waits for it, whatever layer the reply is from, and while no call runs. While one runs that has
    nothing to send yet, or sends an event stream, it is not.

    A server without this, as in development, lets a client take as long as it likes.
    """

    def __init__(self, app: ASGIApp, connection: asyncio.Transport):
        self._app = app
        self._connection = connection
        self._running = 0  # the next call may begin when this one's reply is out, and before it has ended
        self._between_calls: _Patience | None = None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        event_stream = False

        async def timed_send(message: Message) -> None:
            nonlocal event_stream
            if event_stream or not self._connection.get_write_buffer_size():
                await send(message)  # with nothing left in the server's buffer it does not wait
            else:
                patience = _Patience(self._connection)
                try:
                    await send(message)
                finally:
                    patience.end()
            if message["type"] == "http.response.start":
                content_type = Headers(raw=message.get("headers", [])).get("content-type", "")
                event_stream = content_type.startswith("text/event-stream")

        self.end_patience()
        self._running += 1
        try:
            await self._app(scope, receive, timed_send)
        finally:
            self._running -= 1
            if not self._running and self._connection.get_write_buffer_size():
                self._between_calls = _Patience(self._connection)

    def end_patience(self) -> None:
        """A call begins, or the connection is gone."""
        if self._between_calls is not None:
            self._between_calls.end()
            self._between_calls = None
