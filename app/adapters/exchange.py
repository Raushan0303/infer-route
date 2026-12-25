"""How far one HTTP exchange with a provider got, from httpcore's trace events.

When a call fails after its request went out, whether the provider ran it
decides what the failure costs. A call that may have run is charged and not
sent to another provider, which would bill again (ProviderError.no_answer).
A call that cannot have run is sent again for free. The exception alone
cannot tell the two apart, but the connection's history can:

- The connection was kept from an earlier call, and the server closed it
  before a byte of answer, either before the request had all gone out (the
  write failed) or within IDLE_CLOSE_WINDOW_S of the request starting to go
  out. That is a server closing an idle connection just as the request
  arrived: its keep-alive timer fired (5 s in uvicorn and vLLM, the same as
  httpx's keepalive_expiry), or it is restarting. Its close crossed the
  request on the wire, so it arrives within one round trip. It did not read
  the request, so nothing ran, and the request can go out again on another
  connection (RFC 9112, section 9.3.1).
- The same close, later than that, came after the server had the request:
  a server that worked on it and then crashed, or a proxy or load balancer
  that dropped the connection while the model was writing. A reply that is
  not streamed sends no byte until it is done, so a silent connection says
  nothing about whether the call ran. It may have run.
- The answer's head arrived and was not HTTP (a bad status line, a bad
  Content-Length). That is an answer nobody can read, not a request the
  server may still be running: an unreadable reply like any other
  (ProviderError.unavailable).
- Anything else may have run: a timeout, a new connection that closed, or
  an answer cut off after its head.

httpcore reports each step of a request to the request's "trace" extension
(https://www.encode.io/httpcore/extensions/), and an Exchange records the
steps. A transport that reports nothing, such as httpx.MockTransport, leaves
every step unrecorded. That keeps the cautious reading: the request may
have run.
"""
import logging
import time
from collections.abc import Callable
from typing import Any

import h11

from app.observability.metrics import requests_resent_total

logger = logging.getLogger("inferroute")

# The latest a server's idle close can arrive after the request started going
# out. The close crossed the request on the wire, so it comes within one round
# trip: 0.1 ms on loopback, a few ms inside a data center. A gateway whose round
# trip to its provider is longer sees the race as an attempt that may have run:
# charged at its bound, and a 502 that meshloop retries. That is the side MS-11
# errs on. The other side bills twice and records once.
#
# The window opens when httpcore starts writing the request: nothing between
# that trace event and the bytes reaching the socket waits on the event loop.
# Its end is no good start. anyio yields to the loop after each write, before
# httpcore reports the write complete, so on a loop busy just then the report
# comes late, and a close the server made after working on the request would
# look immediate. Timed from the start, a busy loop can only make a close look
# later: the charged side.
IDLE_CLOSE_WINDOW_S = 0.25


class Exchange:
    """One request's steps over its connection, as httpcore reports them."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self.new_connection = False  # the request opened its connection; it was not kept from an earlier call
        self.sent_at: float | None = None  # when the request started going out; None until it did
        self.written = False  # the whole request went out
        self.answered = False  # the answer's status line and headers arrived
        self.unreadable = False  # the answer's head arrived, and it was not HTTP
        self.closed_at: float | None = None  # when reading the answer's head failed

    @property
    def extensions(self) -> dict[str, Any]:
        """The request extensions that report the request's steps to this exchange."""
        return {"trace": self._record}

    async def _record(self, event: str, info: dict[str, Any]) -> None:
        # Events are "<part>.<step>.<started|complete|failed>", for example
        # "connection.connect_tcp.started" or "http11.send_request_headers.started".
        if event.startswith("connection.connect_"):  # connect_tcp, connect_unix_socket
            self.new_connection = True
        elif event.endswith(".send_request_headers.started"):
            self.sent_at = self._clock()  # the first bytes go out next, with no wait on the loop
        elif event.endswith(".send_request_body.complete"):
            self.written = True
        elif event.endswith(".receive_response_headers.complete"):
            self.answered = True
        elif event.endswith(".receive_response_headers.failed"):
            self.closed_at = self._clock()
            # Read the cause now: the connection pool raises the error again
            # "from None", which erases it before the caller sees the error.
            self.unreadable = isinstance(getattr(info.get("exception"), "__cause__", None), h11.RemoteProtocolError)

    @property
    def closed_unread(self) -> bool:
        """The server closed a connection kept from an earlier call without reading the request.

        Ask this only about a connection that closed (a read error or a
        disconnect) before any answer. Two such closes leave the request
        unread: one before the request had all gone out, and one within
        IDLE_CLOSE_WINDOW_S of the request starting to go out. A later close,
        like a timeout on the same connection, means the server was holding
        the request, and it may have been running it.
        """
        if self.sent_at is None or self.new_connection or self.answered or self.unreadable:
            return False
        if not self.written:
            return True  # the write failed part way: the server never had the whole request
        return self.closed_at is not None and self.closed_at - self.sent_at <= IDLE_CLOSE_WINDOW_S


def note_resent(provider_id: str) -> None:
    """Log and count a request sent once more because the server closed a kept connection without reading it."""
    logger.info("%s closed a kept connection before reading the request; sending it again", provider_id)
    requests_resent_total.labels(provider=provider_id).inc()
