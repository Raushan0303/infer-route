"""How far one HTTP exchange with a provider got, from httpcore's trace events.

When a call fails after its request went out, whether the provider ran it
decides what the failure costs. A call that may have run is charged and not
sent to another provider, which would bill again (ProviderError.no_answer).
A call that cannot have run is sent again for free. The exception alone
cannot tell the two apart, but the connection's history can:

- The connection was kept from an earlier call, and the server closed it
  before a byte of answer came back, either before the request had all gone
  out (the write failed) or within IDLE_CLOSE_WINDOW_S of the request
  starting to go out. That is a server closing an idle connection just as the request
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
  an answer cut off part way, in its head or after it. A server that wrote
  even the first byte of an answer had read the request (R2C2-01: one that
  wrote a status line and closed used to get the request a second time).

httpcore reports each step of a request to the request's "trace" extension
(https://www.encode.io/httpcore/extensions/), and an Exchange records the
steps. A transport that reports nothing, such as httpx.MockTransport, leaves
every step unrecorded. That keeps the cautious reading: the request may
have run.

The same steps tell the call's progress (app/resilience/call_progress.py)
what its request may cost: it goes out in doubt, and stops being so once
its answer's head carries a status from 300 up (a provider bills no error, and
a redirect ran nothing) or the server closed the connection without reading it (note_resent).
The failure a caller is told follows the same rule: once such a status is
in, it decides, whatever becomes of the body (error_status_decides).

Whether a byte of the answer arrived is not a trace event: the network
backend under the client's connection pool reports it (observe_answer_bytes),
to the Exchange reading an answer head on that task. A client whose reads are
not observed never counts a close as unread, the cautious reading again.
"""
import contextlib
import logging
import time
from collections.abc import Callable
from contextvars import ContextVar
from typing import Any

import anyio
import h11

from app.observability.metrics import requests_resent_total
from app.resilience.call_progress import SentRequest, request_went_out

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

# The Exchange whose answer head is being read on this task: set and cleared by
# its own trace events, which httpcore awaits on the task that sends the request.
_READING_HEAD: ContextVar["Exchange | None"] = ContextVar("inferroute_exchange_reading_head", default=None)


# An error answer's body is read for this long, and to this size, before its status and headers decide without it: a
# body that stalled kept the next provider waiting for the read timeout (120 s), one that dripped or never ended for
# the call's deadline. A provider sends its error whole, in one go; the size leaves room for one that quotes a prompt.
ERROR_BODY_LIMIT_S = 2.0
ERROR_BODY_LIMIT_BYTES = 64 * 1024


class Exchange:
    """One request's steps over its connection, as httpcore reports them."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self.new_connection = False  # the request opened its connection; it was not kept from an earlier call
        self.sent_at: float | None = None  # when the request started going out; None until it did
        self.written = False  # the whole request went out
        self.answered = False  # the answer's status line and headers arrived
        self.refused = False  # and it refused the request (_refuses)
        self.head_read = False  # the network backend reported a read of the answer's head (observe_answer_bytes)
        self.answer_began = False  # a byte of the answer arrived, a whole head or not
        self.unreadable = False  # the answer's head arrived, and it was not HTTP
        self.closed_at: float | None = None  # when reading the answer's head failed
        self.call_request: SentRequest | None = None  # this request, in its call's progress (when tracked)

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
            self.refused = False  # a redirect that is followed sends the request again, and the next answer decides
            self.sent_at = self._clock()  # the first bytes go out next, with no wait on the loop
            self.call_request = request_went_out()  # from here on, a client that leaves no longer cancels the call
        elif event.endswith(".send_request_body.complete"):
            self.written = True
        elif event.endswith(".receive_response_headers.started"):
            _READING_HEAD.set(self)
        elif event.endswith(".receive_response_headers.complete"):
            self.answered = True
            _READING_HEAD.set(None)
            self.refused = _refuses(info)
            if self.refused and self.call_request is not None:
                self.call_request.not_billed()
        elif event.endswith(".receive_response_headers.failed"):
            _READING_HEAD.set(None)
            self.closed_at = self._clock()
            # Read the cause now: the connection pool raises the error again
            # "from None", which erases it before the caller sees the error.
            self.unreadable = isinstance(getattr(info.get("exception"), "__cause__", None), h11.RemoteProtocolError)
            if self.unreadable and self.call_request is not None:
                self.call_request.not_billed()  # an answer nobody can read: no usable reply, and not billed

    @property
    def may_have_run(self) -> bool:
        """The request went out, and no answer has refused it: cut off now, it may be run, and billed."""
        return self.sent_at is not None and not self.refused

    @property
    def closed_unread(self) -> bool:
        """The server closed a connection kept from an earlier call without reading the request.

        Ask this only about a connection that closed (a read error or a
        disconnect). Two such closes leave the request unread: one before the
        request had all gone out, and one within IDLE_CLOSE_WINDOW_S of the
        request starting to go out with no byte of answer back. A later close,
        like a timeout on the same connection, means the server was holding
        the request, and it may have been running it; so does any byte of an
        answer. When the reads were not observed, nobody knows whether a byte
        came, and the request may have run.
        """
        if self.sent_at is None or self.new_connection or self.answered or self.unreadable:
            return False
        if not self.written:
            return True  # the write failed part way: the server never had the whole request
        if not self.head_read or self.answer_began:
            return False
        return self.closed_at is not None and self.closed_at - self.sent_at <= IDLE_CLOSE_WINDOW_S


class Refusal:
    """Whether the answer refused the request, for a call that keeps no Exchange: the embeddings client's.

    An Exchange also tells the call around it that a request went out (app/resilience/call_progress.py). For a chat
    that is its model call: a retrieval's embedding told there made the chat's X-InferRoute-Billed a maybe, though
    no model had been asked.
    """

    def __init__(self) -> None:
        self.refused = False

    @property
    def extensions(self) -> dict[str, Any]:
        """The request extensions that report the answer's status here."""
        return {"trace": self._record}

    async def _record(self, event: str, info: dict[str, Any]) -> None:
        if event.endswith(".receive_response_headers.complete"):
            self.refused = _refuses(info)


def _refuses(info: dict[str, Any]) -> bool:
    """The answer whose head was just read is no reply, so not billed: an error, or a redirect, which ran nothing."""
    status = _answer_status(info)
    return status is not None and status >= 300


def _answer_status(info: dict[str, Any]) -> int | None:
    """The status of the answer whose head httpcore just read, from its trace info; None if it is not there.

    HTTP/1.1 reports (http_version, status, reason, headers), HTTP/2 (status, headers).
    """
    value = info.get("return_value")
    if not isinstance(value, tuple):
        return None
    return next((part for part in value if isinstance(part, int) and not isinstance(part, bool)), None)


def note_unread(exchange: Exchange) -> None:
    """The server closed a kept connection without reading the request: it ran nothing, so the request is not in doubt."""
    if exchange.call_request is not None:
        exchange.call_request.not_billed()


def note_resent(provider_id: str) -> None:
    """Log and count a request sent once more because the server closed a kept connection without reading it."""
    logger.info("%s closed a kept connection before reading the request; sending it again", provider_id)
    requests_resent_total.labels(provider=provider_id).inc()


async def _read_error_body(response: Any) -> None:
    """Response hook: an error answer's body, read whole, or taken as empty when it cannot be.

    It cannot when it is cut off or badly compressed, or is not all there within ERROR_BODY_LIMIT_S or
    ERROR_BODY_LIMIT_BYTES. Part of one is dropped, not shown: it is no JSON, and a key cut in two would pass
    redact() (app/adapters/errors.py). A redirect's body goes the same way.
    """
    if response.status_code < 300:
        return  # the reply itself: whoever sent the request reads it
    body, why = bytearray(), f"not all there within {ERROR_BODY_LIMIT_S:g} s"
    try:
        with anyio.move_on_after(ERROR_BODY_LIMIT_S):
            async with contextlib.aclosing(response.aiter_bytes()) as parts:
                async for part in parts:
                    body += part
                    if len(body) > ERROR_BODY_LIMIT_BYTES:
                        why = f"over {ERROR_BODY_LIMIT_BYTES} bytes"
                        break
                else:
                    why = ""
    except Exception as exc:
        why = type(exc).__name__
    if why:
        logger.info("the body of an HTTP %s could not be read (%s): its status and headers decide",
                    response.status_code, why)
        body.clear()
    await _answer_with(response, bytes(body))


async def _skip_error_body(response: Any) -> None:
    """Response hook: an error answer's body, left unread, unless a hook before this one has read it."""
    if response.status_code >= 300 and not hasattr(response, "_content"):
        await _answer_with(response, b"")


async def _answer_with(response: Any, body: bytes) -> None:
    """`body` as the whole of the response's, and its connection given back, or closed when part of it is unread."""
    response._content = body  # what aread(), text and json() go by from here on
    with contextlib.suppress(Exception):
        await response.aclose()


def error_status_decides(client: Any) -> Any:
    """`client` (an httpx or httpx2 AsyncClient), an error status it is answered with never lost to a broken body.

    httpx reads the body before it hands over the response, and raises when it
    cannot. A 429 whose compression was broken, or whose connection dropped
    after its head, was then a call that may have run: charged, and not sent
    to another provider. The provider had answered, and it bills no error status.
    """
    return _with_response_hook(client, _read_error_body)


def head_decides(client: Any) -> Any:
    """`client`, for health probes: an error status is the verdict, so its body is not waited for."""
    return _with_response_hook(client, _skip_error_body)


def _with_response_hook(client: Any, hook: Callable[[Any], Any]) -> Any:
    hooks = client.event_hooks
    client.event_hooks = {**hooks, "response": [*hooks["response"], hook]}
    return client


def compression_cut_short(response: Any) -> bool:
    """Whether a compressed body ended before its compression did.

    httpx2 raises a DecodingError for one. httpx (0.29) hands over what it had unpacked, as if that were all.
    """
    decoder = getattr(response, "_decoder", None)
    unpackers = [getattr(part, "decompressor", None) for part in getattr(decoder, "children", [decoder])]
    return response.num_bytes_downloaded > 0 and any(getattr(each, "eof", True) is False for each in unpackers)


class _ObservedStream:
    """A connection's network stream that tells the Exchange reading an answer head what each read brought."""

    def __init__(self, stream: Any) -> None:
        self._stream = stream

    async def read(self, max_bytes: int, timeout: float | None = None) -> bytes:  # noqa: ASYNC109 - httpcore's stream interface names it
        exchange = _READING_HEAD.get()
        if exchange is not None:
            exchange.head_read = True
        data = await self._stream.read(max_bytes, timeout)
        if data and exchange is not None:
            exchange.answer_began = True
        return data

    async def write(self, buffer: bytes, timeout: float | None = None) -> None:  # noqa: ASYNC109 - httpcore's stream interface names it
        await self._stream.write(buffer, timeout)

    async def aclose(self) -> None:
        await self._stream.aclose()

    async def start_tls(self, ssl_context: Any, server_hostname: str | None = None,
                        timeout: float | None = None) -> "_ObservedStream":  # noqa: ASYNC109 - httpcore's stream interface names it
        return _ObservedStream(await self._stream.start_tls(ssl_context, server_hostname, timeout))

    def get_extra_info(self, info: str) -> Any:
        return self._stream.get_extra_info(info)


class _ObservedBackend:
    """httpcore's network backend (httpcore or httpcore2: the same interface), its streams observed."""

    def __init__(self, backend: Any) -> None:
        self._backend = backend

    async def connect_tcp(self, host: str, port: int, timeout: float | None = None,  # noqa: ASYNC109 - httpcore's backend interface names it
                          local_address: str | None = None, socket_options: Any = None) -> _ObservedStream:
        return _ObservedStream(await self._backend.connect_tcp(
            host, port, timeout=timeout, local_address=local_address, socket_options=socket_options))

    async def connect_unix_socket(self, path: str, timeout: float | None = None,  # noqa: ASYNC109 - httpcore's backend interface names it
                                  socket_options: Any = None) -> _ObservedStream:
        return _ObservedStream(await self._backend.connect_unix_socket(
            path, timeout=timeout, socket_options=socket_options))

    async def sleep(self, seconds: float) -> None:
        await self._backend.sleep(seconds)


def observe_answer_bytes(client: Any) -> Any:
    """`client` (an httpx or httpx2 AsyncClient), each byte of an answer head it reads reported to its Exchange.

    httpx takes no network backend of its own, so this reaches each of its
    transports' httpcore pool, whose network backend it wraps in place: the
    default transport, and every mounted one (the proxy httpx mounts for
    HTTPS_PROXY, which carries every request when it is set). A transport
    without a pool (a test's MockTransport) is left as it is; a pool laid out
    otherwise (a new httpx) is left too, with a warning, and then no close
    on it counts as unread (Exchange.closed_unread).
    """
    for transport in transports_of(client):
        if hasattr(transport, "_pool"):  # else not a network transport: no connections to observe
            _observe_pool(transport._pool)
    return client


def transports_of(client: Any) -> list[Any]:
    """Every transport a request of `client` may go through: the default one, and each mounted one."""
    mounted = getattr(client, "_mounts", None) or {}
    return [getattr(client, "_transport", None), *mounted.values()]  # a mount of None (NO_PROXY) has no pool


def _observe_pool(pool: Any) -> None:
    backend = getattr(pool, "_network_backend", None)
    if backend is None:
        logger.warning("Cannot observe the answer bytes of %s: a kept connection the server closes is never "
                       "sent again, and is charged as an attempt that may have run", type(pool).__name__)
    elif not isinstance(backend, _ObservedBackend):
        pool._network_backend = _ObservedBackend(backend)
