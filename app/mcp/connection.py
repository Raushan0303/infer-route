"""One MCP connection for one tools/call: what the tool server may send back, and what the SDK does not tell of it.

The SDK's own HTTP client reads an answer of any size, and gives up after
300 s of silence whatever the call was allowed. Here the call's deadline
alone (app/mcp/gateway.py) says how long to wait, and an answer is counted as
it arrives, by the rules of a request's body (app/gateway/body.py):

- one of more than INFERROUTE_MCP_MAX_RESULT_BYTES, or of more JSON values
  than a chat may hold (INFERROUTE_MAX_JSON_VALUES), is not read to its end.
  4 MiB of `{"a":[]}` were 440 MiB of Python objects. In an event stream the
  limits are each event's: the progress a long tool reports is no part of
  its result;
- what it takes in memory counts with the call's body, in the tenant's bytes
  in flight and the gateway's. A notification (progress, a log line) is gone
  before the next event is read, and so is its part of the count.

A server may ask something of the client in a stream (a ping). The SDK keeps
such a request until its reply is sent, one reply after the other, so all of
them together count for both: 400 pings of 1 MB were 391 MiB, counted as 4.

And the SDK does not say which of its requests an error is of, nor the HTTP
status of it (a 502 of the proxy in front of a crashed server is an error the
tool server answered with). Exchange sees every request and reply, so it
knows whether a tools/call can have reached the tool.
"""
import re
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from enum import Enum

import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp_types import HEADER_MISMATCH, JSONRPCError, JSONRPCNotification, JSONRPCRequest, jsonrpc_message_adapter
from pydantic import ValidationError

from app.core.config import settings
from app.core.open_files import out_of_files
from app.gateway.body import JsonScan
from app.gateway.errors import GatewayError


class ResultRefused(Exception):
    """The gateway did not read the tool server's answer to its end: too large, or not to be counted."""


class NoRoomForResult(Exception):
    """The calls in flight hold too much for this answer. `refusal` says whose: the tenant's (429), or everyone's (503)."""

    def __init__(self, refusal: GatewayError):
        super().__init__("no room for the tool's result beside the calls in flight")
        self.refusal = refusal


class HTTPFailure(Exception):
    """An HTTP reply with no MCP answer in it. `of_the_arguments`: a 4xx to the only call the server was sent, so
    it is what the call brought that a proxy refuses (a 413), and nothing took it."""

    def __init__(self, status: int, *, of_the_arguments: bool):
        super().__init__(f"the tool server answered HTTP {status}")
        self.status = status
        self.of_the_arguments = of_the_arguments


# How a proxy says that it did not pass the call on: a 503 only with a Retry-After, which a server that is full
# sends and a dropped connection does not.
_TURNED_AWAY = {401, 404, 429}
_SEND_IT_THERE = {307, 308}  # the redirects that ask for the same POST again; after a 303 it was done
_SESSION_HEADER = "mcp-session-id"


@dataclass
class Exchange:
    """One connection's part in a call. `hold` counts bytes of memory with the call's body, or raises the GatewayError."""

    hold: Callable[[int], None] | None = None
    fault: ResultRefused | NoRoomForResult | HTTPFailure | None = None
    # One call of the gateway's may be several of the SDK's: it follows a redirect, and repeats the call with the
    # input a tool asked for.
    calls: int = 0  # tools/call requests that went out
    refusals: int = 0  # of those, the ones no tool got: their HTTP reply says so, or there was no file to connect with
    after_the_result: bool = False  # the SDK asks for the tools, as it does once a tool has answered
    # The last call's headers did not fit the tool, which the server sees before it runs one. The SDK then asks for
    # the tools and calls once more; if it does not, this is the server's answer to the call.
    headers_refused: bool = False
    reply: str = ""  # the last HTTP reply to a request, in words of the gateway's own
    in_use: bool = False  # a request went out: False for good with a client that does not speak HTTP (tests)
    unanswered: int = 0  # messages that went out, and have no HTTP reply yet
    no_file: bool = False  # this process had none left to open, and so a message of the call's did not go out
    # What the kept requests of the server's take of the limits, and what all it sent takes in memory: now, and at most.
    kept_bytes: int = 0
    kept_values: int = 0
    _in_memory: int = 0
    _held: int = 0

    @property
    def tool_never_got_it(self) -> bool:
        """Whether no call went out, or each was refused: the one proof that the tool did not run."""
        return self.in_use and self.calls == self.refusals

    def takes(self, more: int) -> None:
        """Count `more` bytes of memory (or fewer, below 0). Room once held is held to the call's end."""
        self._in_memory += more
        if self._in_memory > self._held:
            if self.hold is not None:
                self.hold(self._in_memory - self._held)
            self._held = self._in_memory

    async def look_ahead(self, request: httpx2.Request) -> None:
        """Note what `request` asks for, before it goes out."""
        self.in_use = True
        asks = await _method_of(request)
        if asks is None:
            return
        self.unanswered += 1
        self.reply = ""
        if asks == _CALL:
            self.calls += 1
        elif asks != _LIST or not self.calls:
            return
        self.after_the_result = asks == _LIST and self.calls > self.refusals
        self.headers_refused = False
        if isinstance(self.fault, HTTPFailure):  # a redirect, and here is what came of it
            self.fault = None

    async def look_at(self, response: httpx2.Response) -> None:
        """Count what `response` brings, and keep the HTTP error it is, if tools/call ends with it."""
        assert isinstance(response.stream, httpx2.AsyncByteStream)  # an async client's always is
        response.stream = _CountedStream(response, self)
        asks = await _method_of(response.request)
        if asks is None:
            return
        self.unanswered -= 1
        self.reply = _in_words(response)
        is_call = asks == _CALL
        if not is_call and not (self.after_the_result and asks == _LIST):
            return
        error, unread = None, False
        if response.status_code >= 400:
            try:
                error = await _json_rpc_error(response)
            except httpx2.HTTPError:  # cut off, or no room for it: it may have been the tool server's own
                unread = True
        self.headers_refused = is_call and error == HEADER_MISMATCH
        refused = is_call and _says_no_tool_got_it(response, error, unread)
        self.refusals += refused
        if unread and self.fault is not None:
            return  # which says why it was not read
        if error is None and not _may_hold_an_answer(response):
            only_call = is_call and not refused and not unread and self.calls - self.refusals == 1
            self.fault = HTTPFailure(response.status_code,
                                     of_the_arguments=only_call and 400 <= response.status_code < 500)


_CALL, _LIST = "tools/call", "tools/list"
# How the SDK begins a message. Its method stands before all that a caller or the server chose, but for the id: the
# reply to a request of the server's has the server's own, and "result" or "error" in place of a method.
_MESSAGE = re.compile(rb'\{"jsonrpc":"2\.0",(?:"id":(?:-?\d+|null|"(?:[^"\\]|\\.)*+"),)?"(?:method":"([^"\\]*)"|result"|error")')


async def _method_of(request: httpx2.Request) -> str | None:
    """The method of a message to the tool server, "" for a reply, or None for a request that brings no message.
    One that cannot be read is taken for a call: the tool may have run."""
    if request.method != "POST":
        return None
    begins = _MESSAGE.match(await request.aread())  # aread: a request that follows a redirect was not read yet
    return (begins[1] or b"").decode(errors="replace") if begins else _CALL


def _may_hold_an_answer(response: httpx2.Response) -> bool:
    """Whether the SDK looks for the answer in it. 202 says that none will come."""
    return response.is_success and response.status_code != 202 and _kind(response) in ("JSON", "events")


def _says_no_tool_got_it(response: httpx2.Response, json_rpc_error: int | None, unread: bool) -> bool:
    status = response.status_code
    if status == 404 and _SESSION_HEADER in response.request.headers:
        return True  # the server no longer has the session, and says so in JSON-RPC or not
    if json_rpc_error is not None or unread:
        return json_rpc_error == HEADER_MISMATCH
    return status in _TURNED_AWAY | _SEND_IT_THERE or status == 503 and "retry-after" in response.headers


_KINDS = {"application/json": "JSON", "text/event-stream": "events", "text/html": "an HTML page"}


def _kind(response: httpx2.Response) -> str | None:
    return _KINDS.get(response.headers.get("content-type", "").partition(";")[0].strip().lower())


def _in_words(response: httpx2.Response) -> str:
    kind = "a redirect" if response.is_redirect else _kind(response)
    return f"HTTP {response.status_code}" + (f", {kind}" if kind else "")


async def _json_rpc_error(response: httpx2.Response) -> int | None:
    """The error's code, if the body of an HTTP error is the tool server's own answer, by the SDK's rule.
    Raises httpx2.HTTPError when a JSON body cannot be read."""
    if not response.headers.get("content-type", "").lower().startswith("application/json"):
        return None
    try:
        message = jsonrpc_message_adapter.validate_json(await response.aread())
    except ValidationError:
        return None
    return message.error.code if isinstance(message, JSONRPCError) else None


# What ends an event, and the lines of comment after it, which the SDK passes over (some servers send them to keep
# the connection open). A line ends with \n, \r or \r\n.
_BLANK_LINE = re.compile(rb"((?:\n\n|\r\r|\n\r)[\r\n]*)(?::[^\r\n]*+[\r\n]+)*")

# The names of a message's own fields, also with a letter written as an escape. Most notifications have no "id" at all,
# and most results no "method", so few events are parsed for it.
_MAY_HAVE_AN_ID = re.compile(rb'"id"|\\u006[49]')
_MAY_HAVE_A_METHOD = re.compile(rb'"method"|\\u00[67]')


class _Event(Enum):
    NOTIFICATION = "gone before the next one is read"
    ANSWER = "kept: it is what the call waits for"
    REQUEST = "kept until its reply is sent, and there may be many"


def _kind_of_event(event: bytes) -> _Event:
    """What the SDK makes of an event of a stream. One that cannot be read here counts as what takes the most."""
    if not _MAY_HAVE_AN_ID.search(event):
        return _Event.NOTIFICATION
    if not _MAY_HAVE_A_METHOD.search(event):
        return _Event.ANSWER
    data = b"\n".join(line[5:] for line in event.splitlines() if line.startswith(b"data:"))
    try:
        message = jsonrpc_message_adapter.validate_json(data)
    except ValidationError:
        return _Event.REQUEST
    if isinstance(message, JSONRPCNotification):
        return _Event.NOTIFICATION
    return _Event.REQUEST if isinstance(message, JSONRPCRequest) else _Event.ANSWER


class _CountedStream(httpx2.AsyncByteStream):
    """An answer's bytes, up to the limits. Past one the exchange gets the error the caller is to see, since the SDK
    makes its own of any raised here."""

    def __init__(self, response: httpx2.Response, exchange: Exchange):
        assert isinstance(response.stream, httpx2.AsyncByteStream)
        self._stream = response.stream
        self._exchange = exchange
        self._packed = response.headers.get("content-encoding", "identity").lower() != "identity"
        self._is_events = _kind(response) == "events"
        self._last_byte = b""

    def _new_scan(self) -> JsonScan:
        scan = JsonScan(max_values=settings.max_json_values - self._exchange.kept_values,
                        max_depth=settings.max_json_depth)
        scan.begin_embedded()  # nobody echoes its keys, so they may be long
        return scan

    async def __aiter__(self) -> AsyncIterator[bytes]:
        exchange = self._exchange
        event: list[bytes] = []  # in its parts
        scan, read, held = self._new_scan(), 0, 0
        try:
            async for chunk in self._stream:
                try:
                    if self._packed:
                        raise ResultRefused("the tool server compressed its answer, though this gateway asks it not to")
                    for part, ends_one in self._messages(chunk):
                        read += len(part)
                        if not self._fits(scan, part, exchange.kept_bytes + read):
                            raise ResultRefused(f"the tool's result is larger than this gateway takes "
                                                f"({settings.mcp_max_result_bytes} bytes, {settings.max_json_values} "
                                                f"JSON keys and values, {settings.max_json_depth} levels of them)")
                        # As it came, as the SDK reads it, and its texts twice more while the reply is written from it.
                        taken = read + scan.held_bytes + 2 * scan.held_by_texts
                        exchange.takes(taken - held)
                        held = taken
                        if self._is_events:
                            event.append(part)
                        if ends_one:
                            kind = _kind_of_event(b"".join(event))
                            if kind is _Event.NOTIFICATION:
                                exchange.takes(-held)
                            elif kind is _Event.REQUEST:
                                exchange.kept_bytes += read
                                exchange.kept_values += scan.values
                            scan, event, read, held = self._new_scan(), [], 0, 0
                except (ResultRefused, GatewayError) as error:
                    exchange.fault = error if isinstance(error, ResultRefused) else NoRoomForResult(error)
                    raise httpx2.ReadError("the answer was not read to its end") from None
                yield chunk
        finally:
            if self._is_events:
                exchange.takes(-held)  # of an event that the stream ended in, and the SDK drops

    def _messages(self, chunk: bytes) -> Iterator[tuple[bytes, bool]]:
        """`chunk` in the parts that belong to one message each, and whether the message ends with the part."""
        begun = 0
        if self._is_events:
            before = len(self._last_byte)  # the two ends of line of a blank line may come in two chunks
            for blank_line in _BLANK_LINE.finditer(self._last_byte + chunk):
                yield chunk[begun:blank_line.end(1) - before], True
                begun = blank_line.end() - before
            self._last_byte = chunk[-1:]
        if begun < len(chunk):
            yield chunk[begun:], False

    @staticmethod
    def _fits(scan: JsonScan, chunk: bytes, read: int) -> bool:
        if read > settings.mcp_max_result_bytes:
            return False
        try:
            scan.feed(chunk.replace(b"\0", b""))  # no JSON has one, so the SDK reads nothing past it
        except GatewayError:
            return False
        return True

    async def aclose(self) -> None:
        await self._stream.aclose()


class _HTTPClient(httpx2.AsyncClient):
    """Notes that a connection found no file left to open: of most requests the SDK does not say why they failed."""

    exchange: Exchange

    async def send(self, request: httpx2.Request, **options) -> httpx2.Response:
        try:
            return await super().send(request, **options)
        except Exception as e:
            asks = await _method_of(request)
            # The session's stream and its end do not count: the call can do without the one, and is over by the other.
            if out_of_files(e) and asks is not None:
                self.exchange.no_file = True
                # Nothing goes out on a connection that was not made. Other errors do not prove that.
                self.exchange.refusals += asks == _CALL and isinstance(e, httpx2.ConnectError)
            raise


@asynccontextmanager
async def tool_server(endpoint: str, exchange: Exchange) -> AsyncIterator[Client]:
    """An MCP client connected to `endpoint` (Streamable HTTP). Raises the exchange's fault, if there was one."""
    # No compression: its unpacked size is what fills the memory, and only the packed one is counted here.
    async with _HTTPClient(timeout=httpx2.Timeout(settings.upstream_connect_timeout_s, read=None),
                           headers={"Accept-Encoding": "identity"},
                           event_hooks={"request": [exchange.look_ahead], "response": [exchange.look_at]}) as http:
        http.exchange = exchange
        try:
            # The SDK's limit for an answer that comes as an event is 1 MiB; the one here is for both kinds.
            async with Client(streamable_http_client(endpoint, http_client=http,
                                                     max_sse_event_size=settings.mcp_max_result_bytes)) as client:
                yield client
        except Exception:
            if exchange.fault is None:
                raise
        if exchange.fault is not None:  # whatever the SDK made of the break in the answer
            raise exchange.fault
