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
  in flight and the gateway's. Of a stream that is its largest event: the
  SDK lets go of each before it reads the next.

And the SDK does not say which of its requests an error is of, nor the HTTP
status of it (a 502 of the proxy in front of a crashed server is an error the
tool server answered with). Exchange sees every request and reply, so it
knows whether a tools/call can have reached the tool.
"""
import re
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp_types import JSONRPCError, jsonrpc_message_adapter
from pydantic import ValidationError

from app.core.config import settings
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
    refusals: int = 0  # of those, the ones whose HTTP reply says that no tool got them
    after_the_result: bool = False  # the SDK asks for the tools, as it does once a tool has answered
    reply: str = ""  # the last HTTP reply to a request, in words of the gateway's own

    @property
    def tool_never_got_it(self) -> bool:
        """Whether every call that went out was refused: the one proof that the tool did not run."""
        return 0 < self.calls == self.refusals

    async def look_ahead(self, request: httpx2.Request) -> None:
        """Note what `request` asks for, before it goes out."""
        asks = await _method_of(request)
        if asks is None:
            return
        self.reply = ""
        if b'"tools/call"' in asks:
            self.calls += 1
        elif b'"tools/list"' not in asks or not self.calls:
            return
        self.after_the_result = b'"tools/list"' in asks
        if isinstance(self.fault, HTTPFailure):  # a redirect, and here is what came of it
            self.fault = None

    async def look_at(self, response: httpx2.Response) -> None:
        """Count what `response` brings, and keep the HTTP error it is, if tools/call ends with it."""
        assert isinstance(response.stream, httpx2.AsyncByteStream)  # an async client's always is
        response.stream = _CountedStream(response, self)
        asks = await _method_of(response.request)
        if asks is None:
            return
        self.reply = _in_words(response)
        is_call = b'"tools/call"' in asks
        if not is_call and not (self.after_the_result and b'"tools/list"' in asks):
            return
        error = response.status_code >= 400 and await _is_json_rpc_error(response)
        refused = is_call and _says_no_tool_got_it(response, error)
        self.refusals += refused
        if not error and not _may_hold_an_answer(response):
            only_call = is_call and not refused and self.calls - self.refusals == 1
            self.fault = HTTPFailure(response.status_code,
                                     of_the_arguments=only_call and 400 <= response.status_code < 500)


async def _method_of(request: httpx2.Request) -> bytes | None:
    """The start of a message to the tool server, which says its method: the SDK writes that before the arguments,
    which may be megabytes. None for a request that brings none."""
    # Read, not taken as read: a request that follows a redirect was not yet.
    return (await request.aread())[:200] if request.method == "POST" else None


def _may_hold_an_answer(response: httpx2.Response) -> bool:
    """Whether the SDK looks for the answer in it. 202 says that none will come."""
    return response.is_success and response.status_code != 202 and _kind(response) in ("JSON", "events")


def _says_no_tool_got_it(response: httpx2.Response, json_rpc_error: bool) -> bool:
    status = response.status_code
    if status == 404 and _SESSION_HEADER in response.request.headers:
        return True  # the server no longer has the session, and says so in JSON-RPC or not
    if json_rpc_error:
        return False
    return status in _TURNED_AWAY | _SEND_IT_THERE or status == 503 and "retry-after" in response.headers


_KINDS = {"application/json": "JSON", "text/event-stream": "events", "text/html": "an HTML page"}


def _kind(response: httpx2.Response) -> str | None:
    return _KINDS.get(response.headers.get("content-type", "").partition(";")[0].strip().lower())


def _in_words(response: httpx2.Response) -> str:
    kind = "a redirect" if response.is_redirect else _kind(response)
    return f"HTTP {response.status_code}" + (f", {kind}" if kind else "")


async def _is_json_rpc_error(response: httpx2.Response) -> bool:
    """Whether the body of an HTTP error is the tool server's own answer, by the SDK's rule."""
    if not response.headers.get("content-type", "").lower().startswith("application/json"):
        return False
    try:
        return isinstance(jsonrpc_message_adapter.validate_json(await response.aread(), by_name=False), JSONRPCError)
    except (httpx2.HTTPError, ValidationError):
        return False


_BLANK_LINE = re.compile(rb"(?:\n\n|\r\r|\n\r)[\r\n]*")  # ends an event; a line ends with \n, \r or \r\n


def _new_scan() -> JsonScan:
    scan = JsonScan(max_values=settings.max_json_values, max_depth=settings.max_json_depth)
    scan.begin_embedded()  # nobody echoes its keys, so they may be long
    return scan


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

    async def __aiter__(self) -> AsyncIterator[bytes]:
        held = 0
        scan, read = _new_scan(), 0
        async for chunk in self._stream:
            try:
                if self._packed:
                    raise ResultRefused("the tool server compressed its answer, though this gateway asks it not to")
                for part, ends_one in self._messages(chunk):
                    read += len(part)
                    if not self._fits(scan, part, read):
                        raise ResultRefused(f"the tool's result is larger than this gateway takes "
                                            f"({settings.mcp_max_result_bytes} bytes, {settings.max_json_values} JSON "
                                            f"keys and values, {settings.max_json_depth} levels of them)")
                    # As it came, as the SDK reads it, and its texts twice more while the reply is written from it.
                    taken = read + scan.held_bytes + 2 * scan.held_by_texts
                    if self._exchange.hold is not None and taken > held:
                        self._exchange.hold(taken - held)
                    held = max(held, taken)
                    if ends_one:
                        scan, read = _new_scan(), 0
            except (ResultRefused, GatewayError) as error:
                self._exchange.fault = error if isinstance(error, ResultRefused) else NoRoomForResult(error)
                raise httpx2.ReadError("the answer was not read to its end") from None
            yield chunk

    def _messages(self, chunk: bytes) -> Iterator[tuple[bytes, bool]]:
        """`chunk` in the parts that belong to one message each, and whether the message ends with the part."""
        begun = 0
        if self._is_events:
            before = len(self._last_byte)  # the two ends of line of a blank line may come in two chunks
            for blank_line in _BLANK_LINE.finditer(self._last_byte + chunk):
                end = blank_line.end() - before
                yield chunk[begun:end], True
                begun = end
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


@asynccontextmanager
async def tool_server(endpoint: str, exchange: Exchange) -> AsyncIterator[Client]:
    """An MCP client connected to `endpoint` (Streamable HTTP). Raises the exchange's fault, if there was one."""
    # No compression: its unpacked size is what fills the memory, and only the packed one is counted here.
    async with httpx2.AsyncClient(timeout=httpx2.Timeout(settings.upstream_connect_timeout_s, read=None),
                                  headers={"Accept-Encoding": "identity"},
                                  event_hooks={"request": [exchange.look_ahead], "response": [exchange.look_at]}) as http:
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
