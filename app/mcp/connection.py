"""One MCP connection for one tools/call: what the tool server may send back, and what the SDK does not tell of it.

The SDK's own HTTP client reads an answer of any size, and gives up after
300 s of silence whatever the call was allowed. Here the call's deadline
alone (app/mcp/gateway.py) says how long to wait, and an answer is counted as
it arrives, by the rules of a request's body (app/gateway/body.py):

- one of more than INFERROUTE_MCP_MAX_RESULT_BYTES, or of more JSON values
  than a chat may hold (INFERROUTE_MAX_JSON_VALUES), is not read to its end.
  4 MiB of `{"a":[]}` were 440 MiB of Python objects;
- what it takes in memory counts with the call's body, in the tenant's bytes
  in flight and the gateway's.

And the SDK gives an HTTP error on tools/call (a 502 of the proxy in front of
a crashed server) as an error the tool server answered with, status lost.
Exchange.fault keeps what it was.
"""
from collections.abc import AsyncIterator, Callable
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
    """An HTTP error without a JSON-RPC error in it. `retry_after`: whether it says when to come again.
    `after_the_call`: not of tools/call, which had been answered by then."""

    def __init__(self, status: int, *, retry_after: bool, after_the_call: bool):
        super().__init__(f"the tool server answered HTTP {status}")
        self.status = status
        self.retry_after = retry_after
        self.after_the_call = after_the_call


@dataclass
class Exchange:
    """One connection's part in a call. `hold` counts bytes of memory with the call's body, or raises the GatewayError."""

    hold: Callable[[int], None] | None = None
    fault: ResultRefused | NoRoomForResult | HTTPFailure | None = None
    called: bool = False  # tools/call was sent, and something answered

    async def look_at(self, response: httpx2.Response) -> None:
        """Count what `response` brings, and keep the HTTP error it is, if tools/call ends with it."""
        assert isinstance(response.stream, httpx2.AsyncByteStream)  # an async client's always is
        packed = response.headers.get("content-encoding", "identity").lower() != "identity"
        response.stream = _CountedStream(response.stream, self, packed=packed)
        # The SDK writes the method before the arguments, which may be megabytes.
        message = response.request.content[:200] if response.request.method == "POST" else b""
        calls = b'"tools/call"' in message
        self.called = self.called or calls
        # The SDK lists the tools after a result, for the schema it is to have.
        if response.status_code >= 400 and (calls or self.called and b'"tools/list"' in message):
            if not await _is_json_rpc_error(response):
                self.fault = HTTPFailure(response.status_code, retry_after="retry-after" in response.headers,
                                         after_the_call=not calls)


async def _is_json_rpc_error(response: httpx2.Response) -> bool:
    """Whether the body of an HTTP error is the tool server's own answer, by the SDK's rule."""
    if not response.headers.get("content-type", "").lower().startswith("application/json"):
        return False
    try:
        return isinstance(jsonrpc_message_adapter.validate_json(await response.aread(), by_name=False), JSONRPCError)
    except (httpx2.HTTPError, ValidationError):
        return False


class _CountedStream(httpx2.AsyncByteStream):
    """An answer's bytes, up to the limits. Past one the exchange gets the error the caller is to see, since the SDK
    makes its own of any raised here."""

    def __init__(self, stream: httpx2.AsyncByteStream, exchange: Exchange, *, packed: bool):
        self._stream = stream
        self._exchange = exchange
        self._packed = packed

    async def __aiter__(self) -> AsyncIterator[bytes]:
        scan = JsonScan(max_values=settings.max_json_values, max_depth=settings.max_json_depth)
        scan.begin_embedded()  # nobody echoes its keys, so they may be long
        read = held = 0
        async for chunk in self._stream:
            read += len(chunk)
            try:
                if self._packed:
                    raise ResultRefused("the tool server compressed its answer, though this gateway asks it not to")
                if not self._fits(scan, chunk, read):
                    raise ResultRefused(f"the tool's result is larger than this gateway takes "
                                        f"({settings.mcp_max_result_bytes} bytes, {settings.max_json_values} JSON keys "
                                        f"and values, {settings.max_json_depth} levels of them)")
                # As it came, as the SDK reads it, and its texts twice more while the reply is written from it.
                taken = read + scan.held_bytes + 2 * scan.held_by_texts
                if self._exchange.hold is not None:
                    self._exchange.hold(taken - held)
                held = taken
            except (ResultRefused, GatewayError) as error:
                self._exchange.fault = error if isinstance(error, ResultRefused) else NoRoomForResult(error)
                raise httpx2.ReadError("the answer was not read to its end") from None
            yield chunk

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
                                  event_hooks={"response": [exchange.look_at]}) as http:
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
