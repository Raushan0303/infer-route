"""One MCP connection for one tools/call, with a limit on what the tool server may send back.

The SDK's own HTTP client reads an answer of any size, and gives up after
300 s of silence whatever the call was allowed. Here the call's deadline
alone (app/mcp/gateway.py) says how long to wait, and an answer larger than
INFERROUTE_MCP_MAX_RESULT_BYTES is not read to its end: it would fill the
process's memory, and hold its event loop, for every tenant.
"""
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client

from app.core.config import settings


class ResultTooLarge(Exception):
    """The tool server's answer passed INFERROUTE_MCP_MAX_RESULT_BYTES, and was dropped."""

    def __init__(self, limit: int):
        super().__init__(f"the tool's result is larger than this gateway takes ({limit} bytes)")


class _CappedStream(httpx2.AsyncByteStream):
    """An answer's bytes, up to `limit` of them. Past it, `passed` gets the error the caller is to see, since the SDK rewrites others."""

    def __init__(self, stream: httpx2.AsyncByteStream, limit: int, passed: list[ResultTooLarge]):
        self._stream = stream
        self._limit = limit
        self._passed = passed

    async def __aiter__(self) -> AsyncIterator[bytes]:
        read = 0
        async for chunk in self._stream:
            read += len(chunk)
            if read > self._limit:
                self._passed.append(ResultTooLarge(self._limit))
                raise httpx2.ReadError("the answer is larger than the limit")
            yield chunk

    async def aclose(self) -> None:
        await self._stream.aclose()


@asynccontextmanager
async def tool_server(endpoint: str) -> AsyncIterator[Client]:
    """An MCP client connected to `endpoint` (Streamable HTTP). Raises ResultTooLarge for an answer past the limit."""
    passed: list[ResultTooLarge] = []

    async def cap(response: httpx2.Response) -> None:
        assert isinstance(response.stream, httpx2.AsyncByteStream)  # an async client's always is
        response.stream = _CappedStream(response.stream, settings.mcp_max_result_bytes, passed)

    # No compression: its unpacked size is what fills the memory, and only the packed one is counted here.
    async with httpx2.AsyncClient(timeout=httpx2.Timeout(settings.upstream_connect_timeout_s, read=None),
                                  headers={"Accept-Encoding": "identity"},
                                  event_hooks={"response": [cap]}) as http:
        try:
            async with Client(streamable_http_client(endpoint, http_client=http)) as client:
                yield client
        except Exception:
            if not passed:
                raise
        if passed:  # whatever the SDK made of the break in the answer
            raise passed[0]
