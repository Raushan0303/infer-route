"""A real MCP server over Streamable HTTP on a 127.0.0.1 socket, with a proxy in front that can answer in its place."""
import asyncio
import contextlib
import json
import socket
from collections.abc import AsyncIterator

import mcp_types as types
import uvicorn
from mcp.server.lowlevel import Server
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from starlette.applications import Starlette
from starlette.routing import Mount

from tests.chaos.test_error_table import until


class HTTPTool:
    """One tool, "search", that does what its arguments say and counts its runs."""

    def __init__(self, *, json_response: bool = True):
        self.runs = 0
        self.release = asyncio.Event()
        # The proxy's own answers, by the MCP method they stand in for: status, content type, body, headers.
        self.instead: dict[str, tuple[int, str, bytes, dict[str, str]]] = {}
        self.runs_first = False  # whether the call reaches the tool before the proxy answers
        self._manager = StreamableHTTPSessionManager(Server("s", on_list_tools=self._list, on_call_tool=self._call),
                                                     json_response=json_response)

    async def _list(self, ctx, params):
        return types.ListToolsResult(tools=[types.Tool(name="search", input_schema={"type": "object"})])

    async def _call(self, ctx, params):
        self.runs += 1
        arguments = params.arguments or {}
        if arguments.get("crash"):
            raise ValueError("this argument breaks the tool")
        if arguments.get("hang"):
            await self.release.wait()
        rows = {"rows": [{}] * arguments["rows"]} if "rows" in arguments else None
        return types.CallToolResult(content=[types.TextContent(text=arguments.get("letter", "x") * arguments.get("size", 1))],
                                    structured_content=rows)

    async def _proxy(self, scope, receive, send):
        body = b""
        while scope["method"] == "POST":
            message = await receive()
            body += message.get("body", b"")
            if not message.get("more_body"):
                break
        pending = [{"type": "http.request", "body": body, "more_body": False}]

        async def again():
            return pending.pop() if pending else await receive()

        instead = self.instead.get(json.loads(body)["method"]) if body else None
        if instead is None:
            return await self._manager.handle_request(scope, again, send)
        if self.runs_first:
            async def dropped(message):
                pass
            await self._manager.handle_request(scope, again, dropped)
        status, content_type, answer, headers = instead
        named = [(name.encode(), value.encode()) for name, value in {"content-type": content_type, **headers}.items()]
        await send({"type": "http.response.start", "status": status, "headers": named})
        await send({"type": "http.response.body", "body": answer})

    @contextlib.asynccontextmanager
    async def serving(self) -> AsyncIterator[str]:
        """Its endpoint, while it serves."""
        @contextlib.asynccontextmanager
        async def lifespan(app):
            async with self._manager.run():
                yield

        listening = socket.socket()
        listening.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(Starlette(routes=[Mount("/mcp", app=self._proxy)], lifespan=lifespan),
                                               log_level="critical", timeout_graceful_shutdown=0))
        serving = asyncio.create_task(server.serve(sockets=[listening]))
        await until(lambda: server.started)
        try:
            yield f"http://127.0.0.1:{listening.getsockname()[1]}/mcp/"
        finally:
            self.release.set()
            server.should_exit = server.force_exit = True
            await asyncio.wait({serving}, timeout=5)
            listening.close()
