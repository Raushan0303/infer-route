"""What the SDK's client makes of a real tool server over Streamable HTTP, on a 127.0.0.1 socket."""
import asyncio
import contextlib
import socket

import mcp_types as types
import pytest
import pytest_asyncio
import uvicorn
from mcp.server.lowlevel import Server
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from starlette.applications import Starlette
from starlette.routing import Mount

from app.core.config import settings
from app.mcp.gateway import MCPGateway, MCPNoAnswer, MCPToolError, MCPUnavailable
from app.mcp.registry import MCPRegistry
from tests.chaos.test_error_table import until


async def _list(ctx, params):
    return types.ListToolsResult(tools=[types.Tool(name="search", input_schema={"type": "object"})])


async def _call(ctx, params):
    arguments = params.arguments or {}
    if arguments.get("crash"):
        raise ValueError("this argument breaks the tool")
    if arguments.get("hang"):
        await asyncio.sleep(600)
    return types.CallToolResult(content=[types.TextContent(text="x" * arguments.get("size", 1))])


@pytest_asyncio.fixture(params=[False, True], ids=["sse", "json"])
async def gateway(request):
    """The gateway, over a real connection to a tool server that answers as SSE or as one JSON body."""
    manager = StreamableHTTPSessionManager(Server("s", on_list_tools=_list, on_call_tool=_call),
                                           json_response=request.param)

    @contextlib.asynccontextmanager
    async def lifespan(app):
        async with manager.run():
            yield

    listening = socket.socket()
    listening.bind(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(Starlette(routes=[Mount("/mcp", app=manager.handle_request)],
                                                     lifespan=lifespan), log_level="critical", timeout_graceful_shutdown=0))
    serving = asyncio.create_task(server.serve(sockets=[listening]))
    await until(lambda: server.started)
    registry = MCPRegistry()
    registry.register("search", "r1", f"http://127.0.0.1:{listening.getsockname()[1]}/mcp/")
    yield MCPGateway(registry)
    server.should_exit = server.force_exit = True
    await asyncio.wait({serving}, timeout=5)
    listening.close()


@pytest.mark.asyncio
async def test_a_result_and_a_crash_in_the_tool_are_both_answers(gateway):
    assert await gateway.invoke("search", {}, caller="u_a") == {"content": ["x"]}
    for _ in range(5):
        with pytest.raises(MCPToolError, match="Internal server error"):
            await gateway.invoke("search", {"crash": True}, caller="u_a")
    assert await gateway.invoke("search", {}, caller="u_a") == {"content": ["x"]}


@pytest.mark.asyncio
async def test_a_call_the_tool_holds_ends_at_its_deadline(gateway):
    with pytest.raises(MCPNoAnswer) as raised:
        await asyncio.wait_for(gateway.invoke("search", {"hang": True}, caller="u_a", deadline_s=0.5), 20)
    assert raised.value.timed_out
    assert await gateway.invoke("search", {}, caller="u_a") == {"content": ["x"]}


@pytest.mark.asyncio
async def test_a_result_past_the_limit_is_refused_and_the_replica_keeps_serving(gateway, monkeypatch):
    monkeypatch.setattr(settings, "mcp_max_result_bytes", 100_000)
    assert len((await gateway.invoke("search", {"size": 90_000}, caller="u_a"))["content"][0]) == 90_000
    for _ in range(5):
        with pytest.raises(MCPToolError, match=r"larger than this gateway takes \(100000 bytes\)"):
            await gateway.invoke("search", {"size": 200_000}, caller="u_a")
    assert await gateway.invoke("search", {}, caller="u_a") == {"content": ["x"]}


@pytest.mark.asyncio
async def test_a_refused_connection_never_reached_the_tool():
    registry = MCPRegistry()
    registry.register("search", "r1", "http://127.0.0.1:1/mcp/")
    with pytest.raises(MCPUnavailable):
        await MCPGateway(registry).invoke("search", {}, caller="u_a")
