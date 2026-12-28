"""What the SDK's client makes of a real tool server over Streamable HTTP, on a 127.0.0.1 socket."""
import asyncio
import gzip
import json

import pytest
import pytest_asyncio

from app.core.config import settings
from app.gateway.errors import GatewayError
from app.mcp.gateway import MCPGateway, MCPNoAnswer, MCPNoRoom, MCPToolError, MCPUnavailable
from app.mcp.registry import MCPRegistry
from tests.mcp.http_server import HTTPTool

ONE = {"content": ["x"]}


@pytest_asyncio.fixture(params=[False, True], ids=["sse", "json"])
async def tool(request):
    """A tool server that answers as SSE or as one JSON body."""
    return HTTPTool(json_response=request.param)


@pytest_asyncio.fixture
async def gateway(tool):
    """The gateway, over a real connection to `tool`."""
    async with tool.serving() as endpoint:
        registry = MCPRegistry()
        registry.register("search", "r1", endpoint)
        yield MCPGateway(registry)


def healthy(gateway: MCPGateway) -> dict[str, bool]:
    return {replica["replica_id"]: replica["healthy"] for replica in gateway._registry.get_status()}


@pytest.mark.asyncio
async def test_a_result_and_a_crash_in_the_tool_are_both_answers(gateway):
    assert await gateway.invoke("search", {}, caller="u_a") == ONE
    for _ in range(5):
        with pytest.raises(MCPToolError, match="Internal server error"):
            await gateway.invoke("search", {"crash": True}, caller="u_a")
    assert await gateway.invoke("search", {}, caller="u_a") == ONE


@pytest.mark.asyncio
async def test_a_call_the_tool_holds_ends_at_its_deadline(gateway):
    with pytest.raises(MCPNoAnswer) as raised:
        await asyncio.wait_for(gateway.invoke("search", {"hang": True}, caller="u_a", deadline_s=0.5), 20)
    assert raised.value.timed_out
    assert await gateway.invoke("search", {}, caller="u_a") == ONE


@pytest.mark.asyncio
async def test_a_result_past_the_limit_is_refused_and_the_replica_keeps_serving(gateway, monkeypatch):
    monkeypatch.setattr(settings, "mcp_max_result_bytes", 100_000)
    assert len((await gateway.invoke("search", {"size": 90_000}, caller="u_a"))["content"][0]) == 90_000
    for _ in range(5):
        with pytest.raises(MCPToolError, match=r"larger than this gateway takes \(100000 bytes"):
            await gateway.invoke("search", {"size": 200_000}, caller="u_a")
    assert await gateway.invoke("search", {}, caller="u_a") == ONE


@pytest.mark.asyncio
@pytest.mark.parametrize("content_type, before", [("application/json", b""), ("text/event-stream", b"event: message\ndata: ")])
async def test_a_result_within_the_limit_is_read_however_it_comes(gateway, tool, content_type, before):
    # The SDK's own limit for one event is 1 MiB. And a long name is no reason to refuse a result: nobody repeats it.
    content = {"text": "x" * (settings.mcp_max_result_bytes * 9 // 10), "n" * 5000: 1}
    # Its id is the first after the handshake's, which is 1 for the servers of the SDK here.
    answer = {"jsonrpc": "2.0", "id": 2, "result": {"content": [], "structuredContent": content, "resultType": "complete"}}
    tool.instead["tools/call"] = 200, content_type, before + json.dumps(answer).encode() + b"\n\n", {}
    assert await gateway.invoke("search", {}, caller="u_a") == content


@pytest.mark.asyncio
async def test_a_result_of_more_values_than_a_chat_may_hold_is_refused(gateway, monkeypatch):
    """4 MiB of tiny values were 440 MiB of Python objects, for one call of one tenant."""
    monkeypatch.setattr(settings, "max_json_values", 1000)
    assert await gateway.invoke("search", {"rows": 400}, caller="u_a") == {"rows": [{}] * 400}
    with pytest.raises(MCPToolError, match="1000 JSON keys and values"):
        await gateway.invoke("search", {"rows": 1000}, caller="u_a")
    assert healthy(gateway) == {"r1": True}


@pytest.mark.asyncio
@pytest.mark.parametrize("arguments, at_least", [
    ({"size": 100_000}, 4 * 100_000),  # as it came, as text, and twice while the reply is written
    ({"size": 50_000, "letter": "\U0001f600"}, 3 * 4 * 50_000),  # Python keeps such a text at 4 bytes a letter
    ({"rows": 2000}, 2000 * 288),
], ids=["text", "wide text", "values"])
async def test_what_a_result_takes_in_memory_is_counted(gateway, arguments, at_least):
    held = []
    await gateway.invoke("search", {}, caller="u_a", hold=held.append)
    small = sum(held)
    held.clear()
    await gateway.invoke("search", arguments, caller="u_a", hold=held.append)
    assert small < 50_000 and 0.95 * at_least < sum(held) - small < 8 * at_least


@pytest.mark.asyncio
async def test_a_result_with_no_room_for_it_says_that_the_tool_ran(gateway, tool):
    def no_room(more):
        if more > 10_000:
            raise GatewayError(429, "full")

    with pytest.raises(MCPNoRoom) as raised:
        await gateway.invoke("search", {"size": 100_000}, caller="u_a", hold=no_room)
    assert raised.value.status == 429 and "no room for the tool's result" in str(raised.value)
    assert (tool.runs, healthy(gateway)) == (1, {"r1": True})


@pytest.mark.asyncio
async def test_no_room_even_for_the_handshake_is_a_refusal_before_the_tool_runs(gateway, tool):
    full = GatewayError(429, "full")

    def no_room(more):
        raise full

    with pytest.raises(GatewayError) as raised:
        await gateway.invoke("search", {}, caller="u_a", hold=no_room)
    assert raised.value is full
    assert (tool.runs, healthy(gateway)) == (0, {"r1": True})  # and it is not the replica's failure


@pytest.mark.asyncio
async def test_a_refused_connection_never_reached_the_tool():
    registry = MCPRegistry()
    registry.register("search", "r1", "http://127.0.0.1:1/mcp/")
    with pytest.raises(MCPUnavailable):
        await MCPGateway(registry).invoke("search", {}, caller="u_a")


@pytest.mark.asyncio
async def test_an_endpoint_that_redirects_to_its_slash_works_as_before(tool):
    """Starlette's own way with /mcp when the server is mounted at /mcp/. Such a replica was down after an upgrade."""
    async with tool.serving() as endpoint:
        registry = MCPRegistry()
        gateway = MCPGateway(registry)
        assert await gateway.discover(endpoint.rstrip("/"), "r1") == ["search"]
        assert await gateway.invoke("search", {"size": 3}, caller="u_a") == {"content": ["xxx"]}
    assert (tool.runs, healthy(gateway)) == (1, {"r1": True})


# -- an HTTP error in place of an answer -----------------------------------------------


def html(status: int) -> tuple:
    return status, "text/html", b"<html>the proxy's page</html>", {}


def json_rpc_error(status: int) -> tuple:
    error = {"jsonrpc": "2.0", "id": None, "error": {"code": -32602, "message": "no such field"}}
    return status, "application/json", json.dumps(error).encode(), {}


@pytest_asyncio.fixture
async def two(monkeypatch):
    """A gateway with two replicas, and the tool server of each."""
    monkeypatch.setattr(settings, "mcp_circuit_breaker_cooldown", 3600)
    first, second = HTTPTool(), HTTPTool()
    async with first.serving() as one, second.serving() as other:
        registry = MCPRegistry()
        registry.register("search", "r1", one)
        registry.register("search", "r2", other)
        yield MCPGateway(registry), first, second


async def shared_breaker_opens(gateway: MCPGateway, first: HTTPTool) -> bool:
    """Whether calls of several tenants that end as they do now switch r1 off for everyone."""
    gateway._registry.mark_unhealthy("search", "r2")  # so that r1 is asked first
    for n in range(settings.mcp_circuit_breaker_threshold + 1):
        gateway._registry.mark_healthy("search", "r1")
        try:
            await gateway.invoke("search", {}, caller=f"u_{n % 2}")
        except (MCPNoAnswer, MCPToolError):
            pass
        gateway._registry.mark_unhealthy("search", "r2")
    return not await gateway._gate("search", "r1", "u_new").admit()


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", [*map(html, (401, 404, 429)), (503, "application/json", b'{"message": "full"}', {"Retry-After": "1"})])
async def test_a_call_turned_away_goes_to_the_next_replica_and_counts_as_a_failure(two, answer):
    gateway, first, second = two
    first.instead["tools/call"] = answer
    assert await gateway.invoke("search", {}, caller="u_a") == ONE
    assert (first.runs, second.runs, healthy(gateway)) == (0, 1, {"r1": False, "r2": True})
    assert await shared_breaker_opens(gateway, first)


@pytest.mark.asyncio
async def test_a_proxy_whose_server_is_down_says_so_before_the_call_and_the_next_replica_takes_it(two):
    gateway, first, second = two
    first.instead = dict.fromkeys(("initialize", "server/discover", "notifications/initialized"), html(503))
    assert await gateway.invoke("search", {}, caller="u_a") == ONE
    assert (first.runs, second.runs, healthy(gateway)) == (0, 1, {"r1": False, "r2": True})


@pytest.mark.asyncio
@pytest.mark.parametrize("status, headers", [(500, {}), (502, {}), (503, {}), (504, {}), (502, {"Retry-After": "1"})])
async def test_a_call_lost_behind_a_proxy_may_have_run_and_is_not_sent_again(two, status, headers):
    """Envoy's 503 too: it says so for a server that is down, and for one that dropped the call it had taken."""
    gateway, first, second = two
    first.instead["tools/call"], first.runs_first = (*html(status)[:3], headers), True
    with pytest.raises(MCPNoAnswer, match=f"HTTP {status}") as raised:
        await gateway.invoke("search", {}, caller="u_a")
    assert not raised.value.timed_out
    assert (first.runs, second.runs, healthy(gateway)) == (1, 0, {"r1": False, "r2": True})
    assert await shared_breaker_opens(gateway, first)


@pytest.mark.asyncio
@pytest.mark.parametrize("answer, message", [(html(413), "HTTP 413"), (html(400), "HTTP 400"),
                                             (json_rpc_error(400), "no such field"), (json_rpc_error(500), "no such field"),
                                             (json_rpc_error(503), "no such field")])
async def test_what_is_said_of_the_calls_own_arguments_counts_on_no_breaker(two, answer, message):
    gateway, first, second = two
    first.instead["tools/call"] = answer
    with pytest.raises(MCPToolError, match=message):
        await gateway.invoke("search", {}, caller="u_a")
    assert (second.runs, healthy(gateway)) == (0, {"r1": True, "r2": True})
    assert not await shared_breaker_opens(gateway, first)


@pytest.mark.asyncio
async def test_an_error_after_the_tool_answered_does_not_send_the_call_on(two):
    # After a result the SDK lists the tools, for the schema it is to have: a 429 there is not of the call.
    gateway, first, second = two
    first.instead["tools/list"] = html(429)
    with pytest.raises(MCPNoAnswer, match="HTTP 429"):
        await gateway.invoke("search", {}, caller="u_a")
    assert (first.runs, second.runs) == (1, 0)


@pytest.mark.asyncio
async def test_an_answer_compressed_all_the_same_is_refused(two):
    """Only its packed size could be counted: 4 MiB of gzip may be 4 GiB of text."""
    gateway, first, second = two
    result = {"jsonrpc": "2.0", "id": 1, "result": {"content": [{"type": "text", "text": "x" * 100_000}]}}
    first.instead["tools/call"] = (200, "application/json", gzip.compress(json.dumps(result).encode()),
                                   {"content-encoding": "gzip"})
    with pytest.raises(MCPToolError, match="compressed its answer"):
        await gateway.invoke("search", {}, caller="u_a")


@pytest.mark.asyncio
async def test_a_call_that_cannot_be_written_never_left_and_is_no_replicas_fault(two):
    """Half an emoji: six such calls of two tenants switched both replicas off, and each "may have run"."""
    gateway, first, second = two
    for n in range(2 * settings.mcp_circuit_breaker_threshold):
        with pytest.raises(MCPUnavailable):
            await gateway.invoke("search", {"q": "cut \ud83d"}, caller=f"u_{n % 2}")
    assert (first.runs, second.runs, healthy(gateway)) == (0, 0, {"r1": True, "r2": True})
    assert await gateway.invoke("search", {}, caller="u_new") == ONE
