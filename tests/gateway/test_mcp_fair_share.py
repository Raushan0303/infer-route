"""Tool calls through the real app: each takes a place among its tenant's calls in flight, and has a deadline."""
import asyncio

import pytest
from mcp import Client

from app.auth.keys import Limits
from app.core.config import settings
from app.gateway.in_flight import counts_in_flight
from app.main import bodies_in_flight
from app.mcp.gateway import MCPDeadline, MCPGateway, MCPNoAnswer, MCPNoRoom, MCPUnavailable
from app.mcp.registry import MCPRegistry
from tests.chaos.test_error_table import until
from tests.gateway.app_harness import ADMIN_TOKEN
from tests.gateway.test_rag_held import Client as SlowClient
from tests.mcp.http_server import HTTPTool
from tests.mcp.test_fair_tools import Tool


@pytest.fixture
def tool(harness):
    tool = Tool()
    registry = MCPRegistry()
    registry.register("search", "r1", "mcp://a")
    harness.keys_mode()
    harness.set_state(mcp_registry=registry, mcp_gateway=MCPGateway(registry, lambda *_: Client(tool.server)))
    return tool


async def issue(harness, tenant, **limits):
    await harness.keys.set_tenant_limits(tenant, Limits(mcp_tools=("search",), **limits))
    return await harness.issue(tenant)


async def invoke(harness, key, do="ok", **headers):
    async with asyncio.timeout(10):  # a call that no deadline ends fails its test here
        return await harness.request("POST", "/v1/mcp/tools/search/invoke", key=key, json={"do": do},
                                     headers={name.replace("_", "-"): value for name, value in headers.items()})


def test_only_the_calls_that_wait_on_a_model_or_a_tool_count():
    assert counts_in_flight("/v1/mcp/tools/search/invoke") and counts_in_flight("/v1/chat/completions")
    for path in ("/v1/mcp/tools", "/v1/mcp/tools/search/register", "/v1/mcp/tools/a/b/invoke", "/v1/usage"):
        assert not counts_in_flight(path)


@pytest.mark.asyncio
async def test_a_tenants_slow_tool_calls_stop_at_its_own_limit_and_give_their_places_back(harness, tool):
    noisy, quiet = await issue(harness, "noisy", max_in_flight=3), await issue(harness, "quiet")
    held = [asyncio.create_task(invoke(harness, noisy, "hang")) for _ in range(3)]
    await until(lambda: tool.runs == 3)
    refused = await invoke(harness, noisy)
    assert (refused.status_code, refused.json()["error"]["code"]) == (429, "tenant_concurrency_limit")
    # Chats and tool calls are one count.
    assert (await harness.chat(noisy)).json()["error"]["code"] == "tenant_concurrency_limit"
    assert (await invoke(harness, quiet)).status_code == 200
    tool.release.set()
    assert [r.status_code for r in await asyncio.gather(*held)] == [200] * 3
    assert (await invoke(harness, noisy)).status_code == 200


@pytest.mark.asyncio
async def test_one_tenants_bad_arguments_leave_the_tool_on_for_another(harness, tool):
    noisy, quiet = await issue(harness, "noisy"), await issue(harness, "quiet")
    assert {(await invoke(harness, noisy, "crash")).status_code for _ in range(5)} == {422}
    assert (await invoke(harness, quiet)).status_code == 200


@pytest.mark.asyncio
@pytest.mark.parametrize("body, param", [(rb'{"do": "\ud83d"}', None), (rb'{"payload": {"a": [{"\udfff": 1}]}}', "payload")])
async def test_half_an_emoji_in_the_arguments_is_refused_before_a_tool_is_asked(harness, tool, body, param):
    """It was a 502 that said the tool may have run, and switched the replica off for everyone."""
    key = await issue(harness, "noisy")
    for _ in range(5):
        r = await harness.request("POST", "/v1/mcp/tools/search/invoke", key=key, content=body)
        assert (r.status_code, r.json()["error"]["code"], r.json()["error"]["param"]) == (400, "invalid_value", param)
        assert "lone surrogate" in r.json()["error"]["message"] and r.headers["x-inferroute-billed"] == "no"
    assert tool.runs == 0
    whole = await harness.request("POST", "/v1/mcp/tools/search/invoke", key=key, content=rb'{"do": "\ud83d\ude00\u0000"}')
    assert whole.status_code == 200 and tool.runs == 1


@pytest.mark.asyncio
async def test_a_tool_call_ends_at_the_deadline_the_caller_asked_for(harness, tool):
    key = await issue(harness, "acme")
    r = await invoke(harness, key, "hang", x_request_timeout="0.05")
    assert (r.status_code, r.json()["error"]["code"]) == (504, "tool_may_have_run")
    assert r.headers["x-should-retry"] == "false" and r.headers["x-inferroute-billed"] == "no"
    for bad in ("soon", "0", str(settings.request_deadline_max_s + 1)):
        assert (await invoke(harness, key, x_request_timeout=bad)).status_code == 400
    assert tool.runs == 1


@pytest.mark.asyncio
async def test_a_tool_call_ends_at_the_gateways_own_deadline_when_the_caller_names_none(harness, tool, monkeypatch):
    monkeypatch.setattr(settings, "request_deadline_s", 0.05)
    r = await asyncio.wait_for(invoke(harness, await issue(harness, "acme"), "hang"), 5)
    assert (r.status_code, r.json()["error"]["code"]) == (504, "tool_may_have_run")


@pytest.mark.asyncio
async def test_a_tenant_is_not_told_how_many_calls_the_others_have_on_a_tool(harness, tool):
    key = await issue(harness, "acme")
    listed = (await harness.request("GET", "/v1/mcp/tools", key=key)).json()["replicas"]
    assert listed == [{"tool_name": "search", "replica_id": "r1", "healthy": True}]
    listed = (await harness.request("GET", "/v1/mcp/tools", key=ADMIN_TOKEN)).json()["replicas"]
    assert listed[0]["in_flight"] == 0 and listed[0]["endpoint"] == "mcp://a"


@pytest.mark.asyncio
@pytest.mark.parametrize("limit, others, status", [("max_body_bytes_in_flight_per_tenant", "acme", 429),
                                                   ("max_body_bytes_in_flight", "quiet", 503)])
async def test_results_count_in_the_bytes_in_flight_and_one_without_room_says_that_the_tool_ran(
        harness, monkeypatch, limit, others, status):
    """Thirty results of 4 MiB at once took the process to 3.6 GiB: nothing added them up."""
    tool = HTTPTool()
    async with tool.serving() as endpoint:
        registry = MCPRegistry()
        registry.register("search", "r1", endpoint)
        harness.keys_mode()
        harness.set_state(mcp_registry=registry, mcp_gateway=MCPGateway(registry))
        acme, other = await issue(harness, "acme"), await issue(harness, others)
        monkeypatch.setattr(settings, limit, 500_000)

        async def call(key, **arguments):
            async with asyncio.timeout(20):
                return await harness.request("POST", "/v1/mcp/tools/search/invoke", key=key, json=arguments)

        held = asyncio.create_task(call(other, hang=True))
        await until(lambda: tool.runs == 1)
        r = await call(acme, size=200_000)
        assert (r.status_code, r.json()["error"]["code"]) == (status, "tool_may_have_run")
        assert "ran, and its result was dropped" in r.json()["error"]["message"]
        assert r.headers["x-should-retry"] == "false" and "retry-after" not in r.headers
        assert (await call(acme, size=1000)).status_code == 200
        tool.release.set()
        assert (await held).status_code == 200
        assert (await call(acme, size=200_000)).status_code == 200  # a result alone always fits, and all is given back


@pytest.mark.asyncio
async def test_a_result_is_not_counted_again_while_its_reply_goes_out(harness):
    """It counts four times its size by then: what it took to read and to write it."""
    tool = HTTPTool()
    async with tool.serving() as endpoint:
        registry = MCPRegistry()
        registry.register("search", "r1", endpoint)
        harness.keys_mode()
        harness.set_state(mcp_registry=registry, mcp_gateway=MCPGateway(registry))
        slow = SlowClient("/v1/mcp/tools/search/invoke", await issue(harness, "acme"), {"size": 400_000}, reads=False)
        await until(lambda: slow.waits)
        assert slow.status == 200 and bodies_in_flight.total == slow.counted_at_first > 400_000
        slow.may_read.set()
        await slow.done
        assert slow.size > 400_000 and not bodies_in_flight.total


@pytest.mark.asyncio
@pytest.mark.parametrize("error, status, error_type, code, retry_after", [
    (MCPNoAnswer("", timed_out=True), 504, "server_error", "tool_may_have_run", None),
    (MCPNoAnswer("", timed_out=False), 502, "server_error", "tool_may_have_run", None),
    (MCPNoRoom("", status=429), 429, "rate_limit_error", "tool_may_have_run", None),
    (MCPNoRoom("", status=503), 503, "server_error", "tool_may_have_run", None),
    (MCPDeadline(), 504, "server_error", "request_deadline_exceeded", None),
    (MCPUnavailable("", retry_after_s=1.2), 503, "server_error", "tool_unavailable", "2"),
    (MCPUnavailable("", retry_after_s=0.0), 503, "server_error", "tool_unavailable", "1"),
    (MCPUnavailable(""), 502, "server_error", "upstream_error", None),
])
async def test_each_way_a_tool_call_fails_has_its_own_reply(harness, error, status, error_type, code, retry_after):
    class Fails:
        async def invoke(self, *args, **kwargs):
            raise error

    harness.keys_mode()
    harness.set_state(mcp_registry=MCPRegistry(), mcp_gateway=Fails())
    r = await invoke(harness, await issue(harness, "acme"))
    assert (r.status_code, r.json()["error"]["type"], r.json()["error"]["code"]) == (status, error_type, code)
    assert r.headers.get("retry-after") == retry_after
    if code == "tool_may_have_run":
        assert r.headers["x-should-retry"] == "false"
        whose = "this tenant's calls in flight hold"
        assert (whose in r.json()["error"]["message"]) == (status == 429)
