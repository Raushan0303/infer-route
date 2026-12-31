"""MCP at the tenant edge (SEC-G5): the tool server learns who called, and a failed replica recovers.

Replicas are in-process MCP servers built with the SDK's low-level Server,
reached through the SDK Client, as in test_gateway.py.
"""
import mcp_types as types
import pytest
from mcp import Client
from mcp.server.lowlevel import Server

from app.core.config import Settings
from app.mcp.gateway import CALLER_META_KEY, MCPGateway
from app.mcp.registry import MCPRegistry


def recording_server(tag: str, seen: list) -> Server:
    async def on_list_tools(ctx, params):
        return types.ListToolsResult(tools=[types.Tool(name="crm_lookup", input_schema={"type": "object"})])

    async def on_call_tool(ctx, params):
        seen.append(dict(params.meta or {}))
        return types.CallToolResult(content=[types.TextContent(text=tag)], structured_content={"replica": tag})

    return Server(f"crm-{tag}", on_list_tools=on_list_tools, on_call_tool=on_call_tool)


def flaky_factory(servers: dict, failures: dict, calls: list):
    """Each endpoint fails (a refused connection) as many times as `failures` says, then serves."""
    def make(endpoint, _):
        calls.append(endpoint)
        if failures.get(endpoint, 0) > 0:
            failures[endpoint] -= 1
            raise ConnectionError("connection refused")
        return Client(servers[endpoint])
    return make


def test_mcp_is_off_unless_the_operator_turns_it_on():
    assert Settings().mcp_enabled is False


@pytest.mark.asyncio
async def test_the_tool_server_is_told_the_callers_opaque_tenant_id_in_meta():
    seen: list = []
    registry = MCPRegistry()
    registry.register("crm_lookup", "crm-1", "mcp://crm")
    gateway = MCPGateway(registry, flaky_factory({"mcp://crm": recording_server("a", seen)}, {}, []))
    await gateway.invoke("crm_lookup", {}, caller="u_0123")
    assert seen[-1][CALLER_META_KEY] == "u_0123"


@pytest.mark.asyncio
async def test_a_replica_that_failed_once_serves_the_next_call():
    # One failed call marked the only replica unhealthy for good: every later
    # call, from every tenant, was "No healthy replicas" until a restart.
    seen: list = []
    registry = MCPRegistry()
    registry.register("crm_lookup", "crm-1", "mcp://crm")
    calls: list = []
    gateway = MCPGateway(registry, flaky_factory({"mcp://crm": recording_server("a", seen)}, {"mcp://crm": 1}, calls))
    with pytest.raises(RuntimeError, match="All replicas"):
        await gateway.invoke("crm_lookup", {})
    assert await gateway.invoke("crm_lookup", {}) == {"replica": "a"}
    assert registry.get_status()[0]["healthy"] is True


@pytest.mark.asyncio
async def test_a_replica_that_failed_is_tried_after_the_ones_that_work():
    seen: list = []
    registry = MCPRegistry()
    registry.register("crm_lookup", "crm-1", "mcp://a")
    registry.register("crm_lookup", "crm-2", "mcp://b")
    calls: list = []
    servers = {"mcp://a": recording_server("a", seen), "mcp://b": recording_server("b", seen)}
    gateway = MCPGateway(registry, flaky_factory(servers, {"mcp://a": 1}, calls))
    assert await gateway.invoke("crm_lookup", {}) == {"replica": "b"}
    calls.clear()
    assert await gateway.invoke("crm_lookup", {}) == {"replica": "b"}
    assert calls == ["mcp://b"]  # the healthy replica first; crm-1 stays a fallback


@pytest.mark.asyncio
async def test_the_breaker_stops_calls_to_a_dead_replica_and_lets_one_through_after_its_cooldown(monkeypatch):
    from app.core.config import settings
    monkeypatch.setattr(settings, "mcp_circuit_breaker_threshold", 2)
    seen: list = []
    registry = MCPRegistry()
    registry.register("crm_lookup", "crm-1", "mcp://a")
    calls: list = []
    gateway = MCPGateway(registry, flaky_factory({"mcp://a": recording_server("a", seen)}, {"mcp://a": 2}, calls))
    for _ in range(2):
        with pytest.raises(RuntimeError, match="All replicas"):
            await gateway.invoke("crm_lookup", {})
    calls.clear()
    with pytest.raises(RuntimeError):
        await gateway.invoke("crm_lookup", {})
    assert calls == []  # open: not called
    breaker = gateway._get_breaker("crm_lookup", "crm-1")
    breaker._last_failure_time -= breaker.cooldown_s + 1  # the cooldown has passed
    assert await gateway.invoke("crm_lookup", {}) == {"replica": "a"}
