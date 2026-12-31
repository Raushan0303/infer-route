"""The MCP register routes keep each registration in Postgres and say whether it was kept (OP-04)."""
import pytest

from app.mcp.registry import MCPRegistry
from tests.gateway.app_harness import ADMIN_TOKEN


class KeepingRegistry(MCPRegistry):
    """The real registry, with Postgres replaced by a list (or refusing, when `kept` is False)."""

    def __init__(self, kept: bool):
        super().__init__()
        self.kept, self.calls = kept, []

    async def keep(self, tool_names, replica_id, endpoint) -> bool:
        self.calls.append((list(tool_names), replica_id, endpoint))
        return self.kept


class DiscoveringGateway:
    def __init__(self, registry: MCPRegistry):
        self._registry = registry

    async def discover(self, endpoint, replica_id):
        self._registry.register("search", replica_id, endpoint)
        return ["search"]


@pytest.mark.asyncio
@pytest.mark.parametrize("kept", [True, False])
async def test_registering_a_tool_keeps_it_and_says_whether_it_outlives_a_restart(harness, kept):
    harness.keys_mode()
    registry = KeepingRegistry(kept)
    harness.set_state(mcp_registry=registry)
    r = await harness.request("POST", "/v1/mcp/tools/search/register", key=ADMIN_TOKEN,
                              json={"replica_id": "r1", "endpoint": "http://mcp.internal:9000"})
    assert r.status_code == 200 and r.json()["persisted"] is kept
    assert registry.calls == [(["search"], "r1", "http://mcp.internal:9000")]
    assert registry.knows("search")  # served by this process either way


@pytest.mark.asyncio
async def test_registering_a_server_keeps_every_tool_it_lists(harness):
    harness.keys_mode()
    registry = KeepingRegistry(True)
    harness.set_state(mcp_registry=registry, mcp_gateway=DiscoveringGateway(registry))
    r = await harness.request("POST", "/v1/mcp/servers/register", key=ADMIN_TOKEN,
                              json={"replica_id": "r1", "endpoint": "http://mcp.internal:9000"})
    assert r.status_code == 200 and r.json() == {"status": "registered", "replica": "r1", "tools": ["search"],
                                                 "persisted": True}
    assert registry.calls == [(["search"], "r1", "http://mcp.internal:9000")]


@pytest.mark.asyncio
async def test_a_server_registered_where_nothing_keeps_it_is_not_called_persisted(harness):
    harness.keys_mode()
    harness.set_state(mcp_registry=None, mcp_gateway=DiscoveringGateway(MCPRegistry()))
    r = await harness.request("POST", "/v1/mcp/servers/register", key=ADMIN_TOKEN,
                              json={"replica_id": "r1", "endpoint": "http://mcp.internal:9000"})
    assert r.status_code == 200 and r.json()["persisted"] is False


@pytest.mark.asyncio
async def test_a_registry_without_postgres_keeps_nothing():
    assert await MCPRegistry().keep(["search"], "r1", "http://mcp.internal:9000") is False


class RemovingRegistry(MCPRegistry):
    """The real registry, with Postgres replaced by a set of (tool, replica) rows (None: Postgres away)."""

    def __init__(self, rows: set[tuple[str, str]] | None):
        super().__init__()
        self.rows = rows

    async def remove(self, replica_id, tool_name=None):
        here, _ = await super().remove(replica_id, tool_name)
        if self.rows is None:
            return here, False
        gone = {row for row in self.rows if row[1] == replica_id and tool_name in (None, row[0])}
        self.rows -= gone
        return sorted(set(here) | {tool for tool, _ in gone}), True


@pytest.mark.asyncio
async def test_the_admin_takes_a_registration_back_here_and_in_postgres(harness):
    # Registrations outlive a restart now, so a mistaken endpoint would get tenants' tool arguments for ever.
    harness.keys_mode()
    registry = RemovingRegistry({("search", "r1"), ("fetch", "r1"), ("search", "r2")})
    for tool, replica in (("search", "r1"), ("fetch", "r1"), ("search", "r2")):
        registry.register(tool, replica, f"http://{replica}.internal")
    harness.set_state(mcp_registry=registry)
    r = await harness.request("DELETE", "/v1/mcp/replicas/r1?tool=search", key=ADMIN_TOKEN)
    assert r.status_code == 200 and r.json() == {"status": "removed", "replica": "r1", "tools": ["search"],
                                                 "persisted": True}
    assert [x["replica_id"] for x in registry.get_status() if x["tool_name"] == "search"] == ["r2"]
    r = await harness.request("DELETE", "/v1/mcp/replicas/r1", key=ADMIN_TOKEN)  # every tool it still serves
    assert r.json()["tools"] == ["fetch"] and not registry.knows("fetch")
    assert registry.rows == {("search", "r2")}
    r = await harness.request("DELETE", "/v1/mcp/replicas/r1", key=ADMIN_TOKEN)
    assert r.status_code == 404


@pytest.mark.asyncio
async def test_a_removal_postgres_did_not_take_is_said_so(harness):
    harness.keys_mode()
    registry = RemovingRegistry(None)
    registry.register("search", "r1", "http://r1.internal")
    harness.set_state(mcp_registry=registry)
    r = await harness.request("DELETE", "/v1/mcp/replicas/r1", key=ADMIN_TOKEN)
    assert r.status_code == 200 and r.json()["persisted"] is False  # gone here, back at the next start
    assert not registry.knows("search")
    r = await harness.request("DELETE", "/v1/mcp/replicas/r9", key=ADMIN_TOKEN)
    assert r.status_code == 503  # Postgres may hold it: worth a retry, not a 404


@pytest.mark.asyncio
async def test_with_mcp_off_a_removal_is_refused_as_the_other_mcp_routes_are(harness):
    harness.keys_mode()
    harness.set_state(mcp_registry=None)
    r = await harness.request("DELETE", "/v1/mcp/replicas/r1", key=ADMIN_TOKEN)
    assert r.status_code == 404 and r.json()["error"]["code"] == "mcp_disabled"
