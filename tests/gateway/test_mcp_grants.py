"""MCP tools per tenant (SEC-G5), through the real app: off by default, granted by the plan, the caller named.

At 720cead any tenant could call any registered tool, the tool server was
not told who called, and with MCP off the invoke route was a 503 (retried).
"""
import pytest

from app.auth.keys import Limits
from app.core.config import settings
from app.gateway.tenancy import tenant_id_for_name, upstream_id_for
from app.mcp.registry import MCPRegistry
from tests.gateway.app_harness import ADMIN_TOKEN


class RecordingTools:
    """The MCP gateway's interface: records each call and who made it."""

    def __init__(self):
        self.calls: list[tuple[str, dict, str | None]] = []

    async def invoke(self, tool_name, payload, *, caller=None, deadline_s=None, hold=None):
        self.calls.append((tool_name, payload, caller))
        return {"answered": tool_name}


@pytest.fixture
def tools(harness):
    registry = MCPRegistry()
    for tool in ("crm_lookup", "crm_update", "search"):
        registry.register(tool, f"{tool}-1", f"http://tools.internal/{tool}")
    gateway = RecordingTools()
    harness.keys_mode()
    harness.set_state(mcp_registry=registry, mcp_gateway=gateway)
    return gateway


async def invoke(harness, key, tool, body=None):
    return await harness.request("POST", f"/v1/mcp/tools/{tool}/invoke", key=key,
                                 json={"payload": {}} if body is None else body)


def code(response):
    return response.status_code, response.json()["error"]["code"]


@pytest.mark.asyncio
async def test_a_tenant_whose_plan_grants_no_tool_calls_none(harness, tools):
    key = await harness.issue("acme")
    assert code(await invoke(harness, key, "crm_lookup")) == (404, "tool_not_found")
    assert tools.calls == []
    assert (await harness.request("GET", "/v1/mcp/tools", key=key)).json() == {"tools": [], "replicas": []}


@pytest.mark.asyncio
async def test_a_plans_grant_lets_its_tenant_call_and_list_only_the_tools_it_names(harness, tools):
    await harness.keys.set_tenant_limits("acme", Limits(mcp_tools=("crm_*",)))
    key = await harness.issue("acme")
    assert (await invoke(harness, key, "crm_lookup")).status_code == 200
    assert code(await invoke(harness, key, "search")) == (404, "tool_not_found")
    listed = (await harness.request("GET", "/v1/mcp/tools", key=key)).json()
    assert listed["tools"] == ["crm_lookup", "crm_update"]
    assert {r["tool_name"] for r in listed["replicas"]} == {"crm_lookup", "crm_update"}
    other = await harness.issue("globex")  # another tenant's plan grants nothing
    assert code(await invoke(harness, other, "crm_lookup")) == (404, "tool_not_found")
    assert [call[0] for call in tools.calls] == ["crm_lookup"]


@pytest.mark.asyncio
async def test_a_keys_own_tool_list_narrows_its_plans_and_never_widens_it(harness, tools):
    await harness.keys.set_tenant_limits("acme", Limits(mcp_tools=("crm_*",)))
    narrow = await harness.issue("acme", limits=Limits(mcp_tools=("crm_lookup",)))
    assert (await invoke(harness, narrow, "crm_lookup")).status_code == 200
    assert code(await invoke(harness, narrow, "crm_update")) == (404, "tool_not_found")
    # A provisioning token may set a key's limits: those must not grant what the plan does not.
    wide = await harness.issue("acme", limits=Limits(mcp_tools=("*",)))
    assert code(await invoke(harness, wide, "search")) == (404, "tool_not_found")


@pytest.mark.asyncio
async def test_the_gateway_wide_default_grants_a_plan_that_names_no_tools(harness, tools, monkeypatch):
    monkeypatch.setattr(settings, "mcp_default_tools", "search, crm_lookup")
    key = await harness.issue("acme")
    assert (await invoke(harness, key, "search")).status_code == 200
    assert code(await invoke(harness, key, "crm_update")) == (404, "tool_not_found")
    await harness.keys.set_tenant_limits("acme", Limits(mcp_tools=()))  # an explicit "none" beats the default
    harness.keys_mode()  # forget the cached plan
    assert code(await invoke(harness, key, "search")) == (404, "tool_not_found")


@pytest.mark.asyncio
async def test_the_tool_server_is_told_an_opaque_id_for_the_tenant_never_its_name_or_key(harness, tools):
    await harness.keys.set_tenant_limits("acme", Limits(mcp_tools=("*",)))
    key = await harness.issue("acme")
    await invoke(harness, key, "search", {"payload": {"q": "x"}})
    _, payload, caller = tools.calls[-1]
    tenant_id = tenant_id_for_name("acme")
    assert payload == {"q": "x"} and caller == upstream_id_for(tenant_id)
    assert caller.startswith("u_") and caller != tenant_id and "acme" not in caller and key not in caller


@pytest.mark.asyncio
async def test_with_mcp_off_the_routes_are_a_404_a_client_does_not_retry(harness):
    harness.keys_mode()
    key = await harness.issue("acme")
    assert code(await invoke(harness, key, "search")) == (404, "mcp_disabled")
    r = await harness.request("POST", "/v1/mcp/tools/search/register", key=ADMIN_TOKEN,
                              json={"replica_id": "r1", "endpoint": "http://tools.internal/"})
    assert code(r) == (404, "mcp_disabled")


@pytest.mark.asyncio
async def test_the_admin_grants_tools_on_a_tenants_plan(harness, tools):
    r = await harness.request("PUT", "/v1/admin/tenants/acme", key=ADMIN_TOKEN,
                              json={"limits": {"mcp_tools": ["crm_lookup"]}})
    assert r.status_code == 200 and r.json()["limits"]["mcp_tools"] == ["crm_lookup"]
    key = await harness.issue("acme")
    assert (await invoke(harness, key, "crm_lookup")).status_code == 200
    for bad in ("crm_lookup", [1], {"crm_lookup": True}):
        r = await harness.request("PUT", "/v1/admin/tenants/acme", key=ADMIN_TOKEN, json={"limits": {"mcp_tools": bad}})
        assert code(r) == (400, "invalid_value"), bad


@pytest.mark.asyncio
async def test_an_invoke_body_with_a_field_beside_payload_is_a_400(harness, tools):
    await harness.keys.set_tenant_limits("acme", Limits(mcp_tools=("*",)))
    key = await harness.issue("acme")
    r = await invoke(harness, key, "search", {"payload": {"q": "x"}, "timeout": 5})
    assert code(r) == (400, "unsupported_parameter") and r.json()["error"]["param"] == "timeout"
    assert code(await invoke(harness, key, "search", {"payload": "x"})) == (400, "invalid_value")
    assert tools.calls == []
    assert (await invoke(harness, key, "search", {"q": "x"})).status_code == 200  # the arguments as the body
    assert tools.calls[-1][1] == {"q": "x"}
