"""What a caller without the operator's token reads: no tenant's spend, no internal endpoint."""
import httpx
import pytest

from app.auth.authenticator import Authenticator
from app.auth.keys import Limits
from app.main import app
from app.mcp.registry import MCPRegistry
from tests.gateway.app_harness import ADMIN_TOKEN, reply

INTERNAL = "http://crm-mcp.internal:9000/mcp?token=s3cr3t"


def mcp_with_an_internal_replica() -> MCPRegistry:
    registry = MCPRegistry()
    registry.register("crm_lookup", "crm-1", INTERNAL)
    return registry


@pytest.mark.asyncio
async def test_a_scrape_needs_the_metrics_token_or_the_admin_token_never_a_tenant_key(harness):
    harness.sonnet(reply())
    harness.set_state(auth=Authenticator(mode="keys", registry=harness.keys, admin_token=ADMIN_TOKEN,
                                         metrics_token="scrape-" + "s" * 40))
    tenant_key = await harness.issue("acme")
    assert (await harness.chat(tenant_key, max_tokens=10)).status_code == 200
    statuses = {}
    for name, bearer in {"none": None, "tenant key": tenant_key, "metrics token": "scrape-" + "s" * 40,
                         "admin token": ADMIN_TOKEN, "a guess": "scrape-guess"}.items():
        statuses[name] = (await harness.request("GET", "/metrics", key=bearer)).status_code
    assert statuses == {"none": 401, "tenant key": 401, "metrics token": 200, "admin token": 200, "a guess": 401}


@pytest.mark.asyncio
async def test_open_mode_serves_metrics_to_its_local_callers(harness):
    harness.open_mode()
    assert (await harness.request("GET", "/metrics")).status_code == 200


@pytest.mark.asyncio
async def test_health_tells_anyone_its_status_and_only_the_operator_its_details(harness):
    harness.sonnet(reply())
    harness.keys_mode()
    harness.set_state(mcp_registry=mcp_with_an_internal_replica())
    tenant_key = await harness.issue("acme")
    anyone = await harness.request("GET", "/v1/health")
    tenant = await harness.request("GET", "/v1/health", key=tenant_key)
    operator = await harness.request("GET", "/v1/health", key=ADMIN_TOKEN)
    assert anyone.json() == tenant.json() == {"status": "ok", "service": "inferroute"}
    details = operator.json()
    assert details["status"] == "ok" and details["providers"]
    assert details["mcp_replicas"][0]["endpoint"] == INTERNAL
    assert set(details["db"]["migration"]) == {"schema", "indexes", "rag"}


@pytest.mark.asyncio
async def test_a_tenant_lists_the_mcp_tools_without_their_endpoints(harness):
    harness.keys_mode()
    harness.set_state(mcp_registry=mcp_with_an_internal_replica())
    await harness.keys.set_tenant_limits("acme", Limits(mcp_tools=("crm_lookup",)))  # a tenant lists what it is granted
    tenant_key = await harness.issue("acme")
    tenant = (await harness.request("GET", "/v1/mcp/tools", key=tenant_key)).json()
    assert tenant["tools"] == ["crm_lookup"]
    assert tenant["replicas"] == [{"tool_name": "crm_lookup", "replica_id": "crm-1", "healthy": True,
                                   "in_flight": 0}]
    operator = (await harness.request("GET", "/v1/mcp/tools", key=ADMIN_TOKEN)).json()
    assert operator["replicas"][0]["endpoint"] == INTERNAL
