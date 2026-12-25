"""auth_mode "keys" through the real app: who gets in, as which tenant, and to which endpoints."""
import pytest

from app.auth.keys import Limits, new_api_key
from app.gateway.tenancy import tenant_id_for_name
from tests.gateway.app_harness import ADMIN_TOKEN, SONNET, FakeAdapter


@pytest.mark.asyncio
@pytest.mark.parametrize("key,code", [(None, "missing_api_key"), ("sk-whatever", "invalid_api_key"),
                                      (new_api_key(), "invalid_api_key")])
async def test_no_key_or_an_unknown_key_is_a_401_before_any_provider_call(harness, key, code):
    adapter = harness.sonnet()
    harness.keys_mode()
    r = await harness.chat(key)
    assert r.status_code == 401, r.text
    error = r.json()["error"]
    assert (error["type"], error["code"]) == ("invalid_request_error", code)
    assert r.headers["www-authenticate"].startswith("Bearer") and r.headers["x-request-id"]
    assert not adapter.requests


@pytest.mark.asyncio
async def test_a_valid_key_is_served_as_its_tenant(harness):
    adapter = harness.sonnet()
    harness.keys_mode()
    api_key = await harness.issue("acme")
    r = await harness.chat(api_key)
    assert r.status_code == 200, r.text
    row = harness.usage_rows[0]
    assert row["tenant_id"] == tenant_id_for_name("acme")
    assert row["key_id"].startswith("key_")
    assert api_key not in str(row) and api_key not in str(adapter.requests[0])


@pytest.mark.asyncio
async def test_a_revoked_key_stops_working_at_once_on_this_instance(harness):
    harness.sonnet()
    harness.keys_mode()
    api_key, record = await harness.keys.issue("acme", "prod")
    assert (await harness.chat(api_key)).status_code == 200
    revoked = await harness.request("POST", f"/v1/admin/keys/{record.key_id}/revoke", key=ADMIN_TOKEN)
    assert revoked.status_code == 200, revoked.text
    r = await harness.chat(api_key)
    assert r.status_code == 401 and "revoked" in r.json()["error"]["message"]


@pytest.mark.asyncio
async def test_the_admin_token_cannot_spend_as_a_tenant(harness):
    adapter = harness.sonnet()
    harness.keys_mode()
    r = await harness.chat(ADMIN_TOKEN)
    assert r.status_code == 403 and r.json()["error"]["code"] == "admin_not_a_tenant"
    assert not adapter.requests


@pytest.mark.asyncio
async def test_a_key_may_use_only_its_allowed_models(harness):
    claude, gpt = FakeAdapter(), FakeAdapter()
    harness.providers(anthropic=(*SONNET, claude), openai=("gpt-4o", ("gpt-*",), gpt))
    harness.keys_mode()
    api_key = await harness.issue("acme", allowed_models=["claude-*"])
    assert (await harness.chat(api_key, model="claude-sonnet-5-5")).status_code == 200
    r = await harness.chat(api_key, model="gpt-4o")
    assert r.status_code == 403, r.text
    assert (r.json()["error"]["code"], r.json()["error"]["param"]) == ("model_not_allowed", "model")
    assert (await harness.chat(api_key, model="auto")).status_code == 403  # "auto" must be listed itself
    assert not gpt.requests


@pytest.mark.asyncio
async def test_a_provider_prefixed_model_is_checked_by_its_model(harness):
    claude = FakeAdapter()
    harness.providers(anthropic=(*SONNET, claude))
    harness.keys_mode()
    api_key = await harness.issue("acme", allowed_models=["claude-sonnet-*"])
    assert (await harness.chat(api_key, model="anthropic/claude-sonnet-5-5")).status_code == 200


# ----------------------------------------------------------------------
# Admin-only surfaces
# ----------------------------------------------------------------------

ADMIN_ONLY = [
    ("POST", "/v1/experiments/promote", {"min_samples": 1}),
    ("POST", "/v1/mcp/servers/register", {"replica_id": "r1", "endpoint": "http://169.254.169.254/"}),
    ("POST", "/v1/mcp/tools/search/register", {"replica_id": "r1", "endpoint": "http://10.0.0.5/"}),
    ("POST", "/v1/routing/configs", {"tenant": "acme", "config_id": "cfg", "targets": []}),
    ("DELETE", "/v1/routing/configs/cfg?tenant=acme", None),
    ("GET", "/v1/admin/keys", None),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("method,path,body", ADMIN_ONLY)
async def test_operator_surfaces_refuse_a_tenant_key(harness, method, path, body):
    harness.keys_mode()
    api_key = await harness.issue("acme")
    r = await harness.request(method, path, key=api_key, json=body)
    assert r.status_code == 403, r.text
    assert r.json()["error"]["code"] == "admin_required"


@pytest.mark.asyncio
@pytest.mark.parametrize("method,path,body", ADMIN_ONLY)
async def test_operator_surfaces_are_off_without_an_admin_token_even_in_open_mode(harness, method, path, body):
    harness.open_mode(admin_token="")
    r = await harness.request(method, path, key="anything", json=body)
    assert r.status_code == 403 and r.json()["error"]["code"] == "admin_disabled"


class FakeMCPGateway:
    def __init__(self):
        self.discovered = []

    async def discover(self, endpoint, replica_id):
        self.discovered.append(endpoint)
        return ["search"]


@pytest.mark.asyncio
async def test_the_admin_token_may_register_an_mcp_server(harness):
    harness.keys_mode()
    gateway = FakeMCPGateway()
    harness.set_state(mcp_gateway=gateway)
    r = await harness.request("POST", "/v1/mcp/servers/register", key=ADMIN_TOKEN,
                              json={"replica_id": "r1", "endpoint": "http://mcp.internal:9000"})
    assert r.status_code == 200 and gateway.discovered == ["http://mcp.internal:9000"]


class FakeConfigRegistry:
    def __init__(self):
        self.configs = {}

    async def create(self, config):
        self.configs[(config.tenant_id, config.config_id)] = config
        return True

    async def get(self, tenant_id, config_id):
        return self.configs.get((tenant_id, config_id))

    async def list_configs(self, tenant_id):
        return [c.config_id for (t, _), c in self.configs.items() if t == tenant_id]

    async def delete(self, tenant_id, config_id):
        return self.configs.pop((tenant_id, config_id), None) is not None


@pytest.mark.asyncio
async def test_routing_configs_are_written_by_the_admin_and_read_by_their_tenant(harness):
    harness.keys_mode()
    configs = FakeConfigRegistry()
    harness.set_state(config_registry=configs)
    acme, other = await harness.issue("acme"), await harness.issue("other")

    created = await harness.request("POST", "/v1/routing/configs", key=ADMIN_TOKEN, json={
        "tenant": "acme", "config_id": "cfg_fast",
        "targets": [{"provider": "anthropic", "model": "claude-haiku-5-5"}]})
    assert created.status_code == 200 and created.json()["tenant_id"] == tenant_id_for_name("acme")

    mine = await harness.request("GET", "/v1/routing/configs", key=acme)
    assert mine.json() == {"tenant_id": tenant_id_for_name("acme"), "configs": ["cfg_fast"]}
    assert (await harness.request("GET", "/v1/routing/configs/cfg_fast", key=acme)).status_code == 200
    assert (await harness.request("GET", "/v1/routing/configs/cfg_fast", key=other)).status_code == 404
    snooping = await harness.request("GET", "/v1/routing/configs?tenant=acme", key=other)
    assert snooping.status_code == 403 and snooping.json()["error"]["code"] == "other_tenant"
    as_admin = await harness.request("GET", "/v1/routing/configs?tenant=acme", key=ADMIN_TOKEN)
    assert as_admin.json()["configs"] == ["cfg_fast"]

    unnamed = await harness.request("POST", "/v1/routing/configs", key=ADMIN_TOKEN, json={"config_id": "x"})
    assert unnamed.status_code == 400 and unnamed.json()["error"]["param"] == "tenant"
    deleted = await harness.request("DELETE", "/v1/routing/configs/cfg_fast?tenant=acme", key=ADMIN_TOKEN)
    assert deleted.status_code == 200 and configs.configs == {}


# ----------------------------------------------------------------------
# Open mode
# ----------------------------------------------------------------------

@pytest.mark.asyncio
async def test_open_mode_serves_loopback_and_refuses_other_interfaces(harness):
    harness.sonnet()
    harness.open_mode()
    body = {"model": "claude-sonnet-5-5", "messages": [{"role": "user", "content": "hi"}]}
    local = await harness.request("POST", "/v1/chat/completions", key="dev", json=body,
                                  base_url="http://127.0.0.1:8070")
    assert local.status_code == 200, local.text
    lan = await harness.request("POST", "/v1/chat/completions", key="dev", json=body,
                                base_url="http://192.168.1.20:8070")
    assert lan.status_code == 403 and lan.json()["error"]["code"] == "open_mode_loopback_only"


@pytest.mark.asyncio
async def test_health_needs_no_key_and_metrics_need_the_operator(harness):
    # Changed on purpose: /metrics was public, and it carries every tenant's spend.
    harness.keys_mode()
    harness.sonnet()
    assert (await harness.request("GET", "/v1/health")).status_code == 200
    assert (await harness.request("GET", "/metrics")).status_code == 401
    tenant_key = await harness.issue("acme")
    assert (await harness.request("GET", "/metrics", key=tenant_key)).status_code == 401
    assert (await harness.request("GET", "/metrics", key=ADMIN_TOKEN)).status_code == 200


@pytest.mark.asyncio
async def test_a_tenant_plan_change_applies_at_once_on_this_instance(harness):
    harness.sonnet()
    harness.keys_mode()
    harness.budgets()
    api_key = await harness.issue("acme")
    assert (await harness.chat(api_key, max_tokens=1000)).status_code == 200
    plan = await harness.request("PUT", "/v1/admin/tenants/acme", key=ADMIN_TOKEN,
                                 json={"limits": {"monthly_usd": 0.0001}})
    assert plan.status_code == 200, plan.text
    assert plan.json()["limits"] == Limits(monthly_usd=0.0001).to_dict()
    r = await harness.chat(api_key, max_tokens=1000)
    assert r.status_code == 402 and r.json()["error"]["code"] == "budget_exceeded"
