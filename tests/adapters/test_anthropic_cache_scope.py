"""Claude's prompt cache, kept apart per tenant (X-PROMPTCACHE-SIDECHANNEL, SEC-N4).

Claude keeps one cache per workspace, and every tenant's calls go through
the gateway's. At 720cead two tenants sending the same prompt sent the very
same cached prefix (tools and system), so a reply's cached_tokens could tell
tenant B that someone sent that prefix in the last minutes. The setting
INFERROUTE_ANTHROPIC_CACHE_PER_TENANT (on by default in keys mode) opens every cached
prefix with a block naming the tenant's upstream ID.
"""
import pytest
from fastapi.testclient import TestClient

from app.adapters.anthropic import AnthropicAdapter
from app.core.config import Settings, settings
from app.gateway.models import InferRouteRequest

SYSTEM = "You are the support agent. " * 200
TOOL = {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}


def adapter(per_tenant: bool = True) -> AnthropicAdapter:
    return AnthropicAdapter("https://api.anthropic.test/v1", "k", model="claude-sonnet-5-5", cache_per_tenant=per_tenant)


def params(adapter_: AnthropicAdapter, user: str | None, *, system: str | None = SYSTEM, tool: dict = TOOL) -> dict:
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": "hi"}]
    body = {"model": "claude-sonnet-5-5", "messages": messages, "tools": [tool]}
    if user:
        body["user"] = user
    return adapter_.build_params(InferRouteRequest.model_validate(body))[0]


def prefix(sent: dict) -> tuple:
    return sent.get("tools"), sent["system"]


@pytest.mark.parametrize("mode, chosen, apart", [
    ("keys", None, True), ("open", None, False), ("keys", False, False), ("open", True, True)])
def test_tenants_are_kept_apart_by_default_where_there_are_tenants(mode, chosen, apart):
    fields = {} if chosen is None else {"anthropic_cache_per_tenant": chosen}
    assert Settings(_env_file=None, auth_mode=mode, **fields).keeps_claude_caches_apart is apart


def test_off_tenants_share_the_cached_prefix_as_the_docs_say():
    shared = adapter(per_tenant=False)
    assert prefix(params(shared, "u_aaaa")) == prefix(params(shared, "u_bbbb"))


def test_on_each_tenant_has_a_prefix_of_its_own_and_keeps_its_own_cache_hits():
    scoped = adapter()
    a, b = params(scoped, "u_aaaa"), params(scoped, "u_bbbb")
    assert prefix(a) != prefix(b)
    assert prefix(a) == prefix(params(scoped, "u_aaaa"))  # the same tenant reads its own entries
    assert "u_aaaa" in a["system"][0]["text"] and a["system"][1]["text"] == SYSTEM
    # The gateway's default breakpoint still follows the system prompt, so it covers the scope.
    assert "cache_control" in a["system"][-1] and all("cache_control" not in t for t in a["tools"])


def test_without_a_system_prompt_the_default_breakpoint_moves_from_the_last_tool_to_the_scope():
    sent = params(adapter(), "u_aaaa", system=None)
    assert all("cache_control" not in t for t in sent["tools"])
    assert sent["system"][0]["cache_control"] == {"type": "ephemeral"} and "u_aaaa" in sent["system"][0]["text"]


@pytest.mark.parametrize("ttl", ["5m", "1h"])
def test_a_clients_breakpoint_on_a_tool_moves_to_the_scope_with_its_lifetime(ttl):
    tool = {**TOOL, "cache_control": {"type": "ephemeral", "ttl": ttl}}
    sent = params(adapter(), "u_aaaa", tool=tool)
    assert all("cache_control" not in t for t in sent["tools"])
    assert sent["system"][0]["cache_control"] == {"type": "ephemeral", "ttl": ttl}


def test_a_call_with_no_tenant_is_sent_as_before():
    # The gateway's own calls (the classifier, shadow traffic) carry no upstream ID.
    assert prefix(params(adapter(), None)) == prefix(params(adapter(per_tenant=False), None))


@pytest.mark.parametrize("mode, chosen", [("keys", None), ("open", True)])
def test_the_choice_reaches_the_registered_claude_adapters(monkeypatch, tmp_path, mode, chosen):
    for name, value in {"anthropic_api_key": "sk-ant-test-wiring", "anthropic_cache_per_tenant": chosen,
                        "auth_mode": mode, "tenant_id_secret": "a-secret-of-this-test-0123456789", "budget_enabled": False, "ledger_redis_skip_config_check": True,
                        "key_store_path": str(tmp_path / "keys.json"),
                        "gateway_host": "127.0.0.1", "health_check_interval_s": 3600.0}.items():
        monkeypatch.setattr(settings, name, value)
    from app.main import app
    with TestClient(app, base_url="http://127.0.0.1"):
        providers = {p.provider_id: p for p in app.state.registry.get_all()}
    assert providers["anthropic"].adapter._cache_per_tenant is True
