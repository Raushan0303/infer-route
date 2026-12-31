"""The admin HTTP endpoints for keys and tenant plans."""
import json
import logging

import pytest

from app.auth.registry import KeyRegistry
from app.auth.store import KeyStoreError
from app.gateway.tenancy import tenant_id_for_name
from tests.gateway.app_harness import ADMIN_TOKEN


async def admin(harness, method, path, json=None):
    return await harness.request(method, path, key=ADMIN_TOKEN, json=json)


@pytest.mark.asyncio
async def test_issuing_a_key_shows_it_once_and_never_logs_it(harness, caplog):
    caplog.set_level(logging.INFO, logger="inferroute")
    harness.keys_mode()
    r = await admin(harness, "POST", "/v1/admin/keys", {
        "tenant": "acme", "name": "video-studio prod", "limits": {"monthly_usd": 50, "requests_per_minute": 120},
        "allowed_models": ["claude-*"]})
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["key"].startswith("ir_") and body["tenant_id"] == tenant_id_for_name("acme")
    assert body["limits"] == {"requests_per_minute": 120, "monthly_usd": 50.0}
    assert "key_hash" not in body and "not kept" in body["note"]
    assert body["key"] not in caplog.text and body["key_id"] in caplog.text
    listed = (await admin(harness, "GET", "/v1/admin/keys")).json()["keys"]
    assert [k["key_id"] for k in listed] == [body["key_id"]] and body["key"] not in str(listed)


@pytest.mark.asyncio
@pytest.mark.parametrize("payload,code,param", [
    ({"tenant": "acme", "name": "x", "duration": "30d"}, "unsupported_parameter", "duration"),
    ({"tenant": "acme", "name": "x", "scopes": ["all"]}, "invalid_value", None),
    ({"tenant": "acme", "name": "x", "scopes": []}, "invalid_value", None),
    ({"tenant": "acme", "name": "x", "expires_at": "2020-01-01T00:00:00+00:00"}, "invalid_value", None),
    ({"tenant": "acme", "name": "x", "expires_at": "2099-01-01T00:00:00"}, "invalid_value", None),
    ({"tenant": "Not A Name", "name": "x"}, "invalid_value", None),
    ({"name": "x"}, "invalid_value", None),
    ({"tenant": "acme", "name": "x", "limits": {"monthly_usd": -1}}, "invalid_value", "limits"),
    ({"tenant": "acme", "name": "x", "limits": "lots"}, "invalid_value", "limits"),
])
async def test_bad_key_requests_are_400s(harness, payload, code, param):
    harness.keys_mode()
    r = await admin(harness, "POST", "/v1/admin/keys", payload)
    assert r.status_code == 400, r.text
    assert (r.json()["error"]["code"], r.json()["error"]["param"]) == (code, param)


@pytest.mark.asyncio
async def test_revoked_keys_are_listed_only_when_asked(harness):
    harness.keys_mode()
    _, keep = await harness.keys.issue("acme", "keep")
    _, gone = await harness.keys.issue("acme", "gone")
    assert (await admin(harness, "POST", f"/v1/admin/keys/{gone.key_id}/revoke")).json()["revoked_at"]
    active = (await admin(harness, "GET", "/v1/admin/keys?tenant=acme")).json()["keys"]
    every = (await admin(harness, "GET", "/v1/admin/keys?tenant=acme&include_revoked=true")).json()["keys"]
    assert [k["key_id"] for k in active] == [keep.key_id]
    assert {k["key_id"] for k in every} == {keep.key_id, gone.key_id}
    missing = await admin(harness, "POST", "/v1/admin/keys/key_nope/revoke")
    assert missing.status_code == 404 and missing.json()["error"]["code"] == "key_not_found"


@pytest.mark.asyncio
async def test_tenant_plans_and_their_effective_limits(harness, monkeypatch):
    from app.core.config import settings
    monkeypatch.setattr(settings, "budget_default_daily_usd", 2.0)
    harness.keys_mode()
    r = await admin(harness, "PUT", "/v1/admin/tenants/acme", {"limits": {"monthly_usd": 40}})
    assert r.status_code == 200, r.text
    view = (await admin(harness, "GET", "/v1/admin/tenants/acme")).json()
    assert view["limits"] == {"monthly_usd": 40.0}
    assert view["effective_limits"]["monthly_usd"] == 40.0 and view["effective_limits"]["daily_usd"] == 2.0
    assert view["tenant_id"] == tenant_id_for_name("acme")
    assert [t["tenant"] for t in (await admin(harness, "GET", "/v1/admin/tenants")).json()["tenants"]] == ["acme"]
    unknown = (await admin(harness, "GET", "/v1/admin/tenants/nobody")).json()
    assert unknown["limits"] == {} and unknown["updated_at"] is None
    bad = await admin(harness, "PUT", "/v1/admin/tenants/acme", {"limits": {}, "plan": "gold"})
    assert bad.status_code == 400 and bad.json()["error"]["param"] == "plan"


class DownStore:
    async def add_key(self, record, audit):
        raise KeyStoreError("disk full")

    async def list_keys(self, tenant=None):
        raise KeyStoreError("disk full")

    async def find_by_hash(self, key_hash):
        raise KeyStoreError("disk full")


@pytest.mark.asyncio
async def test_a_down_registry_is_a_503(harness):
    harness.keys_mode()
    harness.set_state(key_registry=KeyRegistry(DownStore()))
    r = await admin(harness, "POST", "/v1/admin/keys", {"tenant": "acme", "name": "x"})
    assert r.status_code == 503 and r.json()["error"]["code"] == "key_registry_unavailable"
    assert (await admin(harness, "GET", "/v1/admin/keys")).status_code == 503


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [b'{"tenant": "acme", "name": "bad\\ud800"}', b'{"tenant": "acme", "name": "nul\\u0000"}',
                                  b'{"tenant": "acme", "name": ' + b"1" * 5000 + b"}"])
async def test_a_name_no_store_or_reply_can_hold_is_a_400_and_no_key_is_made(harness, body):
    # Each was a 500 (the reply failed to encode, or the parser's digit limit), the first after its key was
    # stored, so a client's retry made another; the NUL a 503 with the Postgres store.
    harness.keys_mode()
    r = await harness.request("POST", "/v1/admin/keys", key=ADMIN_TOKEN, content=body,
                              headers={"Content-Type": "application/json"})
    assert r.status_code == 400, r.text
    assert await harness.keys.keys() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [
    b'{"tenant": "acme", "name": "ok", "allowed_models": ["claude-\\ud800"]}',
    b'{"tenant": "acme", "name": "ok", "allowed_models": ["claude-\\u0000"]}',
    b'{"tenant": "acme", "name": "ok", "scopes": ["\\udfff"]}',
    b'{"tenant": "acme", "name": "ok", "\\ud800": 1}',
    b'{"tenant": "acme", "name": "ok", "limits": {"\\ud800": 1}}',
], ids=["allowed_models", "allowed_models NUL", "scopes", "field name", "limits field name"])
async def test_text_no_store_or_reply_can_hold_is_a_400_in_any_field_and_the_listings_still_answer(harness, body):
    # Each surrogate was a 500. The allowed_models one stored its key first, and from then on GET /v1/admin/keys
    # and GET /v1/admin/audit were a 500 for every caller: the stored text could not be sent back. The NUL was
    # stored by the JSON store and refused by Postgres (a 503 for the caller's mistake).
    harness.keys_mode()
    r = await harness.request("POST", "/v1/admin/keys", key=ADMIN_TOKEN, content=body,
                              headers={"Content-Type": "application/json"})
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_value", r.text
    assert await harness.keys.keys() == []
    for path in ("/v1/admin/keys", "/v1/admin/audit"):
        assert (await admin(harness, "GET", path)).status_code == 200


_CONFIG = {"config_id": "c", "name": "n", "targets": [{"provider": "groq", "model": "llama-3.3-70b-versatile"}]}
_REPLICA = {"replica_id": "r", "endpoint": "http://127.0.0.1:1/mcp"}


@pytest.mark.asyncio
@pytest.mark.parametrize("method, path, body, param", [
    ("POST", "/v1/admin/keys/a%00/revoke", None, "key_id"),
    ("POST", "/v1/admin/keys/a%00/rotate", None, "key_id"),
    ("POST", "/v1/admin/provisioning-tokens/a%00/revoke", None, "token_id"),
    ("GET", "/v1/admin/usage/export?period=2026-11&tenant_id=a%00", None, "tenant_id"),
    ("GET", "/v1/usage?tenant_id=a%00", None, "tenant_id"),
    ("GET", "/v1/usage?tenant=a%00", None, "tenant"),
    ("GET", "/v1/feedback/stats?tenant_id=a%00", None, "tenant_id"),
    ("GET", "/v1/routing/configs?tenant_id=a%00", None, "tenant_id"),
    ("DELETE", "/v1/routing/configs/c?tenant_id=a%00", None, "tenant_id"),
    ("DELETE", "/v1/routing/configs/a%00?tenant=acme", None, "config_id"),
    ("POST", "/v1/routing/configs", {**_CONFIG, "tenant_id": "a\0"}, "tenant_id"),
    ("POST", "/v1/routing/configs", {**_CONFIG, "tenant_id": "a\ud800"}, "tenant_id"),
    ("POST", "/v1/routing/configs", {**_CONFIG, "tenant_id": 7}, "tenant_id"),
    ("POST", "/v1/routing/configs", {**_CONFIG, "tenant": "a\ud800"}, "tenant"),
    ("POST", "/v1/routing/configs", {**_CONFIG, "tenant": ["acme"]}, "tenant"),
    ("POST", "/v1/mcp/tools/a%00/register", _REPLICA, "tool_name"),
    ("DELETE", "/v1/mcp/replicas/a%00", None, "replica_id"),
    ("DELETE", "/v1/mcp/replicas/r?tool=a%00", None, "tool"),
])
async def test_a_name_postgres_cannot_keep_is_the_operator_s_mistake_and_no_outage(harness, method, path, body, param):
    """It was a 500, a 503 that said "unavailable", or a 200 for no tenant at all."""
    class Untouched:
        def __getattr__(self, name):
            raise AssertionError(f"it asked for {name}")

    harness.keys_mode()
    harness.set_state(config_registry=Untouched(), mcp_registry=Untouched(), feedback_store=Untouched())
    r = await harness.request(method, path, key=ADMIN_TOKEN, headers={"Content-Type": "application/json"},
                              content=json.dumps(body).encode() if body is not None else None)
    error = r.json()["error"]
    assert (r.status_code, error["code"], error["param"]) == (400, "invalid_value", param), r.text
