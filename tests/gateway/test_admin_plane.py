"""The admin plane (SEC-G9): provisioning tokens, the read-only admin, key expiry, scopes and rotation, the audit log.

Through the real app in keys mode, over the JSON key store. The Postgres
store's transactions are checked on a real server in
tests/auth/test_postgres_store_server.py.
"""
from datetime import datetime, timedelta, timezone

import pytest

from app.auth.authenticator import Authenticator, FailedAuthThrottle
from app.auth.keys import PROVISIONING_SCOPES, Limits
from app.auth.registry import KeyRegistry
from app.core.config import settings
from app.rag.rag_service import RAGService
from app.rag.retriever import HybridRetriever
from app.rag.store import VectorStore
from tests.gateway.app_harness import ADMIN_TOKEN, READONLY_ADMIN_TOKEN
from tests.gateway.test_route_access import FakeEmbedder, FakeMCPGateway

START = datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)
PLAN = Limits(monthly_usd=40.0)


class Clock:
    """Wall time the test moves: key expiry and rotation deadlines read it."""

    def __init__(self, now: datetime = START):
        self.now = now

    def __call__(self) -> datetime:
        return self.now

    def advance(self, **delta) -> None:
        self.now += timedelta(**delta)


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def plane(harness, clock):
    """Keys mode with the admin, the read-only admin and a registry on the test's clock."""
    harness.sonnet()
    harness.keys = KeyRegistry(harness.keys.store, clock=clock)
    harness.set_state(key_registry=harness.keys)
    harness.set_state(auth=Authenticator(mode="keys", registry=harness.keys, admin_token=ADMIN_TOKEN,
                                         readonly_admin_token=READONLY_ADMIN_TOKEN, now=clock,
                                         throttle=FailedAuthThrottle(limit=1_000)))
    return harness


async def call(harness, method, path, token, json=None):
    return await harness.request(method, path, key=token, json=json)


async def provisioning_token(harness, prefix="dos-", scopes=PROVISIONING_SCOPES, **fields) -> str:
    r = await call(harness, "POST", "/v1/admin/provisioning-tokens", ADMIN_TOKEN,
                   {"name": "distribution-os", "tenant_prefix": prefix, "scopes": list(scopes), **fields})
    assert r.status_code == 201, r.text
    return r.json()["key"]


def error(r) -> tuple[int, str]:
    return r.status_code, r.json()["error"]["code"]


# -- provisioning tokens --------------------------------------------------------


@pytest.mark.asyncio
async def test_a_provisioning_token_creates_tenants_and_keys_within_its_prefix(plane):
    token = await provisioning_token(plane)
    assert token.startswith("irp_") and token not in (plane.tmp_path / "keys.json").read_text()
    created = await call(plane, "POST", "/v1/admin/tenants", token, {"tenant": "dos-acme"})
    assert created.status_code == 201, created.text
    again = await call(plane, "POST", "/v1/admin/tenants", token, {"tenant": "dos-acme"})
    assert error(again) == (409, "tenant_exists")
    issued = await call(plane, "POST", "/v1/admin/keys", token, {"tenant": "dos-acme", "name": "workspace"})
    assert issued.status_code == 201, issued.text
    assert (await plane.chat(issued.json()["key"])).status_code == 200  # the workspace's key serves it


@pytest.mark.asyncio
async def test_a_provisioning_token_never_changes_caps_or_reaches_other_tenants(plane):
    token = await provisioning_token(plane)
    victim = await plane.issue("video-studio")
    _, victim_record = await plane.keys.issue("video-studio", "prod")
    refused = {
        "set caps": await call(plane, "PUT", "/v1/admin/tenants/dos-acme", token, {"limits": {"monthly_usd": 1e6}}),
        "delete a tenant": await call(plane, "DELETE", "/v1/admin/tenants/dos-acme", token),
        "a key for another product's tenant": await call(plane, "POST", "/v1/admin/keys", token,
                                                          {"tenant": "video-studio", "name": "minted"}),
        "a tenant outside its prefix": await call(plane, "POST", "/v1/admin/tenants", token, {"tenant": "acme"}),
        "another tenant's plan": await call(plane, "GET", "/v1/admin/tenants/video-studio", token),
        "issue another provisioning token": await call(plane, "POST", "/v1/admin/provisioning-tokens", token, {
            "name": "x", "tenant_prefix": "a", "scopes": ["read"]}),
        "read the audit log": await call(plane, "GET", "/v1/admin/audit", token),
        "chat": await plane.chat(token),
        "RAG documents": await call(plane, "POST", "/v1/rag/query", token, {"query": "q"}),
        "usage": await call(plane, "GET", "/v1/usage?tenant=video-studio", token),
    }
    for what, r in refused.items():
        assert r.status_code == 403, (what, r.status_code, r.text)
    revoke = await call(plane, "POST", f"/v1/admin/keys/{victim_record.key_id}/revoke", token)
    assert error(revoke) == (404, "key_not_found")  # as if the key did not exist
    listed = (await call(plane, "GET", "/v1/admin/keys", token)).json()["keys"]
    assert listed == [] and (await plane.chat(victim)).status_code == 200


@pytest.mark.asyncio
async def test_a_provisioning_token_does_only_what_its_scopes_say(plane):
    token = await provisioning_token(plane, scopes=["read"])
    r = await call(plane, "POST", "/v1/admin/keys", token, {"tenant": "dos-acme", "name": "x"})
    assert error(r) == (403, "insufficient_scope")
    assert (await call(plane, "GET", "/v1/admin/tenants", token)).status_code == 200


@pytest.mark.asyncio
async def test_a_revoked_or_expired_provisioning_token_is_refused(plane, clock):
    token = await provisioning_token(plane, expires_at=(START + timedelta(hours=1)).isoformat())
    assert (await call(plane, "GET", "/v1/admin/keys", token)).status_code == 200
    clock.advance(hours=1)
    assert error(await call(plane, "GET", "/v1/admin/keys", token)) == (401, "invalid_api_key")

    second = await provisioning_token(plane)
    token_id = (await call(plane, "GET", "/v1/admin/provisioning-tokens", ADMIN_TOKEN)).json()[
        "provisioning_tokens"][-1]["token_id"]
    assert (await call(plane, "GET", "/v1/admin/keys", second)).status_code == 200  # cached now
    revoked = await call(plane, "POST", f"/v1/admin/provisioning-tokens/{token_id}/revoke", ADMIN_TOKEN)
    assert revoked.status_code == 200 and revoked.json()["revoked_at"]
    assert error(await call(plane, "GET", "/v1/admin/keys", second)) == (401, "invalid_api_key")


# -- the read-only admin --------------------------------------------------------


@pytest.mark.asyncio
async def test_without_the_admin_token_no_operator_token_reaches_an_admin_surface(plane, clock):
    # The read-only token read every /v1/admin route while /v1/experiments answered admin_disabled and
    # startup logged that the admin surfaces refuse every request. A provisioning token made before the
    # admin token was unset is held to the same rule.
    provisioner, _ = await plane.keys.issue_provisioning_token("distribution-os", "dos-", list(PROVISIONING_SCOPES))
    plane.set_state(auth=Authenticator(mode="keys", registry=plane.keys, readonly_admin_token=READONLY_ADMIN_TOKEN,
                                       now=clock, throttle=FailedAuthThrottle(limit=1_000)))
    for token in (READONLY_ADMIN_TOKEN, provisioner):
        for path in ("/v1/admin/keys", "/v1/admin/audit", "/v1/admin/tenants"):
            assert error(await call(plane, "GET", path, token)) == (403, "admin_disabled"), (token[:4], path)
    assert error(await call(plane, "GET", "/v1/experiments/stats", READONLY_ADMIN_TOKEN)) == (403, "admin_disabled")
    created = await call(plane, "POST", "/v1/admin/tenants", provisioner, {"tenant": "dos-a"})
    assert error(created) == (403, "admin_disabled")


@pytest.mark.asyncio
async def test_the_read_only_admin_reads_everything_and_changes_nothing(plane):
    await plane.keys.set_tenant_limits("acme", PLAN)
    for path in ("/v1/admin/keys", "/v1/admin/tenants", "/v1/admin/tenants/acme", "/v1/admin/audit",
                 "/v1/admin/provisioning-tokens", "/v1/experiments/stats"):
        r = await call(plane, "GET", path, READONLY_ADMIN_TOKEN)
        assert r.status_code == 200, (path, r.text)
    for method, path, body in (("POST", "/v1/admin/keys", {"tenant": "acme", "name": "x"}),
                               ("PUT", "/v1/admin/tenants/acme", {"limits": {}}),
                               ("DELETE", "/v1/admin/tenants/acme", None),
                               ("POST", "/v1/chat/completions", {"model": "m", "messages": []})):
        r = await call(plane, method, path, READONLY_ADMIN_TOKEN, body)
        assert error(r) == (403, "insufficient_scope"), (method, path, r.text)
    assert (await plane.keys.tenant_policy("acme")).limits == PLAN


# -- key expiry and scopes ------------------------------------------------------


@pytest.mark.asyncio
async def test_a_key_stops_working_when_it_expires_even_while_its_lookup_is_cached(plane, clock):
    r = await call(plane, "POST", "/v1/admin/keys", ADMIN_TOKEN, {
        "tenant": "acme", "name": "trial", "expires_at": (START + timedelta(days=7)).isoformat()})
    assert r.status_code == 201 and r.json()["expires_at"] == (START + timedelta(days=7)).isoformat()
    key = r.json()["key"]
    assert (await plane.chat(key)).status_code == 200
    clock.advance(days=7)  # the lookup is still in the 30 s cache
    expired = await plane.chat(key)
    assert error(expired) == (401, "invalid_api_key") and "expired" in expired.json()["error"]["message"]


@pytest.mark.asyncio
async def test_a_key_with_scopes_is_refused_on_the_routes_outside_them(plane):
    store = VectorStore()
    plane.set_state(rag_embedding=FakeEmbedder(), rag_service=RAGService(store, HybridRetriever(store,
                                                                                                FakeEmbedder())))
    chat_only, _ = await plane.keys.issue("acme", "chat", scopes=["chat"])
    assert (await plane.chat(chat_only)).status_code == 200
    for path, body in (("/v1/embeddings", {"input": "x"}), ("/v1/rag/query", {"query": "x"}),
                       ("/v1/rag/upsert", {"documents": [{"id": "d", "content": "x"}]})):
        r = await call(plane, "POST", path, chat_only, body)
        assert error(r) == (403, "insufficient_scope"), (path, r.text)
    # Retrieval reads the tenant's documents, so a chat that asks for it needs "rag" too.
    assert error(await plane.chat(chat_only, namespace="faq")) == (403, "insufficient_scope")

    rag_only, _ = await plane.keys.issue("acme", "rag", scopes=["rag"])
    assert error(await plane.chat(rag_only)) == (403, "insufficient_scope")
    assert (await call(plane, "POST", "/v1/rag/query", rag_only, {"query": "x"})).status_code == 200
    plane.set_state(mcp_gateway=FakeMCPGateway())
    mcp = await call(plane, "POST", "/v1/mcp/tools/search/invoke", rag_only, {"payload": {}})
    assert error(mcp) == (403, "insufficient_scope")
    await plane.keys.set_tenant_limits("acme", Limits(mcp_tools=("*",)))  # MCP tools are granted by the plan
    every, _ = await plane.keys.issue("acme", "all")  # no scopes: every route, as before scopes existed
    assert (await call(plane, "POST", "/v1/embeddings", every, {"input": "x"})).status_code == 200
    assert (await call(plane, "POST", "/v1/mcp/tools/search/invoke", every, {"payload": {}})).status_code == 200


@pytest.mark.asyncio
async def test_a_keys_model_allowlist_holds_on_embeddings_too(plane):
    # It held on chat only: a key allowed claude-* alone could spend on any
    # embedding model. Since package 16 the configured model always passes
    # (every key embedded with it before the model was read, and RAG still
    # does); a key that must not embed at all leaves out the "embeddings" scope.
    plane.set_state(rag_embedding=FakeEmbedder())
    claude_only, _ = await plane.keys.issue("acme", "claude", allowed_models=["claude-*"])
    costlier = {"input": "x", "model": "text-embedding-3-large"}
    r = await call(plane, "POST", "/v1/embeddings", claude_only, costlier)
    assert error(r) == (403, "model_not_allowed") and "text-embedding-3-large" in r.json()["error"]["message"]
    assert (await call(plane, "POST", "/v1/embeddings", claude_only, {"input": "x"})).status_code == 200
    allowed, _ = await plane.keys.issue("acme", "embedder", allowed_models=["claude-*", "text-embedding-3-large"])
    assert (await call(plane, "POST", "/v1/embeddings", allowed, costlier)).status_code == 200
    chat_only, _ = await plane.keys.issue("acme", "chat-only", scopes=["chat"], allowed_models=["claude-*"])
    assert error(await call(plane, "POST", "/v1/embeddings", chat_only, {"input": "x"}))[0] == 403


# -- rotation -------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_rotated_key_keeps_working_for_the_grace_period_then_stops(plane, clock):
    old_key, old = await plane.keys.issue("acme", "prod", scopes=["chat"])
    assert (await plane.chat(old_key)).status_code == 200
    r = await call(plane, "POST", f"/v1/admin/keys/{old.key_id}/rotate", ADMIN_TOKEN)
    assert r.status_code == 201, r.text
    body = r.json()
    grace_ends = START + timedelta(seconds=settings.key_rotation_grace_s)
    assert body["replaces"]["key_id"] == old.key_id and body["replaces"]["expires_at"] == grace_ends.isoformat()
    assert (body["tenant"], body["name"], body["scopes"]) == ("acme", "prod", ["chat"])
    new_key = body["key"]
    assert (await plane.chat(new_key)).status_code == 200 and (await plane.chat(old_key)).status_code == 200
    clock.advance(seconds=settings.key_rotation_grace_s)
    assert error(await plane.chat(old_key)) == (401, "invalid_api_key")
    assert (await plane.chat(new_key)).status_code == 200


@pytest.mark.asyncio
async def test_a_rotation_can_end_the_old_key_at_once_but_not_extend_it(plane):
    old_key, old = await plane.keys.issue("acme", "leaked")
    now = await call(plane, "POST", f"/v1/admin/keys/{old.key_id}/rotate", ADMIN_TOKEN, {"grace_s": 0})
    assert now.status_code == 201 and error(await plane.chat(old_key)) == (401, "invalid_api_key")
    _, other = await plane.keys.issue("acme", "other")
    longer = await call(plane, "POST", f"/v1/admin/keys/{other.key_id}/rotate", ADMIN_TOKEN,
                        {"grace_s": settings.key_rotation_grace_s + 1})
    assert error(longer) == (400, "invalid_value")
    again = await call(plane, "POST", f"/v1/admin/keys/{old.key_id}/rotate", ADMIN_TOKEN)
    assert error(again) == (409, "key_not_active")
    missing = await call(plane, "POST", "/v1/admin/keys/key_nope/rotate", ADMIN_TOKEN)
    assert error(missing) == (404, "key_not_found")


@pytest.mark.asyncio
async def test_a_provisioning_token_rotates_only_its_own_tenants_keys(plane):
    token = await provisioning_token(plane)
    _, mine = await plane.keys.issue("dos-acme", "prod")
    _, theirs = await plane.keys.issue("video-studio", "prod")
    assert (await call(plane, "POST", f"/v1/admin/keys/{mine.key_id}/rotate", token)).status_code == 201
    r = await call(plane, "POST", f"/v1/admin/keys/{theirs.key_id}/rotate", token)
    assert error(r) == (404, "key_not_found")


# -- the audit log --------------------------------------------------------------


@pytest.mark.asyncio
async def test_every_admin_change_is_in_the_audit_log_with_who_and_the_request_id(plane):
    token = await provisioning_token(plane)
    steps = [
        ("POST", "/v1/admin/tenants", token, {"tenant": "dos-acme"}),
        ("POST", "/v1/admin/keys", token, {"tenant": "dos-acme", "name": "w"}),
        ("PUT", "/v1/admin/tenants/dos-acme", ADMIN_TOKEN, {"limits": {"monthly_usd": 5}}),
    ]
    request_ids, secrets = [], [token]
    for method, path, who, body in steps:
        r = await call(plane, method, path, who, body)
        assert r.status_code in (200, 201), r.text
        request_ids.append(r.headers["x-request-id"])
        secrets.append(r.json().get("key"))
    key_id = (await call(plane, "GET", "/v1/admin/keys?tenant=dos-acme", ADMIN_TOKEN)).json()["keys"][0]["key_id"]
    rotated = await call(plane, "POST", f"/v1/admin/keys/{key_id}/rotate", token)
    secrets.append(rotated.json()["key"])
    await call(plane, "POST", f"/v1/admin/keys/{rotated.json()['key_id']}/revoke", token)

    entries = (await call(plane, "GET", "/v1/admin/audit?tenant=dos-acme", ADMIN_TOKEN)).json()["entries"]
    assert [e["action"] for e in entries] == ["key.revoke", "key.rotate", "tenant.set_limits", "key.issue",
                                              "tenant.create"]  # newest first
    token_id = (await call(plane, "GET", "/v1/admin/provisioning-tokens", ADMIN_TOKEN)).json()[
        "provisioning_tokens"][0]["token_id"]
    assert [e["actor"] for e in entries] == [f"provisioner:{token_id}"] * 2 + ["admin"] + [
        f"provisioner:{token_id}"] * 2
    assert [e["request_id"] for e in entries[2:]] == request_ids[::-1]
    assert entries[2]["detail"] == {"limits": {"monthly_usd": 5.0}}
    everything = (await call(plane, "GET", "/v1/admin/audit", ADMIN_TOKEN)).json()["entries"]
    assert everything[-1]["action"] == "provisioning_token.issue"
    stored = (plane.tmp_path / "keys.json").read_text()
    assert not [secret for secret in secrets if secret and (secret in stored or secret in str(everything))]


@pytest.mark.asyncio
async def test_the_audit_log_read_is_bounded(plane):
    assert error(await call(plane, "GET", "/v1/admin/audit?limit=0", ADMIN_TOKEN)) == (400, "invalid_value")
    assert error(await call(plane, "GET", "/v1/admin/audit?limit=1001", ADMIN_TOKEN)) == (400, "invalid_value")
    for i in range(3):
        await plane.keys.issue("acme", f"k{i}")
    assert len((await call(plane, "GET", "/v1/admin/audit?limit=2", ADMIN_TOKEN)).json()["entries"]) == 2
