"""An MCP grant is stored next to a plan's or a key's "limits", never in them (SK18-1).

720cead (and every version before it) refuses a stored limit it does not
know. With the grant inside "limits", one plan setting mcp_tools made a
720cead instance read the whole key file as malformed: every key of every
tenant was a 503 there (probe: probes/skeptic/p1_rollback_*.py). On
Postgres that tenant's keys raised outside the store's error handling, a 500.
So a fleet part-way through the upgrade, or a rollback, broke on the first
grant. A 720cead reader looks at the "limits" it knows and ignores a field
or a column next to them, which is where the grant goes now.
"""
import json

import pytest

from app.auth.keys import Limits
from app.auth.registry import KeyRegistry
from app.auth.store import JsonFileKeyStore, PostgresKeyStore
from tests.postgres_server import migrated

# The limit names 720cead's Limits.from_dict accepts; anything else it refuses.
LIMITS_720CEAD = {"requests_per_minute", "daily_tokens", "monthly_tokens", "daily_usd", "monthly_usd",
                  "max_in_flight", "rate_limit_on_outage", "quota_on_outage"}


async def grant_and_narrow(registry: KeyRegistry) -> str:
    """acme's plan grants crm_*, its key narrows that to crm_lookup; globex's key has no grant of its own."""
    await registry.issue("globex", "agent")
    _, record = await registry.issue("acme", "agent", limits=Limits(daily_usd=5.0, mcp_tools=("crm_lookup",)))
    await registry.set_tenant_limits("acme", Limits(monthly_usd=100.0, mcp_tools=("crm_*",)))
    await registry.set_tenant_limits("globex", Limits(monthly_usd=50.0, mcp_tools=()))  # granted nothing
    return record.key_id


async def assert_grants_read_back(registry: KeyRegistry, key_id: str) -> None:
    assert (await registry.tenant_policy("acme")).limits == Limits(monthly_usd=100.0, mcp_tools=("crm_*",))
    assert (await registry.tenant_policy("globex")).limits.mcp_tools == ()  # empty is not "unset"
    key = next(k for k in await registry.keys("acme") if k.key_id == key_id)
    assert key.limits == Limits(daily_usd=5.0, mcp_tools=("crm_lookup",))
    assert (await registry.keys("globex"))[0].limits.mcp_tools is None


@pytest.mark.asyncio
async def test_the_key_file_keeps_grants_beside_limits_that_720cead_can_read(tmp_path):
    path = tmp_path / "keys.json"
    key_id = await grant_and_narrow(KeyRegistry(JsonFileKeyStore(path)))

    data = json.loads(path.read_text())
    for entry in data["keys"] + data["tenants"]:
        assert set(entry["limits"]) <= LIMITS_720CEAD, entry
    assert {t["tenant"]: t.get("mcp_tools") for t in data["tenants"]} == {"acme": ["crm_*"], "globex": []}
    assert {k["tenant"]: k.get("mcp_tools") for k in data["keys"]} == {"acme": ["crm_lookup"], "globex": None}

    await assert_grants_read_back(KeyRegistry(JsonFileKeyStore(path)), key_id)  # a fresh reader of the file


@pytest.mark.asyncio
async def test_the_key_file_keeps_what_a_plan_may_store_beside_its_limits_and_only_when_set(tmp_path):
    path = tmp_path / "keys.json"
    registry = KeyRegistry(JsonFileKeyStore(path))
    await registry.set_tenant_limits("acme", Limits(monthly_usd=100.0, rag_storage_bytes=5000))
    await registry.set_tenant_limits("globex", Limits(monthly_usd=50.0))
    stored = {entry["tenant"]: entry for entry in json.loads(path.read_text())["tenants"]}
    assert stored["acme"]["rag_storage_bytes"] == 5000 and "rag_storage_bytes" not in stored["globex"]
    assert all(set(entry["limits"]) <= LIMITS_720CEAD for entry in stored.values())
    reread = KeyRegistry(JsonFileKeyStore(path))
    assert (await reread.tenant_policy("acme")).limits == Limits(monthly_usd=100.0, rag_storage_bytes=5000)
    assert (await reread.tenant_policy("globex")).limits == Limits(monthly_usd=50.0)


@pytest.mark.asyncio
async def test_a_rotated_key_keeps_its_narrowed_grant(tmp_path):
    registry = KeyRegistry(JsonFileKeyStore(tmp_path / "keys.json"))
    _, record = await registry.issue("acme", "agent", limits=Limits(mcp_tools=("crm_lookup",)))
    _, replacement, _ = await registry.rotate(record.key_id, 60)
    stored = json.loads((tmp_path / "keys.json").read_text())["keys"]
    assert [(set(k["limits"]) <= LIMITS_720CEAD, k.get("mcp_tools")) for k in stored] == [(True, ["crm_lookup"])] * 2
    reread = KeyRegistry(JsonFileKeyStore(tmp_path / "keys.json"))
    assert next(k for k in await reread.keys("acme") if k.key_id == replacement.key_id).limits.mcp_tools == (
        "crm_lookup",)


@pytest.mark.asyncio
async def test_postgres_keeps_grants_in_columns_beside_limits_that_720cead_can_read(fresh_dsn):
    db = await migrated(fresh_dsn)
    try:
        key_id = await grant_and_narrow(KeyRegistry(PostgresKeyStore(db)))
        pool = await db.get_pool()
        async with pool.acquire() as conn:
            stored = [json.loads(row["limits"]) if isinstance(row["limits"], str) else dict(row["limits"])
                      for row in await conn.fetch("SELECT limits FROM api_keys UNION ALL SELECT limits FROM tenant_limits")]
            plans = {row["tenant"]: row["mcp_tools"]
                     for row in await conn.fetch("SELECT tenant, mcp_tools FROM tenant_limits")}
        assert stored and all(set(limits) <= LIMITS_720CEAD for limits in stored), stored
        assert plans == {"acme": ["crm_*"], "globex": []}

        await assert_grants_read_back(KeyRegistry(PostgresKeyStore(db)), key_id)
    finally:
        await db.close()
