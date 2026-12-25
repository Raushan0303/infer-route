"""The production key store (INFERROUTE_KEY_STORE=postgres) against a real Postgres, migrated by the gateway.

tests/auth/test_postgres_store.py checks the SQL the store sends to a fake
pool; this runs it, so a column the migration names differently, a JSONB
codec gap or a revoke that does not stick fails here. Skipped without
INFERROUTE_TEST_POSTGRES_DSN (tests/postgres_server.py).
"""
import pytest

from app.auth.keys import Limits, hash_api_key
from app.auth.registry import KeyRegistry
from app.auth.store import PostgresKeyStore
from tests.postgres_server import migrated


@pytest.mark.asyncio
async def test_a_key_is_issued_verified_listed_and_revoked(fresh_dsn):
    db = await migrated(fresh_dsn)
    try:
        registry = KeyRegistry(PostgresKeyStore(db))
        limits = Limits(daily_usd=5.0, requests_per_minute=60)
        api_key, record = await registry.issue("acme", "ci", limits=limits, allowed_models=("claude-*",))
        _, other = await registry.issue("globex", "ci")

        found = await registry.verify(api_key)
        assert found is not None and (found.key_id, found.tenant, found.name) == (record.key_id, "acme", "ci")
        assert found.limits == limits and found.allowed_models == ("claude-*",)
        assert not found.is_revoked
        assert await registry.verify(api_key + "x") is None
        assert (await registry.lookup(hash_api_key(api_key))).key_id == record.key_id
        assert [k.key_id for k in await registry.keys("acme")] == [record.key_id]
        assert {k.key_id for k in await registry.keys()} == {record.key_id, other.key_id}

        revoked = await registry.revoke(record.key_id)
        assert revoked.is_revoked
        first_revoked_at = revoked.revoked_at
        assert (await registry.verify(api_key)).is_revoked  # a revoked key still resolves, to be refused
        assert (await registry.revoke(record.key_id)).revoked_at == first_revoked_at  # the first time stands
        assert await registry.revoke("key_does_not_exist") is None
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_a_tenant_plan_is_stored_and_replaced(fresh_dsn):
    db = await migrated(fresh_dsn)
    try:
        registry = KeyRegistry(PostgresKeyStore(db))
        assert await registry.tenant_policy("acme") is None
        await registry.set_tenant_limits("acme", Limits(monthly_usd=100.0))
        await registry.set_tenant_limits("acme", Limits(monthly_usd=250.0, daily_tokens=1_000_000))
        await registry.set_tenant_limits("globex", Limits(daily_usd=1.0))

        policy = await registry.tenant_policy("acme")
        assert policy.limits == Limits(monthly_usd=250.0, daily_tokens=1_000_000)
        assert [p.tenant for p in await registry.tenants()] == ["acme", "globex"]
    finally:
        await db.close()
