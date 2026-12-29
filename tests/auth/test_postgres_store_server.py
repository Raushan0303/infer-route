"""The production key store (INFERROUTE_KEY_STORE=postgres) against a real Postgres, migrated by the gateway.

tests/auth/test_postgres_store.py checks the SQL the store sends to a fake
pool; this runs it, so a column the migration names differently, a JSONB
codec gap or a revoke that does not stick fails here. Skipped without
INFERROUTE_TEST_POSTGRES_DSN (tests/postgres_server.py).
"""
import asyncio
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

from app.auth.keys import Limits, hash_api_key
from app.auth.registry import KeyNotActive, KeyRegistry
from app.auth.audit import Actor
from app.auth.store import _TENANT_LOCK_CLASS, JsonFileKeyStore, KeyStoreError, PostgresKeyStore, TenantDeleted
from app.auth.tenant_data import delete_tenant_rows
from app.gateway.tenancy import tenant_id_for_name
from app.gateway.tenant_deletion import delete_tenant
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
async def test_the_keys_that_exist_are_read_newest_first_without_the_revoked(fresh_dsn):
    db = await migrated(fresh_dsn)
    try:
        registry = KeyRegistry(PostgresKeyStore(db))
        hashes = []
        for name in ("first", "second", "third"):
            _, record = await registry.issue("acme", name)
            hashes.append(record.key_hash)
        await registry.revoke(record.key_id)
        assert await registry.known_key_hashes(10) == [hashes[1], hashes[0]]
        assert await registry.known_key_hashes(1) == [hashes[1]]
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


# --- the admin plane (package 17) ----------------------------------------------

START = datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)


@pytest.mark.asyncio
async def test_expiry_scopes_rotation_and_provisioning_tokens_round_trip(fresh_dsn):
    db = await migrated(fresh_dsn)
    try:
        registry = KeyRegistry(PostgresKeyStore(db), clock=lambda: START)
        expires = START + timedelta(days=30)
        api_key, record = await registry.issue("acme", "ci", expires_at=expires.isoformat(), scopes=["rag", "chat"])
        found = await registry.verify(api_key)
        assert (found.expires_at, found.scopes) == (expires, ("chat", "rag"))
        assert (await registry.find_key(record.key_id)).key_id == record.key_id

        new_key, new, old = await registry.rotate(record.key_id, 3600)
        assert old.expires_at == START + timedelta(hours=1)  # sooner than its own 30 days
        assert (await registry.verify(new_key)).scopes == ("chat", "rag") and new.tenant == "acme"
        await registry.revoke(new.key_id)
        with pytest.raises(KeyNotActive):
            await registry.rotate(new.key_id, 3600)

        token, issued = await registry.issue_provisioning_token("dos", "dos-", ["keys:create", "read"])
        looked_up = await registry.lookup_provisioning_token(hash_api_key(token))
        assert looked_up == issued and looked_up.scopes == ("keys:create", "read")
        assert (await registry.revoke_provisioning_token(issued.token_id)).revoked_at == START
        assert [t.token_id for t in await registry.provisioning_tokens()] == [issued.token_id]

        actions = [entry.action for entry in await registry.audit()]
        assert actions == ["provisioning_token.revoke", "provisioning_token.issue", "key.revoke", "key.rotate",
                           "key.issue"]
        assert [entry.tenant for entry in await registry.audit("acme")] == ["acme"] * 3
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_a_change_whose_audit_entry_cannot_be_written_is_not_made(fresh_dsn):
    db = await migrated(fresh_dsn)
    try:
        registry = KeyRegistry(PostgresKeyStore(db))
        _, kept = await registry.issue("acme", "kept")
        pool = await db.get_pool()
        async with pool.acquire() as conn:
            await conn.execute("ALTER TABLE audit_log RENAME TO audit_log_away")
        for change in (registry.issue("acme", "unaudited"), registry.revoke(kept.key_id),
                       registry.set_tenant_limits("acme", Limits(monthly_usd=1.0)),
                       registry.delete_tenant("acme", tenant_id_for_name("acme"))):
            with pytest.raises(KeyStoreError):
                await change
        assert [k.name for k in await registry.keys("acme")] == ["kept"]
        assert not (await registry.keys("acme"))[0].is_revoked and await registry.tenant_policy("acme") is None
    finally:
        await db.close()


async def _seed_tenant_rows(conn, tenant_id: str) -> None:
    await conn.execute("INSERT INTO rag_documents (id, tenant_id, namespace, content) VALUES ('d1', $1, 'n', 'x')",
                       tenant_id)
    await conn.execute("INSERT INTO routing_configs (config_id, tenant_id) VALUES ('cfg', $1)", tenant_id)
    await conn.execute("INSERT INTO feedback (trace_id, thumbs, tenant_id) VALUES ('t', 'up', $1)", tenant_id)
    await conn.execute("INSERT INTO usage_log (tenant_id, provider, model) VALUES ($1, 'p', 'm')", tenant_id)


async def _counts(conn, tenant_id: str) -> dict[str, int]:
    return {table: await conn.fetchval(f"SELECT count(*) FROM {table} WHERE tenant_id = $1", tenant_id)
            for table in ("rag_documents", "routing_configs", "feedback", "usage_log")}


@pytest.mark.asyncio
async def test_deleting_a_tenant_takes_its_rows_and_keys_in_one_transaction_and_keeps_its_usage(fresh_dsn):
    db = await migrated(fresh_dsn)
    try:
        registry = KeyRegistry(PostgresKeyStore(db))
        acme, globex = tenant_id_for_name("acme"), tenant_id_for_name("globex")
        for tenant in ("acme", "globex"):
            await registry.issue(tenant, "ci")
            await registry.set_tenant_limits(tenant, Limits(monthly_usd=5.0))
        pool = await db.get_pool()
        async with pool.acquire() as conn:
            for tenant_id in (acme, globex):
                await _seed_tenant_rows(conn, tenant_id)

        deletion = await registry.delete_tenant("acme", acme)
        assert (len(deletion.key_hashes), deletion.had_plan) == (1, True)
        assert deletion.rows == {"tenant_storage": 0, "rag_documents": 1, "routing_configs": 1, "feedback": 1}
        async with pool.acquire() as conn:
            assert await _counts(conn, acme) == {"rag_documents": 0, "routing_configs": 0, "feedback": 0,
                                                 "usage_log": 1}  # the billing record stays
            assert await _counts(conn, globex) == {"rag_documents": 1, "routing_configs": 1, "feedback": 1,
                                                   "usage_log": 1}
        assert await registry.keys("acme") == [] and await registry.tenant_policy("acme") is None
        assert len(await registry.keys("globex")) == 1
        entry = (await registry.audit("acme"))[0]
        assert entry.action == "tenant.delete" and entry.detail["rag_documents"] == 1 and entry.detail["keys"] == 1
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_without_pgvector_a_tenants_other_rows_still_go(plain_dsn):
    db = await migrated(plain_dsn)
    try:
        pool = await db.get_pool()
        async with pool.acquire() as conn:
            await conn.execute("INSERT INTO feedback (trace_id, thumbs, tenant_id) VALUES ('t', 'up', 't_x')")
            async with conn.transaction():
                assert await delete_tenant_rows(conn, "t_x") == {
                    "tenant_storage": 0, "routing_configs": 0, "feedback": 1}
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_a_deleted_tenants_name_is_retired_even_for_a_change_that_raced_the_deletion(fresh_dsn):
    db = await migrated(fresh_dsn)
    try:
        registry = KeyRegistry(PostgresKeyStore(db))
        await registry.issue("acme", "ci")
        await registry.delete_tenant("acme", tenant_id_for_name("acme"))
        for change in (registry.issue("acme", "again"), registry.create_tenant("acme"),
                       registry.set_tenant_limits("acme", Limits(monthly_usd=1.0))):
            with pytest.raises(TenantDeleted):
                await change
        await registry.delete_tenant("acme", tenant_id_for_name("acme"))  # again: still fine
        assert await registry.keys("acme") == [] and await registry.tenant_policy("acme") is None

        # A key issued while globex's deletion is in flight waits for it, then sees it: without the lock
        # its INSERT would commit beside the deletion and the key would outlive its tenant.
        await registry.issue("globex", "ci")
        pool = await db.get_pool()
        async with pool.acquire() as conn:
            deletion = conn.transaction()
            await deletion.start()
            await conn.execute("SELECT pg_advisory_xact_lock($1, hashtext($2))", _TENANT_LOCK_CLASS, "globex")
            await conn.execute("DELETE FROM api_keys WHERE tenant = 'globex'")
            await conn.execute("INSERT INTO deleted_tenants (tenant, deleted_at) VALUES ('globex', now())")
            racing = asyncio.create_task(registry.issue("globex", "raced"))
            await asyncio.sleep(0.3)
            assert not racing.done()  # held by the deletion's lock
            await deletion.commit()
        with pytest.raises(TenantDeleted):
            await racing
        assert await registry.keys("globex") == []
    finally:
        await db.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("key_store", ["postgres", "json"])
async def test_only_a_name_that_left_something_behind_is_retired(fresh_dsn, tmp_path, key_store):
    # A DELETE on a name that never held anything (a typo, or sent before the tenant was made) must not block
    # it for ever; a name whose only trace is its usage_log rows is retired, since a new owner would read them.
    db = await migrated(fresh_dsn)
    try:
        store = PostgresKeyStore(db) if key_store == "postgres" else JsonFileKeyStore(tmp_path / "keys.json")
        registry = KeyRegistry(store)
        state, authenticator = SimpleNamespace(db=db), SimpleNamespace(forget=lambda key_hash: None)
        pool = await db.get_pool()
        async with pool.acquire() as conn:
            await conn.execute("INSERT INTO usage_log (tenant_id, provider, model) VALUES ($1, 'p', 'm')",
                               tenant_id_for_name("billed"))

        typo = await delete_tenant(state, registry, authenticator, "typo", Actor("admin"))
        assert typo.retired is False
        assert await registry.create_tenant("typo") is not None
        deletion = next(e for e in await registry.audit("typo") if e.action == "tenant.delete")
        assert deletion.detail["retired"] is False

        billed = await delete_tenant(state, registry, authenticator, "billed", Actor("admin"))
        assert billed.retired is True
        with pytest.raises(TenantDeleted):
            await registry.create_tenant("billed")
        # Once retention has purged its usage rows the name stays retired: a later DELETE finds nothing.
        async with pool.acquire() as conn:
            await conn.execute("DELETE FROM usage_log WHERE tenant_id = $1", tenant_id_for_name("billed"))
        assert (await delete_tenant(state, registry, authenticator, "billed", Actor("admin"))).retired is True
        with pytest.raises(TenantDeleted):
            await registry.create_tenant("billed")
    finally:
        await db.close()
