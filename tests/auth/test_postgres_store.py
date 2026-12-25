"""The Postgres key store against a recording fake pool: the SQL it sends and how it reads rows back."""
import json
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import pytest

from app.auth.keys import KeyRecord, Limits, TenantPolicy
from app.auth.store import JsonFileKeyStore, KeyStoreError, PostgresKeyStore, build_key_store

CREATED = datetime(2026, 12, 25, 9, 30, tzinfo=timezone.utc)


class FakeConnection:
    def __init__(self, rows=None, fail=None):
        self.calls: list[tuple[str, str, tuple]] = []
        self.rows = rows or []
        self.fail = fail

    async def _answer(self, method, sql, args):
        self.calls.append((method, " ".join(sql.split()), args))
        if self.fail:
            raise self.fail
        return self.rows

    async def execute(self, sql, *args):
        await self._answer("execute", sql, args)

    async def fetch(self, sql, *args):
        return await self._answer("fetch", sql, args)

    async def fetchrow(self, sql, *args):
        rows = await self._answer("fetchrow", sql, args)
        return rows[0] if rows else None


class FakeDatabase:
    def __init__(self, conn: FakeConnection):
        self.conn = conn

    async def get_pool(self):
        conn = self.conn

        class Pool:
            @asynccontextmanager
            async def acquire(self):
                yield conn
        return Pool()


def key_row(**overrides):
    row = {"key_id": "key_1", "key_hash": "a" * 64, "tenant": "acme", "name": "prod", "created_at": CREATED,
           "revoked_at": None, "limits": json.dumps({"monthly_usd": 5.0}), "allowed_models": ["claude-*"]}
    return {**row, **overrides}


def record() -> KeyRecord:
    return KeyRecord(key_id="key_1", tenant="acme", name="prod", key_hash="a" * 64, created_at=CREATED,
                     limits=Limits(monthly_usd=5.0), allowed_models=("claude-*",))


@pytest.mark.asyncio
async def test_add_key_stores_the_hash_limits_and_allowlist():
    conn = FakeConnection()
    await PostgresKeyStore(FakeDatabase(conn)).add_key(record())
    method, sql, args = conn.calls[0]
    assert sql.startswith("INSERT INTO api_keys") and "$7::jsonb" in sql
    assert args == ("key_1", "a" * 64, "acme", "prod", CREATED, None, '{"monthly_usd": 5.0}', ["claude-*"])


@pytest.mark.asyncio
async def test_find_by_hash_reads_a_row_back_into_a_record():
    # CHAR(64) pads, and asyncpg hands JSONB back as text without a codec.
    conn = FakeConnection(rows=[key_row(key_hash="a" * 64 + "  ")])
    found = await PostgresKeyStore(FakeDatabase(conn)).find_by_hash("a" * 64)
    assert found == record()
    assert conn.calls[0][1].endswith("FROM api_keys WHERE key_hash = $1") and conn.calls[0][2] == ("a" * 64,)


@pytest.mark.asyncio
async def test_revoke_keeps_an_earlier_revocation_and_reports_a_missing_key():
    conn = FakeConnection(rows=[key_row(revoked_at=CREATED)])
    store = PostgresKeyStore(FakeDatabase(conn))
    revoked = await store.revoke_key("key_1", datetime(2026, 12, 26, tzinfo=timezone.utc))
    assert revoked.revoked_at == CREATED
    assert "COALESCE(revoked_at, $2)" in conn.calls[0][1]
    conn.rows = []
    assert await store.revoke_key("key_missing", CREATED) is None


@pytest.mark.asyncio
async def test_list_keys_filters_by_tenant():
    conn = FakeConnection(rows=[key_row()])
    store = PostgresKeyStore(FakeDatabase(conn))
    assert [r.key_id for r in await store.list_keys("acme")] == ["key_1"]
    assert "WHERE tenant = $1" in conn.calls[0][1] and conn.calls[0][2] == ("acme",)
    await store.list_keys()
    assert "WHERE" not in conn.calls[1][1]


@pytest.mark.asyncio
async def test_tenant_policies_upsert():
    conn = FakeConnection(rows=[{"tenant": "acme", "limits": {"requests_per_minute": 60}, "updated_at": CREATED}])
    store = PostgresKeyStore(FakeDatabase(conn))
    await store.set_tenant(TenantPolicy(tenant="acme", limits=Limits(requests_per_minute=60), updated_at=CREATED))
    assert "ON CONFLICT (tenant) DO UPDATE" in conn.calls[0][1]
    policy = await store.get_tenant("acme")
    assert policy.limits == Limits(requests_per_minute=60)
    assert [p.tenant for p in await store.list_tenants()] == ["acme"]


@pytest.mark.asyncio
async def test_any_database_failure_is_a_store_error():
    store = PostgresKeyStore(FakeDatabase(FakeConnection(fail=ConnectionRefusedError("no route"))))
    with pytest.raises(KeyStoreError, match="ConnectionRefusedError"):
        await store.find_by_hash("a" * 64)


def test_the_setting_picks_the_backend(tmp_path):
    class Settings:
        key_store = "postgres"
        key_store_path = str(tmp_path / "k.json")
    assert isinstance(build_key_store(Settings(), FakeDatabase(FakeConnection())), PostgresKeyStore)
    Settings.key_store = "json"
    assert isinstance(build_key_store(Settings()), JsonFileKeyStore)
