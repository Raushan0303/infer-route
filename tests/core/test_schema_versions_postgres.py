"""Versioned migrations against a real Postgres (OP-07): a version table, a one-off job, an off switch.

Skipped unless INFERROUTE_TEST_POSTGRES_DSN names a throwaway server with
pgvector (tests/postgres_server.py says how to start one).
"""
import asyncio
import io
import json

import asyncpg
import pytest

from app import migrate
from app.core import database
from app.core.database import MIGRATIONS, Database, SchemaBehind, schema_is_current, schema_status
from tests.core.test_migration_postgres import EARLIER_USAGE_LOG
from tests.postgres_server import migrated

ALL_VERSIONS = [m.version for m in MIGRATIONS]


async def _versions(dsn: str) -> list[int]:
    conn = await asyncpg.connect(dsn)
    try:
        if not await conn.fetchval("SELECT to_regclass('schema_migrations') IS NOT NULL"):
            return []
        return [r["version"] for r in await conn.fetch("SELECT version FROM schema_migrations ORDER BY version")]
    finally:
        await conn.close()


async def _tables(dsn: str) -> set[str]:
    conn = await asyncpg.connect(dsn)
    try:
        return {r["tablename"] for r in await conn.fetch("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")}
    finally:
        await conn.close()


@pytest.mark.asyncio
async def test_each_migration_is_recorded_once_and_a_current_schema_runs_none(fresh_dsn, monkeypatch):
    await (await migrated(fresh_dsn)).close()
    assert await _versions(fresh_dsn) == ALL_VERSIONS
    conn = await asyncpg.connect(fresh_dsn)
    applied_at = await conn.fetch("SELECT version, applied_at, applied_by FROM schema_migrations ORDER BY version")
    await conn.close()
    assert all(row["applied_by"].startswith("gateway startup on ") for row in applied_at)

    monkeypatch.setattr(Database, "_apply", None)  # not even the look under the migrations' lock
    await (await migrated(fresh_dsn)).close()  # the next start finds every version and applies none
    conn = await asyncpg.connect(fresh_dsn)
    again = await conn.fetch("SELECT version, applied_at, applied_by FROM schema_migrations ORDER BY version")
    await conn.close()
    assert again == applied_at


@pytest.mark.asyncio
async def test_a_database_made_before_the_version_table_is_brought_up_to_date_in_place(fresh_dsn):
    conn = await asyncpg.connect(fresh_dsn)
    await conn.execute(EARLIER_USAGE_LOG)
    await conn.execute("INSERT INTO usage_log (tenant_id, provider, model) VALUES ('t_old', 'openai', 'gpt-4o-mini')")
    await conn.close()
    db = await migrated(fresh_dsn)
    assert db.migration == {"schema": "ok", "rag": "ok", "indexes": "ok"}
    await db.close()
    assert await _versions(fresh_dsn) == ALL_VERSIONS
    conn = await asyncpg.connect(fresh_dsn)
    assert await conn.fetchval("SELECT purpose FROM usage_log WHERE tenant_id = 't_old'") == "tenant"
    await conn.close()


@pytest.mark.asyncio
async def test_with_migrations_off_a_start_on_a_schema_behind_is_refused_and_changes_nothing(fresh_dsn):
    db = Database()
    with pytest.raises(SchemaBehind, match="python -m app.migrate"):
        await db.init(dsn=fresh_dsn, min_size=1, max_size=2, migrate=False)
    await db.close()
    assert await _tables(fresh_dsn) == set()  # no DDL: its role may have no right to any


@pytest.mark.asyncio
async def test_with_migrations_off_a_start_on_a_current_schema_serves(fresh_dsn, caplog):
    await (await migrated(fresh_dsn)).close()
    db = Database()
    await db.init(dsn=fresh_dsn, min_size=1, max_size=2, migrate=False)
    try:
        assert db.migration == {"schema": "ok", "rag": "ok", "indexes": "ok"}
        assert "RAG migrations" not in caplog.text
        assert db._background is None  # nothing built or retried in the background either
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_with_migrations_off_a_start_without_a_rag_migration_serves_and_says_so(fresh_dsn, caplog):
    await (await migrated(fresh_dsn)).close()
    conn = await asyncpg.connect(fresh_dsn)
    await conn.execute("DELETE FROM schema_migrations WHERE version = 5")
    await conn.close()
    db = Database()
    await db.init(dsn=fresh_dsn, min_size=1, max_size=2, migrate=False)
    try:
        assert db.migration["schema"] == "ok" and db.migration["rag"] == "behind: 5 RAG embedding model"
        assert "Postgres lacks the RAG migrations (5 RAG embedding model)" in caplog.text
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_with_migrations_off_a_postgres_late_at_start_is_not_served_on_while_behind(fresh_dsn, monkeypatch):
    # Postgres away at start raised a connection error, not SchemaBehind, so the gateway started; its first
    # reconnect then served on an empty schema, and every usage insert and key lookup failed on a missing table.
    monkeypatch.setattr(database.settings, "postgres_connect_timeout_s", 2.0)
    db = Database(reconnect_backoff_s=0.0)
    with pytest.raises(OSError):
        await db.init(dsn="postgresql://nobody@127.0.0.1:1/none", min_size=1, max_size=2, migrate=False)
    monkeypatch.setattr(database.settings, "postgres_dsn", fresh_dsn)  # Postgres answers now, unmigrated
    try:
        with pytest.raises(SchemaBehind, match="python -m app.migrate"):
            await db.get_pool()
        assert db._pool is None and db.migration["schema"].startswith("behind: 1 core tables")
        assert not (await schema_status(db)).current
        assert await _tables(fresh_dsn) == set()  # and nothing was created

        await (await migrated(fresh_dsn)).close()  # the migration job runs
        assert await db.get_pool() is not None  # the next reconnect serves
        assert db.migration["schema"] == "ok" and await schema_is_current(db)
        # "indexes" stayed "pending" for the life of the process.
        assert db.migration == {"schema": "ok", "rag": "ok", "indexes": "ok"}
    finally:
        await db.close()


async def _connections_open(watcher, name: str) -> int:
    return await watcher.fetchval("SELECT count(*) FROM pg_stat_activity WHERE datname = $1", name)


@pytest.mark.asyncio
@pytest.mark.parametrize("why", ["the schema is behind", "its version cannot be read", "the caller leaves"])
async def test_a_pool_that_is_not_served_on_leaves_no_connection_open(fresh_dsn, monkeypatch, why):
    """Each reconnect made one, every 30 s for as long as nobody migrated: Postgres's 100 were gone in half an hour."""
    monkeypatch.setattr(database.settings, "postgres_dsn", fresh_dsn)
    db = Database(reconnect_backoff_s=0.0)
    db._checks_schema = True  # as init() with migrations off leaves it, when Postgres is away
    reads = asyncio.Event()

    async def unreadable(pool):
        async with pool.acquire() as conn:
            if why == "the caller leaves":
                reads.set()
                await asyncio.Event().wait()
            await conn.fetch("SELECT version FROM no_such_table")

    if why != "the schema is behind":
        monkeypatch.setattr(database, "_status_in", unreadable)
    server, name = fresh_dsn.rsplit("/", 1)
    watcher = await asyncpg.connect(f"{server}/postgres")
    try:
        for _ in range(5):
            reads.clear()
            connecting = asyncio.create_task(db.get_pool())
            if why == "the caller leaves":
                await reads.wait()
                connecting.cancel()
            with pytest.raises((SchemaBehind, asyncio.CancelledError)):
                await connecting
        async with asyncio.timeout(10):
            while await _connections_open(watcher, name):  # noqa: ASYNC110 - the server's side ends a moment later
                await asyncio.sleep(0.02)
        db.reconnect_backoff_s = 60.0
        with pytest.raises((SchemaBehind, asyncio.CancelledError)):
            reads.clear()
            connecting = asyncio.create_task(db.get_pool())
            if why == "the caller leaves":
                await reads.wait()
                connecting.cancel()
            await connecting
        with pytest.raises(database.DatabaseUnavailable):  # and the next waits, as with Postgres away
            await db.get_pool()
    finally:
        await watcher.close()
        await db.close()


@pytest.mark.asyncio
async def test_a_bare_pool_never_migrates(fresh_dsn, monkeypatch):
    # The admin CLI fetches the pool without init(): it used to build 6 tables and 5 indexes, take the
    # index lock, and cut its own build off when it exited.
    monkeypatch.setattr(database.settings, "postgres_dsn", fresh_dsn)
    db = Database()
    await db.get_pool()
    await db.wait_for_background()
    await db.close()
    assert await _tables(fresh_dsn) == set()


@pytest.mark.asyncio
async def test_schema_status_says_what_is_missing_and_whether_the_schema_is_current(fresh_dsn):
    db = Database()
    await db.connect(fresh_dsn, min_size=1, max_size=2)
    try:
        status = await schema_status(db)
        assert not status.current and status.error is None
        assert status.missing == ("1 core tables", "2 bill of record", "3 MCP registrations", "6 MCP grants",
                                  "7 charged amount", "8 plan semantic cache", "9 tenant storage",
                                  "10 tenant deletions")
        assert status.rag_missing == ("4 RAG documents", "5 RAG embedding model")
        assert await schema_is_current(db) is False
        await db.migrate()
        await db.wait_for_background()
        assert await schema_is_current(db) is True
        pool = await db.get_pool()
        async with pool.acquire() as conn:  # a later release's migration: this build still runs on it
            await conn.execute("INSERT INTO schema_migrations (version, name, applied_by) VALUES (99, 'later', 'x')")
        status = await schema_status(db)
        assert status.current and status.newer == (99,)
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_an_index_another_instance_is_building_is_checked_once_its_build_ends(fresh_dsn):
    # It used to record "ok" at once and never look again, though that build could fail or be cut off.
    await (await migrated(fresh_dsn)).close()
    holder = await asyncpg.connect(fresh_dsn)
    await holder.execute("SELECT pg_advisory_lock($1)", database._INDEX_LOCK)
    await holder.execute(f"DROP INDEX {database.USAGE_ROW_ID_INDEX}")  # that build never finished
    db = Database()
    try:
        await db.init(dsn=fresh_dsn, min_size=1, max_size=2, migrate=True)
        for _ in range(50):
            if db.migration["indexes"] == "building elsewhere":
                break
            await asyncio.sleep(0.05)
        assert db.migration["indexes"] == "building elsewhere"
        await holder.execute("SELECT pg_advisory_unlock($1)", database._INDEX_LOCK)
        await asyncio.wait_for(db.wait_for_background(), timeout=20)
        assert db.migration["indexes"] == "ok"
        pool = await db.get_pool()
        async with pool.acquire() as conn:
            assert await conn.fetchval(f"SELECT to_regclass('{database.USAGE_ROW_ID_INDEX}') IS NOT NULL")
    finally:
        await holder.close()
        await db.close()


def _run_migrate(argv: list[str]) -> tuple[int, dict]:
    out = io.StringIO()
    code = migrate.main(argv, out=out)
    return code, json.loads(out.getvalue().splitlines()[-1])


@pytest.mark.asyncio
async def test_the_one_off_job_checks_then_applies_every_migration_and_waits_for_the_indexes(fresh_dsn, monkeypatch):
    monkeypatch.setattr(database.settings, "postgres_dsn", fresh_dsn)
    monkeypatch.setattr(migrate.settings, "postgres_dsn", fresh_dsn)

    def job(argv):  # asyncio.run inside: off this test's event loop
        return asyncio.to_thread(_run_migrate, argv)

    code, said = await job(["--check"])
    assert code == 1 and said["current"] is False and "1 core tables" in said["missing"]
    assert await _tables(fresh_dsn) == set()  # --check changes nothing

    code, said = await job([])
    assert code == 0 and said["current"] is True
    assert said["steps"] == {"schema": "ok", "rag": "ok", "indexes": "ok"}
    assert await _versions(fresh_dsn) == ALL_VERSIONS
    conn = await asyncpg.connect(fresh_dsn)
    applied_by = await conn.fetchval("SELECT applied_by FROM schema_migrations WHERE version = 1")
    assert applied_by.startswith("python -m app.migrate on ")
    await conn.close()

    code, said = await job(["--check"])
    assert code == 0 and said == {**said, "current": True, "missing": []}
    assert "password" not in json.dumps(said) and "@" not in said["database"]  # the DSN without its credentials
