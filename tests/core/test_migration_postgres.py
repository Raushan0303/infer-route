"""The startup migration and the usage SQL against a real Postgres.

Skipped unless INFERROUTE_TEST_POSTGRES_DSN names a throwaway server with
pgvector (tests/postgres_server.py says how to start one).
"""
import asyncio
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import asyncpg
import pytest

from app.core import database
from app.core.database import Database
from app.gateway import routes, usage, usage_writer
from app.gateway.usage_row import UsageRow
from tests.postgres_server import migrated as _migrated

# usage_log as the release before this one created it: cost_usd with six
# decimals, none of the attribution columns.
EARLIER_USAGE_LOG = """
CREATE TABLE usage_log (
    id SERIAL PRIMARY KEY,
    tenant_id VARCHAR(128) NOT NULL,
    provider VARCHAR(64) NOT NULL,
    model VARCHAR(128) NOT NULL,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd DECIMAL(10, 6) DEFAULT 0,
    cache_hit BOOLEAN DEFAULT FALSE,
    routing_decision VARCHAR(128) DEFAULT '',
    trace_id VARCHAR(64) DEFAULT '',
    created_at TIMESTAMPTZ DEFAULT NOW()
);
"""


async def _columns(conn) -> set[str]:
    rows = await conn.fetch("SELECT column_name FROM information_schema.columns WHERE table_name = 'usage_log'")
    return {r["column_name"] for r in rows}


@pytest.mark.asyncio
async def test_an_existing_usage_log_is_migrated_in_place_without_a_rewrite(fresh_dsn):
    conn = await asyncpg.connect(fresh_dsn)
    await conn.execute(EARLIER_USAGE_LOG)
    await conn.execute(
        "INSERT INTO usage_log (tenant_id, provider, model, total_tokens, cost_usd) "
        "SELECT 't_old', 'anthropic', 'claude-sonnet-5-5', 120, 0.000123 FROM generate_series(1, 500)")
    filenode = await conn.fetchval("SELECT pg_relation_filenode('usage_log')")
    await conn.close()

    for _ in range(2):  # every start runs it: the second must change nothing
        db = await _migrated(fresh_dsn)
        assert db.migration == {"schema": "ok", "rag": "ok", "indexes": "ok"}
        await db.close()

    conn = await asyncpg.connect(fresh_dsn)
    try:
        # A rewrite (ALTER COLUMN ... TYPE) gives the table a new file; ADD COLUMN does not.
        assert await conn.fetchval("SELECT pg_relation_filenode('usage_log')") == filenode
        assert {"request_id", "key_id", "metadata", "cost_usd_exact"} <= await _columns(conn)
        assert await conn.fetchval("SELECT COUNT(*) FROM usage_log") == 500
        valid = await conn.fetch(
            "SELECT c.relname, i.indisvalid FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid "
            "WHERE c.relname = ANY($1::text[])", list(database.ONLINE_INDEXES))
        assert {r["relname"]: r["indisvalid"] for r in valid} == {name: True for name in database.ONLINE_INDEXES}
    finally:
        await conn.close()


@pytest.mark.asyncio
async def test_a_table_held_locked_fails_the_step_in_seconds_and_the_retry_finishes_it(fresh_dsn):
    conn = await asyncpg.connect(fresh_dsn)
    await conn.execute(EARLIER_USAGE_LOG)
    blocker = conn.transaction()
    await blocker.start()
    await conn.execute("LOCK TABLE usage_log IN ACCESS EXCLUSIVE MODE")  # e.g. a long manual migration
    db = Database(reconnect_backoff_s=0.2)
    started = asyncio.get_running_loop().time()
    with pytest.raises(asyncpg.LockNotAvailableError):
        await db.init(dsn=fresh_dsn, min_size=1, max_size=4)
    assert asyncio.get_running_loop().time() - started < 15  # lock_timeout, not the 30 s command timeout
    await blocker.rollback()
    await conn.close()
    await asyncio.wait_for(db.wait_for_background(), timeout=30)
    assert db.migration == {"schema": "ok", "rag": "ok", "indexes": "ok"}
    await db.close()


@pytest.mark.asyncio
async def test_a_start_with_nothing_to_add_waits_for_no_lock_on_its_tables(fresh_dsn):
    # Another instance builds an index CONCURRENTLY, holding SHARE UPDATE
    # EXCLUSIVE for minutes on a large table. A start then used to queue its
    # ALTER TABLE for ACCESS EXCLUSIVE (with every column in place), stall
    # every INSERT behind it, and fail its schema step after lock_timeout.
    await (await _migrated(fresh_dsn)).close()  # the first start: everything added
    conn = await asyncpg.connect(fresh_dsn)
    builder = conn.transaction()
    await builder.start()
    await conn.execute("LOCK TABLE usage_log, rag_documents IN SHARE UPDATE EXCLUSIVE MODE")
    try:
        started = asyncio.get_running_loop().time()
        db = await _migrated(fresh_dsn)
        took = asyncio.get_running_loop().time() - started
    finally:
        await builder.rollback()
        await conn.close()
    assert db.migration == {"schema": "ok", "rag": "ok", "indexes": "ok"}
    assert took < 3  # lock_timeout is 5 s: no statement waited for the table
    await db.close()


@pytest.mark.asyncio
async def test_rows_go_in_with_their_exact_cost_and_a_kept_rows_own_time(fresh_dsn, monkeypatch):
    db = await _migrated(fresh_dsn)
    for module in (usage_writer, usage):
        monkeypatch.setattr(module, "db", db)
    await routes._log_usage("t_1", "anthropic", "claude-haiku-5-5", 1000, 50, cost_usd=0.0000035,
                            request_id="req_1", metadata={"campaign": "c1"})
    await routes._log_usage("t_1", "anthropic", "claude-fable-x", 10, 5, cost_usd=None, request_id="req_2")
    await usage_writer.flush_usage()  # rows reach usage_log in batches, off the request's path
    an_hour_ago = datetime.now(timezone.utc) - timedelta(hours=1)
    kept = await usage_writer._insert_usage(
        UsageRow("t_1", "openai", "gpt-4o-mini", 1, 1, cost_usd=0.5, request_id="req_3"), an_hour_ago)
    assert kept is True  # added (False would mean usage_log had its row_id already)
    pool = await db.get_pool()
    async with pool.acquire() as conn:
        rows = {r["request_id"]: r for r in await conn.fetch("SELECT * FROM usage_log")}
    assert rows["req_1"]["cost_usd_exact"] == Decimal("0.0000035000")  # six decimals would round it by 14%
    assert rows["req_2"]["cost_usd"] is None and rows["req_2"]["cost_usd_exact"] is None
    assert rows["req_3"]["created_at"] == an_hour_ago

    query = usage.parse_usage_query({"group_by": "metadata.campaign"}, "t_1", datetime.now(timezone.utc).date())
    _, all_rows = await usage.fetch_usage(query, "t_1")
    totals, _ = usage.summarize(all_rows)
    assert totals["cost_usd"] == pytest.approx(0.5000035)
    assert totals["unpriced_requests"] == 1
    await db.close()


@pytest.mark.asyncio
async def test_instances_starting_together_all_migrate_a_fresh_database(fresh_dsn):
    dbs = [Database() for _ in range(6)]
    outcomes = await asyncio.gather(*(d.init(dsn=fresh_dsn, min_size=1, max_size=2) for d in dbs),
                                    return_exceptions=True)
    for d in dbs:
        await d.wait_for_background()
        await d.close()
    assert [o for o in outcomes if isinstance(o, BaseException)] == []
    assert all(d.migration["indexes"] == "ok" for d in dbs)


@pytest.mark.asyncio
async def test_without_pgvector_the_gateway_still_gets_every_table_it_writes(plain_dsn):
    db = await _migrated(plain_dsn)
    assert db.migration["schema"] == "ok" and db.migration["rag"].startswith("failed")
    pool = await db.get_pool()
    async with pool.acquire() as conn:
        tables = {r["table_name"] for r in await conn.fetch(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = 'public'")}
    assert {"usage_log", "api_keys", "tenant_limits", "feedback", "routing_configs"} <= tables
    assert "rag_documents" not in tables
    await db.close()


@pytest.mark.asyncio
async def test_rows_written_twice_before_the_row_id_index_existed_do_not_stop_its_build(fresh_dsn, monkeypatch):
    db = await _migrated(fresh_dsn)
    monkeypatch.setattr(usage_writer, "db", db)
    pool = await db.get_pool()
    async with pool.acquire() as conn:
        await conn.execute("DROP INDEX idx_usage_log_row_id")  # as on an upgraded table, before the build
    twice = UsageRow("t_1", "anthropic", "claude-sonnet-5-5", 100, 10, cost_usd=0.0003, request_id="req_twice")
    for row in (twice, twice, UsageRow("t_1", "openai", "gpt-4o-mini", 5, 1, request_id="req_once")):
        assert await usage_writer._insert_usage(row) is True  # no index yet: both copies go in
    await db.close()

    db = await _migrated(fresh_dsn)  # the next start builds it
    assert db.migration["indexes"] == "ok"
    pool = await db.get_pool()
    async with pool.acquire() as conn:
        assert [r["request_id"] for r in await conn.fetch("SELECT request_id FROM usage_log ORDER BY id")] == \
            ["req_twice", "req_once"]
        assert await conn.fetchval("SELECT indisvalid FROM pg_index WHERE indexrelid = "
                                   "'idx_usage_log_row_id'::regclass") is True
    monkeypatch.setattr(usage_writer, "db", db)
    assert await usage_writer._insert_usage(twice) is False  # from now on, once
    await db.close()
