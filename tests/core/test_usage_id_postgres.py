"""usage_log's id outlasts 2^31 rows (MON-14), against a real Postgres.

A SERIAL id runs out at 2,147,483,647: from the next row on, Postgres refuses
every usage row. A new table now gets a 64-bit id. A table an earlier
release made is not rewritten at startup (that would lock it for minutes),
so each start says how many ids it has left and how to convert it.

Skipped unless INFERROUTE_TEST_POSTGRES_DSN names a throwaway server with
pgvector (tests/postgres_server.py says how to start one).
"""
import logging

import asyncpg
import pytest

from app.gateway import routes
from app.gateway.usage_row import UsageRow
from tests.core.test_migration_postgres import EARLIER_USAGE_LOG
from tests.postgres_server import fresh_dsn, migrated  # noqa: F401

INT4_MAX = 2**31 - 1


def _row() -> UsageRow:
    return UsageRow(tenant_id="t_1", provider="anthropic", model="claude-sonnet-5-5", input_tokens=10,
                    output_tokens=2, cost_usd=0.0001, metadata={})


@pytest.mark.asyncio
async def test_a_new_usage_log_takes_rows_past_the_32_bit_limit(fresh_dsn, monkeypatch):
    db = await migrated(fresh_dsn)
    monkeypatch.setattr(routes, "db", db)
    conn = await asyncpg.connect(fresh_dsn)
    try:
        await conn.execute("SELECT setval(pg_get_serial_sequence('usage_log', 'id'), $1)", INT4_MAX)
        assert await routes._insert_usage(_row())
        assert await conn.fetchval("SELECT MAX(id) FROM usage_log") == INT4_MAX + 1
    finally:
        await conn.close()
        await db.close()


@pytest.mark.asyncio
async def test_a_32_bit_usage_log_from_an_earlier_release_is_reported_with_the_ids_it_has_left(fresh_dsn, caplog):
    conn = await asyncpg.connect(fresh_dsn)
    try:
        await conn.execute(EARLIER_USAGE_LOG)
        await conn.execute("SELECT setval('usage_log_id_seq', $1)", INT4_MAX - 1_000)
    finally:
        await conn.close()

    with caplog.at_level(logging.WARNING, logger="inferroute"):
        db = await migrated(fresh_dsn)
    await db.close()
    warning = next(r.getMessage() for r in caplog.records if "usage_log.id is a 32-bit integer" in r.getMessage())
    assert "1000 ids are left" in warning and "ALTER COLUMN id TYPE BIGINT" in warning


@pytest.mark.asyncio
async def test_a_64_bit_usage_log_starts_without_the_warning(fresh_dsn, caplog):
    with caplog.at_level(logging.WARNING, logger="inferroute"):
        db = await migrated(fresh_dsn)
    await db.close()
    assert not any("32-bit" in r.getMessage() for r in caplog.records)
