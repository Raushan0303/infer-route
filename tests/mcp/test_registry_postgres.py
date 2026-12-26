"""MCP registrations outlive a restart: they are kept in Postgres and loaded at start (OP-04).

Skipped unless INFERROUTE_TEST_POSTGRES_DSN names a throwaway server (tests/postgres_server.py).
"""
import pytest

from app.core.database import Database
from app.mcp.registry import MCPRegistry
from tests.postgres_server import migrated


@pytest.mark.asyncio
async def test_a_registration_survives_a_restart(fresh_dsn):
    db = await migrated(fresh_dsn)
    try:
        before = MCPRegistry(db)
        before.register("search", "r1", "http://mcp-a.internal:9000")
        assert await before.keep(["search"], "r1", "http://mcp-a.internal:9000") is True
        # Registered again with a new endpoint: the newer one is kept, once.
        assert await before.keep(["search", "fetch"], "r1", "http://mcp-b.internal:9000") is True

        after = MCPRegistry(db)  # the next process: it used to start with an empty dict
        assert await after.load() == 2
        assert {(r["tool_name"], r["replica_id"], r["endpoint"]) for r in after.get_status()} == {
            ("search", "r1", "http://mcp-b.internal:9000"), ("fetch", "r1", "http://mcp-b.internal:9000")}
        assert after.select("search").endpoint == "http://mcp-b.internal:9000"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_a_registration_postgres_cannot_take_says_so(fresh_dsn):
    db = Database(reconnect_backoff_s=60)
    await db.connect(fresh_dsn, min_size=1, max_size=2)  # no migration: no mcp_replicas table
    try:
        registry = MCPRegistry(db)
        assert await registry.keep(["search"], "r1", "http://mcp.internal:9000") is False
        assert await registry.load() == 0  # the table is not there: nothing to load, nothing to retry
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_a_removed_registration_does_not_come_back_at_the_next_start(fresh_dsn):
    db = await migrated(fresh_dsn)
    try:
        before = MCPRegistry(db)
        assert await before.keep(["search", "fetch"], "r1", "http://mcp-a.internal:9000") is True
        assert await before.keep(["search"], "r2", "http://mcp-b.internal:9000") is True
        assert await before.load() == 3
        assert await before.remove("r1", "search") == (["search"], True)
        assert await before.remove("r1") == (["fetch"], True)
        assert await before.remove("r1") == ([], True)
        after = MCPRegistry(db)
        assert await after.load() == 1
        assert [(r["tool_name"], r["replica_id"]) for r in after.get_status()] == [("search", "r2")]
    finally:
        await db.close()
