"""The start-time load of MCP registrations never undoes what this process did while it waited for Postgres."""
from contextlib import asynccontextmanager

import pytest

from app.mcp.registry import MCPRegistry


class Rows:
    """A Postgres that holds `rows` in mcp_replicas, and is away until `up`."""

    def __init__(self, rows: list[dict]):
        self.rows, self.up = rows, False

    async def get_pool(self):
        if not self.up:
            raise ConnectionError("postgres away")
        return self

    @asynccontextmanager
    async def acquire(self, **_):
        yield self

    async def fetch(self, sql, *args):
        return self.rows


OLD = {"tool_name": "search", "replica_id": "r1", "endpoint": "http://old-mcp.internal/"}


@pytest.mark.asyncio
async def test_a_retried_load_keeps_a_re_registration_and_its_health():
    postgres = Rows([OLD, {"tool_name": "search", "replica_id": "r2", "endpoint": "http://r2.internal/"}])
    registry = MCPRegistry(postgres)
    with pytest.raises(ConnectionError):
        await registry.load()  # at start: Postgres away, the loader retries later
    registry.register("search", "r1", "http://new-mcp.internal/")  # the operator re-points r1 meanwhile
    registry.mark_unhealthy("search", "r1")  # and its calls fail
    postgres.up = True
    assert await registry.load() == 1  # r2 only
    status = {r["replica_id"]: r for r in registry.get_status()}
    assert status["r1"]["endpoint"] == "http://new-mcp.internal/" and status["r1"]["healthy"] is False
    assert status["r2"]["endpoint"] == "http://r2.internal/"


@pytest.mark.asyncio
async def test_a_retried_load_does_not_bring_back_a_replica_removed_meanwhile():
    postgres = Rows([OLD])
    registry = MCPRegistry(postgres)
    registry.register("search", "r1", OLD["endpoint"])
    await registry.remove("r1")  # Postgres away: removed here only
    postgres.up = True
    assert await registry.load() == 0
    assert not registry.knows("search")
