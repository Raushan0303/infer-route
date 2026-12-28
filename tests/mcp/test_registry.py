import pytest

from app.core.config import settings
from app.mcp.registry import MCPRegistry


def test_the_least_busy_replica_is_asked_first():
    registry = MCPRegistry()
    registry.register("search", "replica_1", "http://localhost:9001")
    registry.register("search", "replica_2", "http://localhost:9002")

    def order() -> list[str]:
        return [replica.replica_id for replica in registry.in_call_order("search", deadline_s=settings.request_deadline_s)]
    assert order() == ["replica_1", "replica_2"]
    registry.in_call_order("search", deadline_s=1)[0].in_flight += 1
    assert order() == ["replica_2", "replica_1"]


def test_mark_unhealthy_skipped():
    registry = MCPRegistry()
    registry.register("search", "replica_1", "http://localhost:9001")
    registry.register("search", "replica_2", "http://localhost:9002")

    registry.mark_unhealthy("search", "replica_1")

    healthy = registry.get_healthy("search")
    assert len(healthy) == 1
    assert healthy[0].replica_id == "replica_2"


def test_mark_healthy_re_added():
    registry = MCPRegistry()
    registry.register("search", "replica_1", "http://localhost:9001")
    registry.mark_unhealthy("search", "replica_1")
    assert len(registry.get_healthy("search")) == 0

    registry.mark_healthy("search", "replica_1")
    assert len(registry.get_healthy("search")) == 1


def test_a_tool_nobody_registered_has_no_replicas():
    registry = MCPRegistry()
    assert registry.in_call_order("nonexistent", deadline_s=300) == registry.get_healthy("nonexistent") == []
    registry.register("search", "r1", "http://localhost:9001")
    registry.deregister("nonexistent", "r1")
    registry.deregister("search", "nonexistent")
    assert registry.list_tools() == ["search"]


def test_get_status():
    registry = MCPRegistry()
    registry.register("search", "replica_1", "http://localhost:9001")
    registry.register("calc", "replica_1", "http://localhost:9003")

    status = registry.get_status()
    assert len(status) == 2
    tools = [s["tool_name"] for s in status]
    assert "search" in tools
    assert "calc" in tools


def test_list_tools():
    registry = MCPRegistry()
    registry.register("search", "r1", "http://localhost:9001")
    registry.register("calc", "r1", "http://localhost:9003")

    tools = registry.list_tools()
    assert set(tools) == {"search", "calc"}


class Away:
    """A Postgres that cannot be reached."""

    async def get_pool(self):
        raise ConnectionError("refused")


@pytest.mark.asyncio
async def test_a_removal_says_whether_the_next_start_brings_the_replica_back():
    for postgres, gone in ((None, True), (Away(), False)):
        registry = MCPRegistry(postgres)
        registry.register("search", "r1", "http://localhost:9001")
        assert await registry.remove("r1") == (["search"], gone)
        assert not registry.knows("search")


@pytest.mark.asyncio
async def test_without_postgres_nothing_is_kept_or_loaded():
    registry = MCPRegistry()
    assert await registry.keep(["search"], "r1", "http://localhost:9001") is False
    assert await registry.load() == 0
