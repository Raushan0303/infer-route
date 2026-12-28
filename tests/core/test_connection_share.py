"""Who may hold the Postgres pool's connections (app/core/connection_share.py), on a pool that only counts them."""
import asyncio
import re
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

from app.core import connection_share
from app.core.connection_share import KEPT_FREE, PoolBusy, none_free, shared_connection, tenant_connection

APP = Path(__file__).parents[2] / "app"

# Every other place takes its connection with shared_connection() or tenant_connection(). Before you add a line here:
# can one tenant make this run as often as it likes? Then it must not be here.
FROM_THE_POOL_ITSELF = {
    "auth/store.py": "a key's lookup, once for all the calls that wait for it, then cached; and the admin API's changes",
    "gateway/usage_writer.py": "one writer for all tenants' rows",
    "gateway/readiness.py": "the health checks: one at a time, however many ask",
    "rag/store.py": "the start: the keyword index's first load and the check of the vectors' models",
    "mcp/registry.py": "the start, and the operator's changes",
    "core/database.py": "the migrations",
    "gateway/usage_export.py": "the operator's",
    "gateway/usage_retention.py": "the operator's",
    "gateway/tenant_deletion.py": "the operator's",
    "core/connection_share.py": "the share itself",
}


def test_whoever_takes_a_connection_from_the_pool_itself_is_listed_with_its_reason():
    takes = re.compile(r"pool\.(acquire|fetch\w*|execute\w*)\(|asyncpg\.(connect|create_pool)\(")
    found = {str(path.relative_to(APP)) for path in APP.rglob("*.py") if takes.search(path.read_text())}
    assert found == FROM_THE_POOL_ITSELF.keys()


class CountingPool:
    def __init__(self, size: int):
        self.size = size
        self.free = asyncio.Semaphore(size)
        self.in_use = self.most_in_use = 0

    def get_max_size(self) -> int:
        return self.size

    get_size = get_max_size

    def get_idle_size(self) -> int:
        return self.size - self.in_use

    @asynccontextmanager
    async def acquire(self, timeout: float | None = None):  # noqa: ASYNC109 - asyncpg's Pool.acquire names it
        await asyncio.wait_for(self.free.acquire(), timeout)
        self.in_use += 1
        self.most_in_use = max(self.most_in_use, self.in_use)
        try:
            yield self
        finally:
            self.in_use -= 1
            self.free.release()


class CountedDatabase:
    def __init__(self, size: int = 10):
        self._pool = CountingPool(size)

    async def get_pool(self) -> CountingPool:
        return self._pool


class Jobs:
    """Work that holds its connection until it is told to end."""

    def __init__(self, database: CountedDatabase):
        self.database = database
        self.end = asyncio.Event()
        self.running: list[str] = []
        self.tasks: list[asyncio.Task] = []

    async def _hold(self, name: str, taken) -> None:
        async with taken:
            self.running.append(name)
            await self.end.wait()

    async def start(self, name: str, taken) -> asyncio.Task:
        self.tasks.append(asyncio.create_task(self._hold(name, taken)))
        await asyncio.sleep(0.01)
        return self.tasks[-1]

    async def finish(self) -> None:
        self.end.set()
        await asyncio.gather(*self.tasks)


@pytest.mark.asyncio
async def test_a_tenant_has_two_reads_and_one_write_at_a_time_and_all_tenants_half_the_pool():
    database = CountedDatabase()
    jobs = Jobs(database)
    for _ in range(6):
        await jobs.start("noisy read", tenant_connection(database, "noisy"))
        await jobs.start("noisy write", tenant_connection(database, "noisy", many_rows=True))
    assert sorted(jobs.running) == ["noisy read", "noisy read", "noisy write"]
    await jobs.start("quiet write", tenant_connection(database, "quiet", many_rows=True))
    await jobs.start("quiet read", tenant_connection(database, "quiet"))
    assert "quiet write" in jobs.running and "quiet read" in jobs.running  # behind none of the noisy tenant's
    await jobs.start("third write", tenant_connection(database, "third", many_rows=True))  # a fifth of ten: two
    await jobs.start("third read", tenant_connection(database, "third"))
    assert database._pool.in_use == 5 and not {"third write", "third read"} & set(jobs.running)
    await jobs.finish()
    assert len(jobs.running) == 16 and database._pool.most_in_use == 5 and database._pool.in_use == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("size", [10, 3, 1])
async def test_the_last_connections_are_never_shared(size):
    database = CountedDatabase(size)
    jobs = Jobs(database)
    for number in range(12):
        await jobs.start("sum", shared_connection(database, within_s=None))
        await jobs.start("read", tenant_connection(database, f"t{number}"))
    assert database._pool.in_use == max(1, size - KEPT_FREE)
    assert none_free(database)
    await jobs.finish()
    assert not none_free(database)


@pytest.mark.asyncio
async def test_waiting_too_long_is_pool_busy_and_gives_every_place_back(monkeypatch):
    monkeypatch.setattr(connection_share, "POOL_ACQUIRE_TIMEOUT_S", 0.05)
    monkeypatch.setattr(connection_share, "WRITE_PLACE_WAIT_S", 0.05)
    database = CountedDatabase()
    jobs = Jobs(database)
    for number in range(3):
        await jobs.start("read", tenant_connection(database, f"t{number}"))
        await jobs.start("read", tenant_connection(database, f"t{number}"))
    for refused in (tenant_connection(database, "late"), tenant_connection(database, "late", many_rows=True)):
        with pytest.raises(PoolBusy):
            async with refused:
                pass
    jobs.end.set()
    await asyncio.gather(*jobs.tasks, return_exceptions=True)
    jobs = Jobs(database)
    await jobs.start("read", tenant_connection(database, "late"))
    await jobs.start("write", tenant_connection(database, "late", many_rows=True))
    assert jobs.running == ["read", "write"]
    await jobs.finish()


@pytest.mark.asyncio
async def test_a_connection_postgres_would_not_open_in_time_is_not_a_busy_pool():
    """The caller may then fall back on what it has, as when Postgres is away."""
    database = CountedDatabase()
    database._pool.free = asyncio.Semaphore(0)  # none can be opened, and none is in use
    with pytest.raises(TimeoutError):
        async with shared_connection(database, within_s=0.05):
            pass
    assert not none_free(database)
