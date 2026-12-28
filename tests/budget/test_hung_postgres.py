"""A Postgres that takes a sum and never answers: the caller waits the rebuild's limit, not its connection's clean-up."""
import asyncio
import gc
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import pytest

from app.budget import rebuild
from app.budget.ledger import budget_scopes
from app.ratelimit.quota import TokenSumTooSlow

pytestmark = pytest.mark.asyncio


class HungPostgres:
    """The server is gone in mid-query: a cancelled query still waits for it to confirm, as asyncpg's does."""

    def __init__(self):
        self.answers = asyncio.Event()  # never set by the server; a test sets it to end the clean-up
        self.cleaned_up = asyncio.Event()
        self.told: list[str] = []
        self._pool = self
        self.get_size = self.get_max_size = lambda: 1  # every connection in use, this sum's among them
        self.get_idle_size = lambda: 0

    async def get_pool(self):
        return self

    @asynccontextmanager
    async def acquire(self, **_):
        yield self

    @asynccontextmanager
    async def transaction(self, *, readonly):
        yield

    async def execute(self, sql):
        self.told.append(sql)

    async def fetch(self, sql, *args):
        try:
            await self.answers.wait()
        except asyncio.CancelledError:
            await self.answers.wait()
            self.cleaned_up.set()
            raise ConnectionError("the connection was lost") from None


@pytest.fixture
def postgres(monkeypatch) -> HungPostgres:
    postgres = HungPostgres()
    monkeypatch.setattr(rebuild, "db", postgres)
    monkeypatch.setattr(rebuild, "REBUILD_QUERY_TIMEOUT_S", 0.01)
    return postgres


async def test_a_sum_that_never_got_a_connection_of_a_busy_pool_is_told_from_a_postgres_that_is_away(monkeypatch):
    # SK-MONEY-15: 30 sums of one tenant took every connection, and every other tenant's rebuild stopped for 30 s.
    class BusyPool(HungPostgres):
        @asynccontextmanager
        async def acquire(self, **_):
            await asyncio.Event().wait()
            yield

    pool = BusyPool()
    monkeypatch.setattr(rebuild, "db", pool)
    with pytest.raises(TokenSumTooSlow, match="every Postgres connection was in use"):
        await tokens()
    pool.get_max_size = lambda: 2  # it could open another, and does not get one
    with pytest.raises(TimeoutError) as failed:
        await tokens()
    assert not isinstance(failed.value, TokenSumTooSlow)


def tokens():
    return rebuild.tokens_in_log("t1", None, datetime.now(timezone.utc), within_s=0.01)


def dollars():
    return rebuild.spent_in_log(budget_scopes("t1", None, tenant_monthly_usd=None, tenant_daily_usd=None)[0])


@pytest.mark.parametrize("ask", [tokens, dollars])
async def test_a_sum_with_no_answer_ends_at_its_limit(postgres, ask):
    # It took 35 s: the limit, then the pool's 30 s command timeout for the clean-up.
    unhandled = []
    asyncio.get_running_loop().set_exception_handler(lambda loop, context: unhandled.append(context))
    with pytest.raises(TimeoutError, match="no answer from Postgres") as failed:
        await asyncio.wait_for(ask(), timeout=60)
    assert not isinstance(failed.value, TokenSumTooSlow)  # it had a connection: Postgres is what did not answer
    assert not postgres.cleaned_up.is_set()
    postgres.answers.set()
    await postgres.cleaned_up.wait()
    await asyncio.sleep(0)
    del failed  # its traceback holds the sum's task
    gc.collect()  # where asyncio reports an error nobody read
    assert unhandled == []


async def test_a_caller_that_leaves_does_not_wait_for_the_clean_up_either(postgres, monkeypatch):
    monkeypatch.setattr(rebuild, "REBUILD_QUERY_TIMEOUT_S", 600.0)
    call = asyncio.create_task(dollars())
    await asyncio.sleep(0.01)
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(call, timeout=60)
    assert not postgres.cleaned_up.is_set()
    postgres.answers.set()
    await postgres.cleaned_up.wait()


@pytest.mark.parametrize("within_s, at_least_ms, at_most_ms", [
    (1000.0, 800_000, 950_000),
    (0.0, 1, 1),  # the outbox took all the time: 0 would mean no limit
])
async def test_postgres_is_told_to_stop_a_sum_a_little_before_its_caller_does(postgres, within_s, at_least_ms,
                                                                              at_most_ms):
    # Else a slow sum looks like a Postgres that is away, and every tenant waits for it.
    call = asyncio.create_task(rebuild.tokens_in_log("t1", None, datetime.now(timezone.utc), within_s=within_s))
    for _ in range(100):
        await asyncio.sleep(0)
    call.cancel()
    await asyncio.gather(call, return_exceptions=True)
    postgres.answers.set()
    [limit] = postgres.told
    assert at_least_ms <= int(limit.removeprefix("SET LOCAL statement_timeout = ")) <= at_most_ms
