"""Rebuilds that many calls wait for at the same moment, done once for all of them.

After a Redis loss every call of a tenant finds the same counters missing. Each
used to sum usage_log for itself: 30 first calls of one tenant with a slow sum
took every connection of the Postgres pool, and no other tenant's counter
could be rebuilt (SK-MONEY-15).
"""
import asyncio
from collections.abc import Awaitable, Callable, Hashable
from typing import Generic, TypeVar
from weakref import WeakValueDictionary

from app.core.config import settings
from app.observability.logs import start_outside_request

Counter = TypeVar("Counter")
Result = TypeVar("Result")

# A run that takes longer is stopped and starts again among the slow ones, which never have every place. A small
# tenant's sum takes milliseconds: behind a big one's it waits this long, not for seconds (SK-MONEY-19).
QUICK_S = 0.25


def rebuilds_at_once() -> int:
    """How many Postgres connections rebuilds of one kind (token quotas, or dollar ledgers) may hold: a third of the pool.

    Slow sums then never take them all: usage rows, which a rebuild waits for, are written through the same pool.
    """
    return max(1, settings.postgres_pool_max_size // 3)


class StillRunning(TimeoutError):
    """The caller waited as long as it may. The run goes on without it."""


class _Run(Generic[Counter, Result]):
    """One rebuild of counters that one query can sum."""

    def __init__(self, tenant_id: str, sum_of: Hashable):
        self.tenant_id = tenant_id
        self.sum_of = sum_of
        self.counters: dict[str, Counter] = {}  # by name
        self.task: asyncio.Task[Result]


class SharedRuns(Generic[Counter, Result]):
    """Runs `rebuild` for the counters that calls wait for: one run per tenant at a time, and `at_once` in all.

    A run is one sum of usage_log. Counters that one query can sum (`sum_of`:
    a tenant's keys over one month, say) share a run that has not begun yet,
    and a call whose counter is in a run already waits for that one. So 40
    keys of a tenant cost one or two sums and not 40, and the tenant's own
    month is summed once, not again for every key (SK-MONEY-17).

    The whole rebuild is what is shared, never the sum alone: a sum is only
    right together with what its counter had just before it began.
    """

    def __init__(self, at_once: int, rebuild: Callable[[list[Counter]], Awaitable[Result]]):
        self._rebuild = rebuild
        self._places = asyncio.Semaphore(at_once)
        self._slow = asyncio.Semaphore(max(1, at_once - 1))
        self._turns: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()  # tenant -> held by its run
        self._runs: dict[str, _Run[Counter, Result]] = {}  # a counter's name -> the run it is in
        self._not_begun: dict[tuple[str, Hashable], _Run[Counter, Result]] = {}  # the runs that still take counters

    async def run(self, name: str, counter: Counter, *, tenant_id: str, sum_of: Hashable, within_s: float) -> Result:
        """Return what the run that rebuilds the counter called `name` returned, or raise what it raised.

        Raises StillRunning after `within_s`. A caller that gives up, or is
        cancelled, leaves the run to the others, and to the calls after it.
        """
        run = self._runs.get(name) or self._join(name, counter, tenant_id, sum_of)
        await asyncio.wait([run.task], timeout=within_s)
        if not run.task.done():
            raise StillRunning(f"still waiting for usage_log after {within_s:.1f} s")
        return run.task.result()

    def _join(self, name: str, counter: Counter, tenant_id: str, sum_of: Hashable) -> _Run[Counter, Result]:
        run = self._not_begun.get((tenant_id, sum_of))
        if run is None:
            run = self._not_begun[tenant_id, sum_of] = self._start(tenant_id, sum_of)
        run.counters[name] = counter
        self._runs[name] = run
        return run

    def _start(self, tenant_id: str, sum_of: Hashable) -> _Run[Counter, Result]:
        run: _Run[Counter, Result] = _Run(tenant_id, sum_of)
        run.task = start_outside_request(self._in_turn(run))
        run.task.add_done_callback(lambda _: self._forget(run))
        return run

    async def _in_turn(self, run: _Run[Counter, Result]) -> Result:
        turn = self._turns.setdefault(run.tenant_id, asyncio.Lock())  # gone once no run of the tenant holds it
        async with turn:  # its turn first: a tenant's runs wait for one place, not for all of them
            async with self._places:
                del self._not_begun[run.tenant_id, run.sum_of]
                counters = list(run.counters.values())
                try:
                    async with asyncio.timeout(QUICK_S) as quick:
                        return await self._rebuild(counters)
                except TimeoutError:
                    if not quick.expired():
                        raise
            async with self._slow, self._places:
                return await self._rebuild(counters)

    def _forget(self, run: _Run[Counter, Result]) -> None:
        for name in run.counters:
            del self._runs[name]
        if not run.task.cancelled():
            run.task.exception()  # nobody may be left to read it
