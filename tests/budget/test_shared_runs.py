"""Rebuilds many calls wait for at once are done once, and one tenant's leaves room for the others' (SK-MONEY-15, 17, 19)."""
import asyncio
import gc

import pytest

from app.budget import shared_runs
from app.budget.shared_runs import SharedRuns, StillRunning, rebuilds_at_once
from app.core.config import settings
from tests.virtual_time import run_in_virtual_time

pytestmark = pytest.mark.asyncio
QUICK_S = shared_runs.QUICK_S  # as it is outside these tests


@pytest.fixture(autouse=True)
def no_run_is_slow(monkeypatch):
    """However loaded the machine is: a slow run starts again, and these tests count runs."""
    monkeypatch.setattr(shared_runs, "QUICK_S", 3600)


class Work:
    """A rebuild that waits to be let go, and what is under way."""

    def __init__(self):
        self.running: list[list[str]] = []
        self.done: list[list[str]] = []
        self.go_on = asyncio.Event()
        self.error: Exception | None = None

    async def __call__(self, counters: list[str]) -> int:
        self.running.append(counters)
        try:
            await self.go_on.wait()
        finally:
            self.running.remove(counters)
        self.done.append(counters)
        if self.error is not None:
            raise self.error
        return len(self.done)


def once_so_many_wait(runs: SharedRuns, callers: int) -> asyncio.Event:
    """Set when `callers` calls have come to `runs`: one that comes after a run is over starts another."""
    event, run, came = asyncio.Event(), runs.run, []

    async def counted(*args, **options):
        came.append(args)
        if len(came) == callers:
            event.set()
        return await run(*args, **options)

    runs.run = counted
    return event


async def turns(times: int = 20) -> None:
    for _ in range(times):
        await asyncio.sleep(0)


def start(runs: SharedRuns, counter: str, tenant: str = "t1", sum_of: str = "day") -> asyncio.Task:
    return asyncio.create_task(runs.run(counter, counter, tenant_id=tenant, sum_of=sum_of, within_s=60))


async def test_callers_of_one_counter_share_its_run_and_a_later_one_starts_the_next():
    work = Work()
    runs = SharedRuns(2, work)
    callers = [start(runs, "a") for _ in range(30)]
    await turns()
    assert work.running == [["a"]]
    callers.append(start(runs, "a"))  # it has begun, and is waited for all the same
    await turns()
    work.go_on.set()
    assert await asyncio.gather(*callers) == [1] * 31
    assert await start(runs, "a") == 2


async def test_counters_one_sum_covers_share_the_run_that_has_not_begun():
    # Each key's rebuild waited in the tenant's line for all the others': 32 of 40 capped calls got a 503 (SK-MONEY-17).
    work = Work()
    runs = SharedRuns(3, work)
    first = start(runs, "key-0")
    await turns()
    rest = [start(runs, f"key-{i}") for i in range(1, 40)]
    month = start(runs, "month", sum_of="month")
    other = start(runs, "key-0 of t2", "t2")
    await turns()
    assert work.running == [["key-0"], ["key-0 of t2"]]  # what has begun takes no more: its sum may be under way
    work.go_on.set()
    await asyncio.gather(first, *rest, month, other)
    assert work.done[2:] == [[f"key-{i}" for i in range(1, 40)], ["month"]]


async def test_a_tenant_has_one_run_at_a_time_and_all_have_so_many():
    work = Work()
    runs = SharedRuns(2, work)
    callers = [start(runs, f"{tenant}-{i}", tenant, sum_of=str(i)) for i in range(3)
               for tenant in ("big", "small", "third")]
    await turns()
    assert work.running == [["big-0"], ["small-0"]]
    work.go_on.set()
    await asyncio.gather(*callers)
    assert len(work.done) == 9
    assert len(runs._runs) == len(runs._not_begun) == len(runs._turns) == 0  # nothing is kept for what is done


async def test_what_the_run_raises_every_caller_gets():
    work = Work()
    work.error = ConnectionError("Redis")
    callers = [start(SharedRuns(1, work), "a") for _ in range(2)]
    await turns()
    work.go_on.set()
    assert [type(error) for error in await asyncio.gather(*callers, return_exceptions=True)] == [ConnectionError] * 2


async def test_a_caller_that_gives_up_leaves_the_run_to_the_next():
    unhandled = []
    asyncio.get_running_loop().set_exception_handler(lambda loop, context: unhandled.append(context))
    work = Work()
    work.error = ConnectionError("Redis")
    runs = SharedRuns(1, work)
    with pytest.raises(StillRunning, match="after 0.0 s"):
        await runs.run("a", "a", tenant_id="t1", sum_of="day", within_s=0.001)
    assert work.running == [["a"]]
    work.go_on.set()
    await turns()
    assert work.done == [["a"]]
    del runs, work  # its error's traceback holds the run
    gc.collect()  # where asyncio reports an error nobody read
    assert unhandled == []


async def test_a_run_that_is_cancelled_as_the_loop_closes_is_no_error():
    unhandled = []
    asyncio.get_running_loop().set_exception_handler(lambda loop, context: unhandled.append(context))
    runs = SharedRuns(1, Work())
    caller = start(runs, "a")
    await turns()
    runs._runs["a"].task.cancel()
    await asyncio.wait([caller])
    assert caller.cancelled() and unhandled == [] and runs._runs == {}


@pytest.mark.parametrize("at_once", [1, 2, 3])  # 2: a pool of 6 to 8 connections
async def test_slow_runs_never_hold_every_place(monkeypatch, at_once):
    # Eight tenants with 3 s sums took all three places: a small tenant's first call got a 503 after 10 s (SK-MONEY-19).
    monkeypatch.setattr(shared_runs, "QUICK_S", 0)
    slow = Work()
    slow_at_once = max(1, at_once - 1)

    async def work(counters: list[str]) -> str:
        if counters != ["small"]:
            await slow(counters)
        return "done"

    runs = SharedRuns(at_once, work)
    tenants = [start(runs, f"big-{i}", f"big-{i}") for i in range(8)]
    while len(slow.running) < slow_at_once:  # noqa: ASYNC110 - a list, with no event to wait on
        await asyncio.sleep(0)
    if at_once > 1:  # with one place there is none to keep
        assert await runs.run("small", "small", tenant_id="small", sum_of="day", within_s=30) == "done"
    await turns(50)
    assert slow.running == [[f"big-{i}"] for i in range(slow_at_once)]
    slow.go_on.set()
    assert await asyncio.gather(*tenants) == ["done"] * 8  # stopped once, and none of them lost


async def test_a_timeout_of_the_rebuild_itself_is_its_answer_not_a_slow_run():
    work = Work()
    work.error = TimeoutError("Postgres is away")
    work.go_on.set()
    with pytest.raises(TimeoutError, match="Postgres is away"):
        await start(SharedRuns(2, work), "a")
    assert work.done == [["a"]]


@pytest.mark.parametrize("connections, at_once", [(10, 3), (6, 2), (1, 1)])
async def test_rebuilds_of_one_kind_hold_a_third_of_the_pool(monkeypatch, connections, at_once):
    monkeypatch.setattr(settings, "postgres_pool_max_size", connections)
    assert rebuilds_at_once() == at_once


async def test_a_run_is_slow_after_a_quarter_of_a_second(monkeypatch):
    monkeypatch.setattr(shared_runs, "QUICK_S", QUICK_S)
    begun = []

    async def one_slow_run() -> None:
        loop = asyncio.get_running_loop()

        async def work(counters: list[str]) -> str:
            begun.append(loop.time())
            await asyncio.sleep(3)
            return "done"

        assert await start(SharedRuns(2, work), "a") == "done"

    await asyncio.to_thread(run_in_virtual_time, one_slow_run())  # a loop whose time only a wait moves
    first, again = begun
    assert again - first == pytest.approx(0.25)  # how long a small tenant's sum waits behind a big one's
