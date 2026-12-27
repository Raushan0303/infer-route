"""A counter is rebuilt from usage_log only once the outbox's rows are in it (app/budget/rebuild.py)."""
import asyncio
import gc

import pytest

from app.budget import rebuild
from app.budget.rebuild import WaitingRows
from app.gateway.usage_outbox import ReplayResult
from app.ratelimit.quota import TokenSumTooSlow

pytestmark = pytest.mark.asyncio

WROTE = ReplayResult(1, finished=True)
BUSY = ReplayResult(0, finished=False, busy=True)
REFUSED = ReplayResult(0, finished=False)


class Outbox:
    def __init__(self, *results: ReplayResult, rows: bool = True):
        self.rows = rows
        self.results = list(results)
        self.passes = 0

    def waiting(self) -> bool:
        return self.rows

    async def replay_pass(self) -> ReplayResult:
        self.passes += 1
        return self.results.pop(0)


async def written(outbox: Outbox) -> None:
    await WaitingRows(outbox.waiting, outbox.replay_pass).written()


async def test_an_empty_outbox_needs_no_pass():
    await written(Outbox(rows=False))


async def test_one_finished_pass_is_enough_though_rows_keep_coming_in():
    await written(Outbox(WROTE))  # a second pass would fail: a busy gateway's outbox is never seen empty


async def test_another_pass_is_waited_for(monkeypatch):
    slept = []

    async def sleep(seconds):
        slept.append(seconds)

    monkeypatch.setattr(asyncio, "sleep", sleep)
    outbox = Outbox(BUSY, BUSY, WROTE)
    await written(outbox)
    assert outbox.results == [] and slept == [rebuild._BUSY_WAIT_S] * 2


async def test_rows_that_cannot_be_written_are_an_error_not_a_short_sum():
    with pytest.raises(RuntimeError, match="could not be written"):
        await written(Outbox(BUSY, REFUSED))


async def test_another_pass_that_wrote_them_all_needs_none_after_it(monkeypatch):
    outbox = Outbox(BUSY)

    async def sleep(seconds):
        outbox.rows = False

    monkeypatch.setattr(asyncio, "sleep", sleep)
    await written(outbox)
    assert outbox.passes == 1


class SlowOutbox(Outbox):
    """Each pass waits to be let go."""

    def __init__(self, *results: ReplayResult):
        super().__init__(*results)
        self.go_on = asyncio.Event()
        self.running = asyncio.Event()

    async def replay_pass(self) -> ReplayResult:
        result = await super().replay_pass()
        self.running.set()
        await self.go_on.wait()
        await asyncio.sleep(0)  # Postgres takes the rows
        self.rows = bool(self.results)  # the last pass leaves none
        return result


async def test_callers_that_come_at_once_share_one_pass():
    # Each ran passes of its own: 300 callers made 25,000, and slowed the one that wrote (SK-MONEY-10).
    outbox = SlowOutbox(WROTE)
    rows = WaitingRows(outbox.waiting, outbox.replay_pass)
    callers = [asyncio.create_task(rows.written()) for _ in range(300)]
    await outbox.running.wait()
    outbox.go_on.set()
    await asyncio.gather(*callers)
    assert outbox.passes == 1


async def test_a_pass_under_way_is_not_enough_for_rows_that_came_in_since():
    outbox = SlowOutbox(WROTE, WROTE)
    rows = WaitingRows(outbox.waiting, outbox.replay_pass)
    first = asyncio.create_task(rows.written())
    await outbox.running.wait()
    later = [asyncio.create_task(rows.written()) for _ in range(50)]  # each has a row the pass did not claim
    await asyncio.sleep(0)
    outbox.go_on.set()
    await asyncio.gather(first, *later)
    assert outbox.passes == 2  # one more for all of them


async def test_a_pass_that_failed_before_a_caller_came_is_not_its_answer():
    outbox = Outbox(REFUSED, WROTE)
    rows = WaitingRows(outbox.waiting, outbox.replay_pass)
    with pytest.raises(RuntimeError):
        await rows.written()
    await rows.written()


async def test_a_caller_that_gives_up_does_not_stop_the_pass_for_the_others():
    outbox = SlowOutbox(WROTE)
    rows = WaitingRows(outbox.waiting, outbox.replay_pass)
    impatient, patient = asyncio.create_task(rows.written()), asyncio.create_task(rows.written())
    await outbox.running.wait()
    impatient.cancel()
    await asyncio.gather(impatient, return_exceptions=True)
    outbox.go_on.set()
    await patient
    assert outbox.passes == 1


class BrokenOutbox(SlowOutbox):
    async def replay_pass(self) -> ReplayResult:
        self.running.set()
        await self.go_on.wait()
        raise ConnectionError("Postgres is away")


async def test_a_pass_that_fails_or_is_stopped_once_every_caller_has_left_is_no_unread_error():
    unhandled = []
    asyncio.get_running_loop().set_exception_handler(lambda loop, context: unhandled.append(context))
    for stopped in (False, True):
        outbox = BrokenOutbox()
        rows = WaitingRows(outbox.waiting, outbox.replay_pass)
        caller = asyncio.create_task(rows.written())
        await outbox.running.wait()
        caller.cancel()
        await asyncio.gather(caller, return_exceptions=True)
        if stopped:
            rows._write.cancel()
        outbox.go_on.set()
        await asyncio.wait([rows._write])
        await asyncio.sleep(0)
        del rows, caller
        gc.collect()  # where asyncio reports an error nobody read
        assert unhandled == []


async def test_a_pass_that_never_ends_is_stopped(monkeypatch):
    # Nobody waits for it by then, and it holds the replay lock that every other pass needs.
    monkeypatch.setattr(rebuild, "REBUILD_QUERY_TIMEOUT_S", 0.01)
    outbox = SlowOutbox(WROTE)
    rows = WaitingRows(outbox.waiting, outbox.replay_pass)
    with pytest.raises(TimeoutError, match="not written in time"):
        await rows.written()
    await asyncio.wait([rows._write], timeout=60)
    assert rows._write.done()


class Pool:
    """asyncpg's counts, and nothing behind them."""

    def __init__(self, *, size: int, idle: int, most: int = 10):
        self.get_size, self.get_idle_size, self.get_max_size = (lambda: size), (lambda: idle), (lambda: most)


@pytest.mark.parametrize("pool, busy", [
    (Pool(size=10, idle=0), True),
    (Pool(size=10, idle=1), False),  # one was free: Postgres did not answer on it
    (Pool(size=9, idle=0), False),  # another could be opened, and was not: Postgres does not take connections
    (None, False),
])
async def test_rows_that_wait_for_a_busy_pool_do_not_say_that_postgres_is_away(monkeypatch, pool, busy):
    monkeypatch.setattr(rebuild, "REBUILD_QUERY_TIMEOUT_S", 0.01)
    monkeypatch.setattr(rebuild.db, "_pool", pool)
    outbox = SlowOutbox(WROTE)
    with pytest.raises(TimeoutError) as failed:
        await WaitingRows(outbox.waiting, outbox.replay_pass).written()
    assert isinstance(failed.value, TokenSumTooSlow) is busy


async def test_a_wait_ends_before_the_rebuild_it_is_part_of(monkeypatch):
    # At the same moment, the caller's own limit came first, and could not say whether the pool was busy.
    given = []
    monkeypatch.setattr(rebuild.asyncio, "timeout", lambda seconds: given.append(seconds) or asyncio.timeout_at(None))
    outbox = Outbox(WROTE)
    await written(outbox)
    assert given[0] == pytest.approx(rebuild.REBUILD_QUERY_TIMEOUT_S * 0.9)
