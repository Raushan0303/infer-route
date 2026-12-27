"""A ledger command whose reply is late: Redis ran it, or runs it later, and the gateway heard nothing (MONEY-N2).

Three refused $15 calls used to leave $45.01 spent on a $50 cap against a
true $0.01, so the next $20 call got a 402 for the rest of the month.
"""
import asyncio

import pytest
import pytest_asyncio

from app.budget.ledger import BudgetLedger, BudgetStoreUnavailable, budget_scopes
from app.core.redis_store import RedisUnavailable
from app.gateway.models import InferRouteMessage
from tests.budget.test_hold import chat, hold_for

pytestmark = pytest.mark.asyncio

CAP = 50.0


class LateRedis:
    """A Redis whose replies can be lost: the command runs (or waits to run), and the caller hears a timeout."""

    def __init__(self, redis):
        self._redis = redis
        self.lose_replies = False
        self.hold_back = False  # the command itself is stuck on its way: run_late() lets it through
        self.stuck: list = []
        self.refuse: Exception | None = None

    def register_script(self, source: str):
        script = self._redis.register_script(source)

        async def run(keys, args):
            if self.refuse is not None:
                raise self.refuse
            if self.hold_back:
                self.stuck.append(lambda: script(keys=keys, args=args))
                raise TimeoutError("no answer")
            result = await script(keys=keys, args=args)
            if self.lose_replies:
                raise TimeoutError("no answer")
            return result

        return run

    def pipeline(self):
        return self._redis.pipeline()

    async def ping(self):
        if self.refuse is not None:
            raise self.refuse
        return await self._redis.ping()

    async def mget(self, keys):
        return await self._redis.mget(keys)

    async def hexists(self, key, field):
        if self.refuse is not None:
            raise self.refuse
        return await self._redis.hexists(key, field)

    async def run_late(self) -> list:
        return [await command() for command in self.stuck]


@pytest.fixture
def late(redis) -> LateRedis:
    return LateRedis(redis)


async def ledger_on(late: LateRedis, **options) -> BudgetLedger:
    """A ledger in use (its scopes seen before), whose late closes wait for closed_late(), not for a clock."""
    ledger = BudgetLedger(late, **options)
    ledger.closing = asyncio.Event()
    ledger.late_closes._sleep = lambda seconds: ledger.closing.wait()
    await ledger.settle(scopes(), await ledger.reserve(scopes(), 0.01), 0.0)
    return ledger


@pytest_asyncio.fixture
async def ledger(late) -> BudgetLedger:
    return await ledger_on(late)


def scopes():
    """A capped month and day, and a key's own that is counted, not capped."""
    return budget_scopes("t-late", "key_1", tenant_monthly_usd=CAP, tenant_daily_usd=CAP)


async def balances(ledger: BudgetLedger) -> list[tuple[float, float]]:
    return [(b.spent_usd, b.reserved_usd) for b in await ledger.balances(scopes())]


async def closed_late(ledger: BudgetLedger) -> None:
    ledger.closing.set()
    await asyncio.wait_for(ledger.late_closes._worker, timeout=5)
    assert len(ledger.late_closes) == 0


async def test_refused_reserves_whose_replies_were_lost_are_given_back(ledger, late):
    late.lose_replies = True
    for _ in range(3):
        with pytest.raises(BudgetStoreUnavailable):
            await ledger.reserve(scopes(), 15.0)
    late.lose_replies = False
    assert (await balances(ledger))[0] == (0.0, 45.0)  # Redis took all three

    await closed_late(ledger)

    assert await balances(ledger) == [(0.0, 0.0)] * 4
    await ledger.reserve(scopes(), CAP)  # the whole cap is there


async def test_a_reserve_that_runs_after_it_was_given_back_holds_nothing(ledger, late):
    late.hold_back = True
    with pytest.raises(BudgetStoreUnavailable):
        await ledger.reserve(scopes(), 15.0)
    late.hold_back = False
    await closed_late(ledger)  # found nothing to give back: the reserve is still on its way

    assert await late.run_late() == [[3]]

    assert await balances(ledger) == [(0.0, 0.0)] * 4


async def test_a_reserve_cancelled_before_its_reply_is_given_back(ledger, late, redis, monkeypatch):
    held = asyncio.Event()
    run = ledger._reserve

    async def held_then_silent(keys, args):
        await run(keys, args)
        held.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(ledger, "_reserve", held_then_silent)
    call = asyncio.create_task(ledger.reserve(scopes(), 15.0))  # its client hangs up while it waits
    await held.wait()
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call
    assert (await balances(ledger))[0] == (0.0, 15.0)
    await closed_late(ledger)
    assert (await balances(ledger))[0] == (0.0, 0.0)


async def test_a_hold_that_expired_before_it_was_given_back_is_not_spent(late):
    ledger = await ledger_on(late, reservation_ttl_s=0.001)
    late.lose_replies = True
    with pytest.raises(BudgetStoreUnavailable):
        await ledger.reserve(scopes(), 15.0)
    late.lose_replies = False
    await asyncio.sleep(0.01)
    assert (await ledger.charge_expired(scopes()))[0] == 15_000_000_000  # presumed spent, as an expiry is
    await closed_late(ledger)
    assert (await balances(ledger))[0] == (0.0, 0.0)


async def test_a_reserve_the_breaker_kept_back_leaves_nothing_to_close(ledger, late):
    late.refuse = RedisUnavailable("ledger", 4.0)
    with pytest.raises(BudgetStoreUnavailable) as refused:
        await ledger.reserve(scopes(), 15.0)
    assert refused.value.retry_after_s == 4 and not refused.value.asked
    assert len(ledger.late_closes) == 0  # an outage of an hour must not queue every call refused in it


async def test_a_settle_whose_reply_was_lost_charges_the_call_once(ledger, late):
    reservation = await ledger.reserve(scopes(), 15.0)
    late.lose_replies = True
    with pytest.raises(BudgetStoreUnavailable):
        await ledger.settle(scopes(), reservation, 0.25)
    late.lose_replies = False
    await closed_late(ledger)
    assert await balances(ledger) == [(0.25, 0.0)] * 4


async def test_a_settle_that_never_ran_is_run_later_at_its_true_cost(ledger, late):
    reservation = await ledger.reserve(scopes(), 15.0)
    late.refuse = RedisUnavailable("ledger", 1.0)  # Redis went away during the call
    with pytest.raises(BudgetStoreUnavailable):
        await ledger.settle(scopes(), reservation, 0.25)
    late.refuse = None
    assert (await balances(ledger))[0] == (0.0, 15.0)
    await closed_late(ledger)
    assert await balances(ledger) == [(0.25, 0.0)] * 4  # the key's own counters too


async def test_a_settle_that_runs_after_its_retry_does_not_charge_twice(ledger, late):
    reservation = await ledger.reserve(scopes(), 15.0)
    late.hold_back = True
    with pytest.raises(BudgetStoreUnavailable):
        await ledger.settle(scopes(), reservation, 0.25)
    late.hold_back = False
    await closed_late(ledger)
    assert await late.run_late() == [0]
    assert await balances(ledger) == [(0.25, 0.0)] * 4


async def test_an_uncapped_settle_without_an_answer_is_not_tried_again(ledger, late):
    # Nothing in Redis says whether it ran, so trying again could charge it twice.
    late.lose_replies = True
    with pytest.raises(BudgetStoreUnavailable):
        await ledger.settle(scopes(), None, 0.25)
    assert len(ledger.late_closes) == 0


async def test_the_note_of_a_closed_reservation_does_not_last_for_ever(ledger, late, redis):
    late.lose_replies = True
    with pytest.raises(BudgetStoreUnavailable):
        await ledger.reserve(scopes(), 15.0)
    late.lose_replies = False
    [closed_key] = {scope.closed_key for scope in scopes()}
    await redis.zadd(closed_key, {"from last week|1": 1})
    await closed_late(ledger)
    assert await redis.zcard(closed_key) == 1  # this one; the old one is dropped
    assert 86_000 < await redis.ttl(closed_key) <= 86_400


async def test_a_close_is_kept_for_as_long_as_its_hold_can_be_found(late):
    # A hold is known for a day after it expires; the close of one Redis has forgotten could only find nothing.
    ledger = BudgetLedger(late, reservation_ttl_s=900)
    assert ledger.late_closes._keep_s == 900 + 86_400


async def test_a_holds_top_ups_are_given_back_too_when_the_settle_is_lost(ledger, late):
    hold = await hold_for(ledger, monthly_usd=5.0)
    for size in (20_000, 40_000):  # retrieved context made the request bigger, twice
        await hold.cover(chat().model_copy(update={"messages": [InferRouteMessage(role="user", content="x" * size)]}))
    late.refuse = RedisUnavailable("ledger", 1.0)
    await hold.settle(0.01)  # never raises: the reply is paid for
    late.refuse = None
    assert len(ledger.late_closes) == 3
    await closed_late(ledger)
    month = budget_scopes("t1", None, tenant_monthly_usd=5.0, tenant_daily_usd=None)[:1]
    [balance] = await ledger.balances(month)
    assert (balance.spent_usd, balance.reserved_usd) == (0.01, 0.0)


async def test_a_holds_top_ups_are_given_back_too_when_the_settle_is_cancelled(ledger, late, monkeypatch):
    # The cancel closed the first reservation late and forgot the top-ups: a $20 one was charged for a $0.01 call.
    hold = await hold_for(ledger, monthly_usd=5.0)
    for size in (20_000, 40_000):
        await hold.cover(chat().model_copy(update={"messages": [InferRouteMessage(role="user", content="x" * size)]}))
    settling = asyncio.Event()
    run = ledger._settle

    async def never_answered(keys, args):
        settling.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(ledger, "_settle", never_answered)

    async def call():
        async with hold:
            await hold.settle(0.01)

    serving = asyncio.create_task(call())
    await settling.wait()
    serving.cancel()  # anyio's shield stops anyio's cancels, not a task's own
    with pytest.raises(asyncio.CancelledError):
        await serving
    monkeypatch.setattr(ledger, "_settle", run)
    await closed_late(ledger)
    month = budget_scopes("t1", None, tenant_monthly_usd=5.0, tenant_daily_usd=None)[:1]
    [balance] = await ledger.balances(month)
    assert (balance.spent_usd, balance.reserved_usd) == (0.01, 0.0)
