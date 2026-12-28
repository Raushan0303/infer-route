"""An operator lowers a counter that is too high: to usage_log, plus the holds of calls still running."""
from dataclasses import replace
from datetime import datetime, timezone

import pytest

from app.budget.ledger import BudgetLedger, to_nanos
from app.budget.reset import ResetOvertaken, SpendCounter, TokenCounter, plan_reset, spend_scopes
from app.ratelimit.quota import QuotaEnforcer, quota_counters

pytestmark = pytest.mark.asyncio

SCOPES = [replace(scope, cap_usd=1000.0) for scope in spend_scopes("t-reset", [])]


class Dollars:
    """The tenant's month in the ledger, and what usage_log has for it."""

    def __init__(self, redis):
        self.redis = redis
        self.ledger = BudgetLedger(redis, spend_log=self.in_log)
        self.logged = 0.0

    async def in_log(self, scope):
        return to_nanos(self.logged)

    def counter(self):
        return SpendCounter(self.redis, SCOPES[0], self.in_log)

    async def hold(self, usd: float):
        return await self.ledger.reserve(SCOPES, usd)

    async def settle(self, hold, usd: float) -> None:
        await self.ledger.settle(SCOPES, hold, usd)

    async def state(self) -> tuple[float, float]:
        """(counted in all, of which held)"""
        balance = (await self.ledger.balances(SCOPES))[0]
        return balance.spent_usd + balance.reserved_usd, balance.reserved_usd

    def held_keys(self):
        return [SCOPES[0].pending_key]


class Tokens:
    """The tenant's month in its token quota, and what usage_log has for it."""

    def __init__(self, redis):
        self.redis = redis
        self.quota = QuotaEnforcer(redis, token_log=self.in_log)
        self.logged = 0

    async def in_log(self, tenant_id, key_id, since):
        return self.logged

    def counter(self):
        return TokenCounter(self.redis, quota_counters("t-reset", None)[1], self.in_log)

    async def hold(self, tokens: int):
        return (await self.quota.reserve("t-reset", tokens, daily_limit=10**6, on_outage="closed"))[1]

    async def settle(self, hold, tokens: int) -> None:
        await hold.settle(tokens)

    async def state(self) -> tuple[int, int]:
        [_, month] = quota_counters("t-reset", None)
        held = [int(hold.split("|")[1]) for hold in await self.redis.zrange(month.holds_key, 0, -1)]
        return (await self.quota.used("t-reset"))[1], sum(held)

    def held_keys(self):
        return [quota_counters("t-reset", None)[1].holds_key]


@pytest.fixture(params=[Dollars, Tokens])
def book(request, redis):
    return request.param(redis)


async def no_wait(seconds: float) -> None:
    pass


async def reset(book, *, meanwhile=no_wait) -> dict:
    [plan] = await plan_reset([book.counter()], wait_s=5, sleep=meanwhile)
    return await plan.apply()


async def expire_holds(book) -> None:
    seconds, _ = await book.redis.time()
    for key in book.held_keys():
        for member in await book.redis.zrange(key, 0, -1):
            await book.redis.zadd(key, {member: int(seconds) * 1000 - 1000})


async def test_a_counter_above_the_log_comes_down_to_it_and_keeps_running_calls_held(book):
    await book.settle(await book.hold(45), 45)  # charged for calls that were never made
    running = await book.hold(15)
    book.logged = 10

    done = await reset(book)

    assert await book.state() == (25, 15)
    assert (done["before"], done["usage_log"], done["after"], done["held_by_running_calls"]) == (60, 10, 25, 15)
    await book.settle(running, 2)
    assert await book.state() == (12, 0)


async def test_a_counter_below_the_log_goes_up_to_it(book):
    await book.settle(await book.hold(5), 5)
    book.logged = 30
    await reset(book)
    assert await book.state() == (30, 0)


async def test_what_settles_while_the_log_is_read_is_added(book):
    # Its row may still be on its way to usage_log: the log's sum alone would lose it.
    running = await book.hold(15)
    book.logged = 10

    async def a_call_settles(seconds):
        assert seconds == 5
        await book.settle(running, 3)

    await reset(book, meanwhile=a_call_settles)
    assert await book.state() == (13, 0)


async def test_a_counter_a_call_rebuilds_while_the_log_is_read_is_left_alone(book):
    # What the rebuild gave it passed for calls that settled meanwhile: 900 used read as 1,800.
    book.logged = 900

    async def a_call_comes(seconds):
        await book.settle(await book.hold(1), 0)

    with pytest.raises(ResetOvertaken, match="Run the reset again"):
        await reset(book, meanwhile=a_call_comes)
    assert await book.state() == (900, 0)
    book.logged = 800
    await reset(book)
    assert await book.state() == (800, 0)


async def test_a_reconciliation_that_raises_nothing_does_not_stop_a_reset(redis):
    book = Dollars(redis)
    await book.settle(await book.hold(45), 45)
    book.logged = 10

    async def the_nightly_check_finds_it_equal(seconds):
        await book.ledger.raise_to_log([(SCOPES[0], to_nanos(45))])

    await reset(book, meanwhile=the_nightly_check_finds_it_equal)
    assert await book.state() == (10, 0)


async def test_an_expired_hold_is_dropped_and_its_late_settle_counts_what_it_used(book):
    slow = await book.hold(40)
    await expire_holds(book)
    book.logged = 10
    await reset(book)
    assert await book.state() == (10, 0)
    await book.settle(slow, 4)
    assert await book.state() == (14, 0)


async def test_a_hold_that_expires_while_the_log_is_read_is_no_spend(book):
    await book.hold(40)
    book.logged = 10

    async def expire(seconds):
        await expire_holds(book)
        await book.hold(1)  # a reservation charges the expired one, as spent

    await reset(book, meanwhile=expire)
    assert await book.state() == (11, 1)


async def test_a_plan_changes_nothing(book):
    await book.settle(await book.hold(45), 45)
    book.logged = 10
    [plan] = await plan_reset([book.counter()], wait_s=0, sleep=no_wait)
    assert plan.to_dict() == {"counter": book.counter().name, "before": 45, "usage_log": 10}
    assert await book.state() == (45, 0)


async def test_a_reset_counter_is_whole_and_expires(book, redis):
    # Marked as rebuilt: the next call reads no log, and a later loss of the counter is noticed.
    book.logged = 10
    await reset(book)
    name = book.counter().name
    assert await redis.ttl(name) > 0
    [epoch] = await redis.keys("*:epoch")
    seconds, _ = await redis.time()
    lives_until_s = int(await redis.hget(epoch, name)) / 1000
    assert abs(lives_until_s - int(seconds) - await redis.ttl(name)) < 60


async def test_a_reset_of_a_tenant_redis_never_saw_leaves_nothing_for_ever(book, redis):
    await reset(book)
    assert [key for key in await redis.keys("*t-reset*") if await redis.ttl(key) < 0] == []


async def test_the_log_is_asked_for_tokens_since_the_window_began(redis):
    asked = []

    async def tokens_in_log(tenant_id, key_id, since):
        asked.append((tenant_id, key_id, since))
        return 0

    today, month = quota_counters("t-reset", "key_a")
    for counter in (today, month):
        await TokenCounter(redis, counter, tokens_in_log).in_log()
    midnight = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    assert asked == [("t-reset", "key_a", midnight), ("t-reset", "key_a", midnight.replace(day=1))]


async def test_a_tenants_scopes_are_its_own_and_each_keys_once():
    scopes = spend_scopes("t1", ["key_a", "key_b"])
    assert [(scope.key_id, scope.period) for scope in scopes] == [
        (key, period) for key in (None, "key_a", "key_b") for period in ("month", "day")]


async def test_the_operator_reads_whole_nano_dollars_however_large_the_amount(redis):
    book = Dollars(redis)
    book.logged = 335850.576915355
    [plan] = await plan_reset([book.counter()], wait_s=0)
    assert plan.to_dict()["usage_log"] == 335850.576915355  # not 335850.5769153551
