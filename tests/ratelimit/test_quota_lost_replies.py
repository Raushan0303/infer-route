"""A quota command whose reply is late: Redis ran it, or runs it later, and the gateway heard nothing (MONEY-N2).

A refused call used to keep its whole bound counted against the tenant until
the window ended, and its hold told every refused call after it "retry in 15 s".
"""
import asyncio

import pytest
import pytest_asyncio

from app.core.config import settings
from app.core.redis_store import RedisUnavailable
from app.ratelimit import quota as quota_module
from app.ratelimit.outage import LimitsUnavailable
from app.ratelimit.quota import QuotaEnforcer
from tests.budget.test_lost_replies import LateRedis

pytestmark = pytest.mark.asyncio

LIMIT = 1000


@pytest.fixture
def late(redis) -> LateRedis:
    return LateRedis(redis)


@pytest.fixture
def quota(late) -> QuotaEnforcer:
    """Its late closes wait for closed_late(), not for a clock."""
    quota = QuotaEnforcer(late)
    quota.closing = asyncio.Event()
    quota.late_closes._sleep = lambda seconds: quota.closing.wait()
    return quota


async def reserve(quota, tokens: int):
    return await quota.reserve("t1", tokens, daily_limit=LIMIT, on_outage="closed")


async def closed_late(quota) -> None:
    quota.closing.set()
    await asyncio.wait_for(quota.late_closes._worker, timeout=5)
    assert len(quota.late_closes) == 0


async def counted(quota, redis) -> list[int]:
    period = quota._period("t1")
    return [int(count or 0) for count in await redis.mget(period.counters)]


async def in_flight(quota, redis) -> list[int]:
    return [await redis.zcard(key) for key in quota._period("t1").holds]


async def test_refused_reserves_whose_replies_were_lost_are_given_back(quota, late, redis):
    late.lose_replies = True
    for _ in range(3):
        with pytest.raises(LimitsUnavailable):
            await reserve(quota, 300)
    late.lose_replies = False
    assert await counted(quota, redis) == [900, 900]  # Redis took all three

    await closed_late(quota)

    assert await counted(quota, redis) == [0, 0]
    assert await in_flight(quota, redis) == [0, 0]
    allowed, _ = await reserve(quota, LIMIT)
    assert allowed.allowed


async def test_a_reserve_that_runs_after_it_was_given_back_holds_nothing(quota, late, redis):
    late.hold_back = True
    with pytest.raises(LimitsUnavailable):
        await reserve(quota, 300)
    late.hold_back = False
    await closed_late(quota)  # found nothing to give back: the reserve is still on its way

    assert await late.run_late() == [[3]]

    assert await counted(quota, redis) == [0, 0]


async def test_a_reserve_cancelled_before_its_reply_is_given_back(quota, redis, monkeypatch):
    held = asyncio.Event()
    run = quota._reserve

    async def held_then_silent(keys, args):
        await run(keys, args)
        held.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(quota, "_reserve", held_then_silent)
    call = asyncio.create_task(reserve(quota, 300))  # its client hangs up while it waits
    await held.wait()
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call
    assert await counted(quota, redis) == [300, 300]
    await closed_late(quota)
    assert await counted(quota, redis) == [0, 0]


async def test_a_reserve_the_breaker_kept_back_leaves_nothing_to_close(quota, late):
    late.refuse = RedisUnavailable("ledger", 4.0)
    with pytest.raises(LimitsUnavailable):
        await reserve(quota, 300)
    assert len(quota.late_closes) == 0  # an outage of an hour must not queue every call refused in it


async def test_a_settle_whose_reply_was_lost_counts_the_call_once(quota, late, redis):
    _, hold = await reserve(quota, 300)
    late.lose_replies = True
    await hold.settle(20)  # never raises: the reply is paid for
    late.lose_replies = False
    await closed_late(quota)
    assert await counted(quota, redis) == [20, 20]


async def test_a_settle_that_never_ran_is_run_later_at_its_true_use(quota, late, redis):
    _, hold = await reserve(quota, 300)
    late.refuse = RedisUnavailable("ledger", 1.0)  # Redis went away during the call
    await hold.settle(20)
    late.refuse = None
    assert await counted(quota, redis) == [300, 300]
    await closed_late(quota)
    assert await counted(quota, redis) == [20, 20]


async def test_a_settle_that_runs_after_its_retry_does_not_count_twice(quota, late, redis):
    _, hold = await reserve(quota, 300)
    late.hold_back = True
    await hold.settle(20)
    late.hold_back = False
    await closed_late(quota)
    assert await late.run_late() == [0]
    assert await counted(quota, redis) == [20, 20]


async def test_a_cancelled_settle_is_run_later(quota, redis, monkeypatch):
    _, hold = await reserve(quota, 300)
    run, asked = quota._settle, asyncio.Event()

    async def silent(keys, args):
        asked.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(quota, "_settle", silent)
    settling = asyncio.create_task(hold.settle(20))
    await asked.wait()
    settling.cancel()
    with pytest.raises(asyncio.CancelledError):
        await settling
    monkeypatch.setattr(quota, "_settle", run)
    await closed_late(quota)
    assert await counted(quota, redis) == [20, 20]


async def test_a_hold_evicted_from_one_window_is_still_closed_in_the_other(quota, late, redis):
    _, hold = await reserve(quota, 300)
    late.refuse = RedisUnavailable("ledger", 1.0)
    await hold.settle(20)
    late.refuse = None
    await redis.delete(quota._period("t1").holds[0])
    await closed_late(quota)
    assert (await counted(quota, redis))[1] == 20


async def test_a_call_redis_forgot_while_it_ran_still_counts_what_it_used(quota, redis):
    _, hold = await reserve(quota, 300)
    await redis.delete(*await redis.keys("quota:*"))
    await hold.settle(20)
    assert await counted(quota, redis) == [20, 20]


async def test_a_hold_settles_once(quota, redis):
    _, hold = await reserve(quota, 300)
    await hold.settle(20)
    await hold.settle(20)  # a handler's clean-up after the reply was accounted for: its entry is gone by now
    assert await counted(quota, redis) == [20, 20]


async def test_a_hold_lives_as_long_as_a_budgets_and_its_late_close_a_day_longer(quota, redis):
    ttl_ms = settings.budget_reservation_ttl_s * 1000

    async def now_ms() -> int:
        seconds, micros = await redis.time()
        return int(seconds) * 1000 + int(micros) // 1000

    before = await now_ms()
    await reserve(quota, 300)
    after = await now_ms()
    for holds in quota._period("t1").holds:
        [(_, expires_ms)] = await redis.zrange(holds, 0, -1, withscores=True)
        assert before + ttl_ms <= expires_ms <= after + ttl_ms
    assert quota.late_closes._keep_s == settings.budget_reservation_ttl_s + 86_400


async def expire_holds(quota, redis, *, ago_ms: int = 1) -> None:
    """Move every hold's expiry into the past, as the clock would."""
    seconds, micros = await redis.time()
    then = int(seconds) * 1000 + int(micros) // 1000 - ago_ms
    for key in quota._period("t1").holds:
        for member in await redis.zrange(key, 0, -1):
            await redis.zadd(key, {member: then})


async def test_a_hold_nobody_settled_expires_out_of_flight_and_stays_counted(quota, redis):
    # A process that died with the call out: its tokens may have been used, and nobody will settle them in seconds.
    _, hold = await reserve(quota, 600)
    refused, _ = await reserve(quota, 600)
    assert refused.held_by_calls_in_flight

    await expire_holds(quota, redis)

    refused, _ = await reserve(quota, 600)
    assert not refused.allowed and not refused.held_by_calls_in_flight
    assert await counted(quota, redis) == [600, 600]

    await hold.settle(50)  # slow, not dead: what it used replaces what was presumed
    assert await counted(quota, redis) == [50, 50]


async def test_holds_that_expired_a_day_ago_are_forgotten(quota, redis):
    await reserve(quota, 100)
    await expire_holds(quota, redis, ago_ms=86_400_000 + 1000)
    await reserve(quota, 100)
    assert await in_flight(quota, redis) == [1, 1]
    assert await counted(quota, redis) == [200, 200]


async def test_every_key_a_hold_writes_expires(quota, late, redis):
    late.lose_replies = True
    with pytest.raises(LimitsUnavailable):
        await reserve(quota, 100)
    late.lose_replies = False
    await closed_late(quota)
    await reserve(quota, 100)
    keys = await redis.keys("quota:*")
    assert {key.rsplit(":", 1)[1] for key in keys} >= {"holds", "closed", "epoch"}
    assert [key for key in keys if await redis.ttl(key) < 0] == []


async def used_in_an_outage(quota, late, tokens: int) -> None:
    """A call served from this process's own counters while Redis is away; usage_log has its row."""
    late.refuse = RedisUnavailable("ledger", 1.0)
    _, hold = await quota.reserve("t1", tokens, daily_limit=LIMIT, on_outage="local")
    await hold.settle(tokens)
    quota.logged += tokens
    late.refuse = None


@pytest_asyncio.fixture
async def logged(late, monkeypatch) -> QuotaEnforcer:
    """One whose counters Redis has whole, and with a usage_log to rebuild them from. hand_in() is called by the test."""
    async def log(tenant_id, key_id, since) -> int:
        return quota.logged

    monkeypatch.setattr(quota_module, "_ROW_FOLLOWS_S", 0)
    quota = QuotaEnforcer(late, token_log=log)
    quota.logged = 0
    quota.outage_use._sleep = lambda seconds: asyncio.Event().wait()
    await (await reserve(quota, 0))[1].settle(0)
    return quota


async def test_an_outages_use_is_added_once_however_many_replies_are_lost(logged, late, redis):
    # Each lost reply added the same tokens again: 500 used read as 1,500, for the day and the month.
    await used_in_an_outage(logged, late, 500)
    late.lose_replies = True
    for _ in range(2):
        with pytest.raises(TimeoutError):
            await logged._hand_in_outage_use()
    late.lose_replies = False
    await used_in_an_outage(logged, late, 30)  # more use before Redis's answers come through
    await logged._hand_in_outage_use()
    await reserve(logged, 0)
    assert await counted(logged, redis) == [530, 530]


async def test_an_outages_use_that_arrives_after_its_retry_adds_nothing(logged, late, redis):
    await used_in_an_outage(logged, late, 500)
    late.hold_back = True
    with pytest.raises(TimeoutError):
        await logged._hand_in_outage_use()
    late.hold_back = False
    await logged._hand_in_outage_use()
    await reserve(logged, 0)
    assert await counted(logged, redis) == [500, 500]
    await late.run_late()
    await reserve(logged, 0)
    assert await counted(logged, redis) == [500, 500]


async def test_an_outages_use_survives_a_hand_in_that_is_cut_off(logged, late, redis):
    await used_in_an_outage(logged, late, 500)
    sending = asyncio.Event()
    run = logged._hand_in

    async def never_sent(keys, args):
        sending.set()
        await asyncio.Event().wait()

    logged._hand_in = never_sent
    hand_in = asyncio.create_task(logged._hand_in_outage_use())
    await sending.wait()
    hand_in.cancel()
    with pytest.raises(asyncio.CancelledError):
        await hand_in
    logged._hand_in = run
    await logged._hand_in_outage_use()
    await reserve(logged, 0)
    assert await counted(logged, redis) == [500, 500]


async def test_calls_at_once_all_see_an_outages_use_before_and_after_it_is_handed_in(logged, late, redis):
    await used_in_an_outage(logged, late, 900)
    refused = await asyncio.gather(reserve(logged, 200), logged._hand_in_outage_use(), reserve(logged, 200))
    assert not refused[0][0].allowed and not refused[2][0].allowed
    assert not (await reserve(logged, 200))[0].allowed
    assert await counted(logged, redis) == [900, 900]
