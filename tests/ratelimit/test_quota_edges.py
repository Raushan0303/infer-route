"""The token quota to the token and the second: exact fits, the numbers a 429 carries, and when it resets (Q-03).

A 429 quota_exceeded tells the caller daily_remaining, monthly_remaining, reset_at, retry_at and whether
waiting for calls in flight is enough, and Retry-After says how long to wait. ci/mutate.py planted bugs in
each of those, and in the boundaries of a fit, and the suite let them through: these tests fail on them.
Time is frozen inside app/ratelimit/quota.py only (its `datetime` and `time`), so the counters' keys and
every reset are those of a known instant.
"""
from datetime import datetime, timezone
from types import SimpleNamespace

import fakeredis
import pytest

from app.ratelimit import quota as quota_module
from app.ratelimit.outage import LimitsUnavailable
from app.ratelimit.quota import UNLIMITED, QuotaEnforcer
from tests.ratelimit.test_outage_modes import Switchable

DAY = 86_400


def freeze(monkeypatch, at: datetime) -> int:
    """Make `at` the time inside quota.py; its unix seconds."""
    class Frozen(datetime):
        @classmethod
        def now(cls, tz=None):
            return at

    monkeypatch.setattr(quota_module, "datetime", Frozen)
    monkeypatch.setattr(quota_module, "time", SimpleNamespace(time=lambda: at.timestamp()))
    return int(at.timestamp())


JUNE_15_NOON = datetime(2026, 6, 15, 12, 0, tzinfo=timezone.utc)
TO_MIDNIGHT = 12 * 3600
TO_JULY = 15 * DAY + 12 * 3600


@pytest.fixture
def redis():
    return fakeredis.FakeAsyncRedis(decode_responses=True)


@pytest.fixture
def quota(redis):
    return QuotaEnforcer(redis)


@pytest.fixture
def frozen(monkeypatch) -> int:
    return freeze(monkeypatch, JUNE_15_NOON)


async def counters(quota, scope: str, *, daily: int, monthly: int) -> None:
    """Set a scope's counters directly: a day and a month that disagree, as on any day after the 1st."""
    period = quota._period(scope)
    redis = getattr(quota._redis, "redis", quota._redis)  # Switchable wraps a fakeredis
    await redis.set(period.daily_key, daily)
    await redis.set(period.monthly_key, monthly)


# --- when it resets -------------------------------------------------------------------------------

@pytest.mark.parametrize("at, to_midnight, to_next_month", [
    (datetime(2026, 12, 31, 23, 0, tzinfo=timezone.utc), 3600, 3600),  # the year turns too
    (JUNE_15_NOON, TO_MIDNIGHT, TO_JULY),
    (datetime(2026, 6, 16, 0, 0, tzinfo=timezone.utc), DAY, 15 * DAY),  # on midnight: the next one
], ids=["new-years-eve", "mid-june", "on-midnight"])
def test_a_window_resets_at_utc_midnight_and_on_the_first_of_the_month(monkeypatch, quota, at, to_midnight,
                                                                        to_next_month):
    freeze(monkeypatch, at)
    assert quota._seconds_until_midnight_utc() == to_midnight
    assert quota._seconds_until_next_month_utc() == to_next_month


# --- what fits --------------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_a_call_that_exactly_fills_the_month_fits_and_one_token_more_does_not(quota, frozen):
    await counters(quota, "t1", daily=0, monthly=900)
    result, hold = await quota.reserve("t1", 100, daily_limit=UNLIMITED, monthly_limit=1000)
    assert result.allowed and hold is not None
    result, hold = await quota.reserve("t1", 1, daily_limit=UNLIMITED, monthly_limit=1000)
    assert not result.allowed and hold is None


@pytest.mark.asyncio
@pytest.mark.parametrize("window", ["daily", "monthly"])
async def test_a_scope_at_its_limit_takes_nothing_more_not_even_a_call_of_no_tokens(quota, frozen, window):
    limits = {"daily_limit": 1000, "monthly_limit": UNLIMITED} if window == "daily" else \
        {"daily_limit": UNLIMITED, "monthly_limit": 1000}
    await counters(quota, "t1", daily=1000 if window == "daily" else 0, monthly=1000)
    result, hold = await quota.reserve("t1", 0, **limits)
    assert not result.allowed and hold is None


@pytest.mark.asyncio
@pytest.mark.parametrize("window", ["daily", "monthly"])
async def test_the_last_token_of_a_window_is_still_let_in(quota, frozen, window):
    limits = {"daily_limit": 1000, "monthly_limit": UNLIMITED} if window == "daily" else \
        {"daily_limit": UNLIMITED, "monthly_limit": 1000}
    await counters(quota, "t1", daily=999 if window == "daily" else 0, monthly=999)
    result, hold = await quota.reserve("t1", 1, **limits)
    assert result.allowed and hold is not None


@pytest.mark.asyncio
async def test_a_held_calls_result_counts_the_room_before_it(quota, frozen):
    result, hold = await quota.reserve("t1", 600, daily_limit=2000, monthly_limit=1000)
    assert result.allowed and hold is not None
    assert (result.daily_remaining, result.monthly_remaining) == (2000, 1000)


# --- what a refusal says ----------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_a_refusal_carries_the_room_left_and_the_reset_of_the_window_that_is_short(quota, frozen):
    await counters(quota, "t1", daily=950, monthly=1950)
    result, hold = await quota.reserve("t1", 100, daily_limit=1000, monthly_limit=5000)
    assert hold is None
    assert (result.allowed, result.daily_remaining, result.monthly_remaining) == (False, 50, 3050)
    assert (result.exceeds_limit, result.held_by_calls_in_flight) == (False, False)
    assert result.reset_at == frozen + TO_MIDNIGHT  # the day is short: tomorrow
    assert (result.retry_after_s, result.retry_at) == (TO_MIDNIGHT, frozen + TO_MIDNIGHT)


@pytest.mark.asyncio
async def test_a_scope_past_its_limit_has_nothing_left_not_less_than_nothing(quota, frozen):
    await counters(quota, "t1", daily=1200, monthly=1200)  # a call may use more than it held
    result, _ = await quota.reserve("t1", 10, daily_limit=1000, monthly_limit=1100)
    assert (result.daily_remaining, result.monthly_remaining) == (0, 0)


@pytest.mark.asyncio
async def test_a_refusal_resets_with_the_month_only_when_the_month_is_what_is_short(quota, frozen):
    # The day refuses; the month would have room for exactly this call: tomorrow, not next month.
    await counters(quota, "t1", daily=450, monthly=800)
    result, _ = await quota.reserve("t1", 200, daily_limit=500, monthly_limit=1000)
    assert not result.allowed and result.reset_at == frozen + TO_MIDNIGHT
    # The month is full: next month, whatever the day has.
    await counters(quota, "t2", daily=0, monthly=1000)
    result, _ = await quota.reserve("t2", 0, daily_limit=500, monthly_limit=1000)
    assert not result.allowed and result.reset_at == frozen + TO_JULY


@pytest.mark.asyncio
@pytest.mark.parametrize("window", ["daily", "monthly"])
async def test_a_call_as_large_as_the_whole_window_is_a_wait_not_a_400(quota, frozen, window):
    # It fits once the window resets: a 429 to wait for, not a 400 request_exceeds_quota.
    limits = {"daily_limit": 1000, "monthly_limit": UNLIMITED} if window == "daily" else \
        {"daily_limit": UNLIMITED, "monthly_limit": 1000}
    await counters(quota, "t1", daily=1, monthly=1)
    result, _ = await quota.reserve("t1", 1000, **limits)
    assert (result.allowed, result.exceeds_limit) == (False, False)


@pytest.mark.asyncio
@pytest.mark.parametrize("window", ["daily", "monthly"])
async def test_a_call_that_fits_exactly_once_the_calls_in_flight_settle_is_told_to_wait_for_them(quota, frozen,
                                                                                                  window):
    limits = {"daily_limit": 1000, "monthly_limit": UNLIMITED} if window == "daily" else \
        {"daily_limit": UNLIMITED, "monthly_limit": 1000}
    await counters(quota, "t1", daily=300, monthly=300)
    _, in_flight = await quota.reserve("t1", 400, **limits)
    result, hold = await quota.reserve("t1", 700, **limits)
    assert hold is None and not result.allowed
    assert result.held_by_calls_in_flight  # 300 used + 700 = 1,000: fits once the 400 in flight settle
    assert result.retry_after_s == quota_module.HELD_RETRY_AFTER_S
    await in_flight.release()


@pytest.mark.asyncio
async def test_while_redis_is_away_a_local_refusal_carries_this_processs_counts(monkeypatch):
    freeze(monkeypatch, JUNE_15_NOON)
    store = Switchable()
    quota = QuotaEnforcer(store)
    limits = {"daily_limit": 1000, "monthly_limit": 5000}
    await counters(quota, "t1", daily=100, monthly=2100)  # the month had 2,000 before today
    _, hold = await quota.reserve("t1", 0, **limits)  # Redis's last answer: counted from there
    await hold.release()
    store.down = True
    result, hold = await quota.reserve("t1", 500, **limits, on_outage="local")
    assert result.allowed and hold.local
    result, hold = await quota.reserve("t1", 500, **limits, on_outage="local")
    assert hold is None and (result.daily_remaining, result.monthly_remaining) == (400, 2400)
    with pytest.raises(LimitsUnavailable, match="the token quota store is unavailable"):
        await quota.reserve("t1", 1, **limits, on_outage="closed")


# --- settling ---------------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_a_call_that_used_one_token_more_than_it_held_is_counted_to_the_token(quota, frozen):
    _, hold = await quota.reserve("t1", 100, daily_limit=1000, monthly_limit=1000)
    await hold.settle(101)
    assert await quota.used("t1") == (101, 101)


@pytest.mark.asyncio
async def test_counters_a_settle_writes_after_redis_lost_them_still_expire(quota, redis, frozen):
    _, hold = await quota.reserve("t1", 100, daily_limit=1000, monthly_limit=1000)
    period = quota._period("t1")
    await redis.delete(period.daily_key, period.monthly_key)  # Redis restarted without them
    await hold.settle(150)
    assert await redis.ttl(period.daily_key) > 0 and await redis.ttl(period.monthly_key) > 0


@pytest.mark.asyncio
async def test_giving_back_a_hold_whose_in_flight_count_is_gone_writes_nothing(quota, redis):
    keys = ("quota:daily:t1:20260615:held", "quota:monthly:t1:202606:held")
    await quota.unhold(keys, 10)
    assert await redis.exists(*keys) == 0  # a key written here would have no TTL: kept for ever
