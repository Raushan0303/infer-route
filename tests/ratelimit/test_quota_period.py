"""A quota hold settles in the day and month it was taken in, even after midnight (MON-07).

The hold was added to that day's and month's counters when it was taken,
but settling built the counter names again from the clock at settle time.
A call held at 23:59:59 on 31 December and settled after midnight gave its
unused tokens back to 1 January's counters: 31 December kept the whole
hold, and 1 January went negative, so the tenant could spend past its limit
the next day by what it held the night before.
"""
from datetime import datetime, timezone

import fakeredis
import pytest

from app.ratelimit import quota as quota_module
from app.ratelimit.quota import QuotaEnforcer

HELD, USED = 50_000, 2_000


class FrozenDatetime(datetime):
    """datetime whose now() is whatever the test set last."""

    current = datetime(2026, 12, 31, 23, 59, 59, tzinfo=timezone.utc)

    @classmethod
    def now(cls, tz=None):
        return cls.current if tz is None else cls.current.astimezone(tz)


@pytest.fixture
def clock(monkeypatch):
    monkeypatch.setattr(quota_module, "datetime", FrozenDatetime)
    return FrozenDatetime


@pytest.mark.asyncio
async def test_a_hold_taken_before_midnight_settles_in_that_day_and_month(clock):
    redis = fakeredis.FakeAsyncRedis(decode_responses=True)
    quota = QuotaEnforcer(redis)
    clock.current = datetime(2026, 12, 31, 23, 59, 59, tzinfo=timezone.utc)
    daily_key, monthly_key = quota._daily_key("t"), quota._monthly_key("t")
    _, hold = await quota.reserve("t", HELD)

    clock.current = datetime(2027, 1, 1, 0, 0, 9, tzinfo=timezone.utc)
    await hold.settle(USED)

    assert int(await redis.get(daily_key)) == USED
    assert int(await redis.get(monthly_key)) == USED
    # The new day and month start empty: nothing was given back into them.
    assert await quota.used("t") == (0, 0)


@pytest.mark.asyncio
async def test_a_hold_released_after_midnight_gives_its_tokens_back_to_the_day_it_was_taken(clock):
    redis = fakeredis.FakeAsyncRedis(decode_responses=True)
    quota = QuotaEnforcer(redis)
    clock.current = datetime(2026, 12, 31, 23, 59, 59, tzinfo=timezone.utc)
    daily_key = quota._daily_key("t")
    _, hold = await quota.reserve("t", HELD)

    clock.current = datetime(2027, 1, 1, 0, 0, 1, tzinfo=timezone.utc)
    await hold.release()

    assert int(await redis.get(daily_key)) == 0
    assert await quota.used("t") == (0, 0)


@pytest.mark.asyncio
async def test_a_hold_settled_the_same_day_is_unchanged(clock):
    redis = fakeredis.FakeAsyncRedis(decode_responses=True)
    quota = QuotaEnforcer(redis)
    clock.current = datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)
    _, hold = await quota.reserve("t", HELD)
    await hold.settle(USED)
    assert await quota.used("t") == (USED, USED)
