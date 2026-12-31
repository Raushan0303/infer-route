"""A token quota lets a call in only when its whole bound fits (MON-11).

The reservation used to check only that the scope was under its limit, so a
scope one token short of its limit let in a call holding 16,000 tokens, which
could then spend them all past the limit.
"""
import time
from datetime import datetime, timedelta, timezone

import fakeredis
import pytest

from app.ratelimit import quota as quota_module
from app.ratelimit.quota import HELD_RETRY_AFTER_S, UNLIMITED, QuotaEnforcer, _closed_key, _epoch_key


@pytest.fixture
def quota():
    return QuotaEnforcer(fakeredis.FakeAsyncRedis(decode_responses=True))


@pytest.mark.asyncio
async def test_a_call_that_does_not_fit_the_room_left_is_refused_and_holds_nothing(quota):
    await quota.consume("t1", 900)
    result, hold = await quota.reserve("t1", 101, daily_limit=1000)
    assert (result.allowed, hold, result.exceeds_limit) == (False, None, False)
    assert result.daily_remaining == 100
    assert await quota.used("t1") == (900, 900)  # nothing held for a refused call
    result, hold = await quota.reserve("t1", 100, daily_limit=1000)  # exactly the room left
    assert result.allowed and hold is not None
    assert await quota.used("t1") == (1000, 1000)


@pytest.mark.asyncio
async def test_calls_in_flight_never_hold_past_the_limit(quota):
    held = [hold for result, hold in [await quota.reserve("t1", 300, daily_limit=1000) for _ in range(5)] if hold]
    assert len(held) == 3  # 900 held; a fourth would take the scope to 1200
    daily, _ = await quota.used("t1")
    assert daily == 900


@pytest.mark.asyncio
async def test_a_call_larger_than_the_limit_itself_says_so(quota):
    # No reset makes room for it: the gateway answers 400, not a 429 to retry.
    result, hold = await quota.reserve("t1", 1001, daily_limit=1000)
    assert (result.allowed, hold, result.exceeds_limit) == (False, None, True)
    result, _ = await quota.reserve("t1", 600, daily_limit=UNLIMITED, monthly_limit=500)
    assert result.exceeds_limit


@pytest.mark.asyncio
async def test_retry_after_points_at_the_window_that_is_short_of_room(quota):
    # The month still had room, so the 429 used to say "next month" only once
    # it was used up; now a call the month cannot fit waits for the month.
    await quota.consume("t1", 900)
    by_day, _ = await quota.reserve("t1", 200, daily_limit=1000, monthly_limit=UNLIMITED)
    by_month, _ = await quota.reserve("t1", 200, daily_limit=UNLIMITED, monthly_limit=1000)
    now = int(time.time())
    assert abs(by_day.reset_at - (now + quota._seconds_until_midnight_utc())) <= 2
    assert abs(by_month.reset_at - (now + quota._seconds_until_next_month_utc())) <= 2


# Holds are pessimistic (a token per byte, the whole output cap) and settle to
# what the call used within seconds. A refusal that only the calls in flight
# cause must not tell the client to wait until midnight (SK8-1).

@pytest.mark.asyncio
async def test_a_refusal_caused_only_by_calls_in_flight_asks_again_in_seconds(quota):
    holds = [hold for _, hold in [await quota.reserve("t1", 24_000, daily_limit=100_000) for _ in range(4)]]
    refused, hold = await quota.reserve("t1", 24_000, daily_limit=100_000)  # nothing used yet, 96k held
    assert (refused.allowed, hold, refused.exceeds_limit) == (False, None, False)
    assert refused.held_by_calls_in_flight
    assert refused.retry_after_s <= HELD_RETRY_AFTER_S
    for hold in holds:  # each settles to what its call used
        await hold.settle(1_000)
    retried, hold = await quota.reserve("t1", 24_000, daily_limit=100_000)
    assert retried.allowed and hold is not None


@pytest.mark.asyncio
async def test_a_refusal_for_tokens_already_used_still_waits_for_the_reset(quota):
    await quota.consume("t1", 90_000)
    await quota.reserve("t1", 5_000, daily_limit=100_000)  # a call in flight too
    refused, _ = await quota.reserve("t1", 24_000, daily_limit=100_000)  # no room even once it settles
    assert not refused.allowed and not refused.held_by_calls_in_flight
    assert refused.retry_after_s == max(1, refused.reset_at - int(time.time()))


@pytest.mark.asyncio
async def test_a_settled_hold_no_longer_counts_as_in_flight(quota):
    # Its tokens are used now: a refusal they cause waits for the reset.
    _, hold = await quota.reserve("t1", 60_000, daily_limit=100_000)
    await hold.settle(60_000)
    refused, _ = await quota.reserve("t1", 50_000, daily_limit=100_000)
    assert not refused.allowed and not refused.held_by_calls_in_flight
    _, hold = await quota.reserve("t1", 30_000, daily_limit=100_000)
    await hold.release()
    refused, _ = await quota.reserve("t1", 50_000, daily_limit=100_000)
    assert not refused.held_by_calls_in_flight


@pytest.mark.asyncio
async def test_a_hold_settled_after_midnight_gives_back_the_day_it_was_taken_in(quota, monkeypatch):
    redis = quota._redis
    _, hold = await quota.reserve("t1", 500, daily_limit=1000)
    yesterday = quota._daily_key("t1")
    tomorrow = quota_module._period_of("t1", datetime.now(timezone.utc) + timedelta(days=1))
    monkeypatch.setattr(quota_module, "_period_of", lambda scope, now: tomorrow)
    await hold.settle(100)
    assert (int(await redis.get(yesterday)), await redis.zcard(f"{yesterday}:holds")) == (100, 0)
    assert await redis.exists(tomorrow.daily_key, tomorrow.holds[0]) == 0  # the new day is left alone


@pytest.mark.asyncio
async def test_holds_lost_before_they_settle_take_nothing_else_out_of_the_count(quota):
    # Redis lost the hold and, with it, its tokens or not: only what is there is given back.
    _, hold = await quota.reserve("t1", 500, daily_limit=1000)
    counter = quota._daily_key("t1")
    await quota._redis.delete(counter, f"{counter}:holds")  # expired, or evicted
    await hold.settle(100)
    assert int(await quota._redis.get(counter)) == 100


@pytest.mark.asyncio
async def test_the_quota_scripts_run_on_a_real_redis():
    # fakeredis runs its own Lua; this runs the same reserve and settle on the
    # server. Its keys are its own, and deleted.
    import os
    import uuid

    import redis.asyncio as aioredis

    url = os.environ.get("INFERROUTE_TEST_REDIS_URL")
    if not url:  # only a server the run names as a throwaway: never a default database
        pytest.skip("INFERROUTE_TEST_REDIS_URL is not set")
    client = aioredis.from_url(url, decode_responses=True)
    try:
        await client.ping()
    except Exception:
        await client.aclose()
        pytest.skip("Redis not reachable at INFERROUTE_TEST_REDIS_URL")
    quota, scope = QuotaEnforcer(client), f"quota-fit-{uuid.uuid4().hex}"
    keys = [quota._daily_key(scope), quota._monthly_key(scope)]
    keys += [f"{key}:holds" for key in keys] + [_epoch_key(scope), _closed_key(scope)]
    try:
        _, first = await quota.reserve(scope, 600, daily_limit=1000)
        refused, _ = await quota.reserve(scope, 600, daily_limit=1000)
        assert refused.held_by_calls_in_flight and refused.retry_after_s <= HELD_RETRY_AFTER_S
        await first.settle(100)
        assert await client.exists(keys[2]) == 0 and await client.get(keys[0]) == "100"
        allowed, second = await quota.reserve(scope, 600, daily_limit=1000)
        assert allowed.allowed and second is not None
    finally:
        await client.delete(*keys)
        await client.aclose()
