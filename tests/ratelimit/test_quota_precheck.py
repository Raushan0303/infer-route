"""Quota: refuse before the call, count after it, and say when to retry in seconds."""
import time
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.ratelimit.quota import QuotaEnforcer, QuotaResult


def _enforcer(daily_used, monthly_used, daily_limit=100, monthly_limit=1000):
    redis = MagicMock()
    redis.mget = AsyncMock(return_value=[str(daily_used), str(monthly_used)])
    enforcer = QuotaEnforcer(redis)
    enforcer._daily_limit, enforcer._monthly_limit = daily_limit, monthly_limit
    return enforcer


@pytest.mark.asyncio
async def test_check_allows_under_the_limit_and_blocks_at_it():
    assert (await _enforcer(99, 10).check("t")).allowed is True
    blocked = await _enforcer(100, 10).check("t")
    assert blocked.allowed is False and blocked.daily_remaining == 0


@pytest.mark.asyncio
async def test_retry_after_is_a_delay_not_a_timestamp():
    result = await _enforcer(100, 10).check("t")
    assert 0 < result.retry_after_s <= 86_400


@pytest.mark.asyncio
async def test_monthly_exhaustion_waits_for_next_month():
    result = await _enforcer(1, 1000).check("t")
    assert result.allowed is False
    assert result.retry_after_s > result.reset_at - time.time() - 2  # consistent with reset_at
    assert 0 < result.retry_after_s <= 31 * 86_400


@pytest.mark.asyncio
async def test_check_fails_open_when_redis_is_down():
    redis = MagicMock()
    redis.mget = AsyncMock(side_effect=ConnectionError("down"))
    assert (await QuotaEnforcer(redis).check("t")).allowed is True


@pytest.mark.asyncio
async def test_consume_never_raises_and_never_rolls_back():
    redis = MagicMock()
    pipe = MagicMock()
    pipe.incrby = AsyncMock()
    pipe.expire = AsyncMock()  # the counters expire after their window
    pipe.execute = AsyncMock(side_effect=ConnectionError("down"))
    redis.pipeline.return_value = pipe
    await QuotaEnforcer(redis).consume("t", 500)  # no exception
    pipe.execute.assert_awaited_once()  # the failure was Redis's, not the mock's
    assert [c.args[1] for c in pipe.incrby.call_args_list] == [500, 500]  # no negative rollback


def test_retry_after_is_at_least_one_second():
    assert QuotaResult(allowed=False, daily_remaining=0, monthly_remaining=0, reset_at=0).retry_after_s == 1
