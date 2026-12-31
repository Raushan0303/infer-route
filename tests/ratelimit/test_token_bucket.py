import pytest
from unittest.mock import AsyncMock, MagicMock
from app.ratelimit.token_bucket import TokenBucketRateLimiter, RateLimitResult


def _redis_running_script(answer):
    """A Redis stand-in whose registered script answers `answer` (a value, an exception, or a side effect)."""
    redis = MagicMock()
    script = AsyncMock(side_effect=answer) if callable(answer) or isinstance(answer, Exception) \
        else AsyncMock(return_value=answer)
    redis.register_script.return_value = script
    return redis


@pytest.mark.asyncio
async def test_rate_limit_allows_under_capacity():
    mock_redis = _redis_running_script([1, 99, 0])

    limiter = TokenBucketRateLimiter(mock_redis)
    result = await limiter.check("tenant_a")
    assert result.allowed is True
    assert result.remaining == 99


@pytest.mark.asyncio
async def test_rate_limit_rejects_over_capacity():
    mock_redis = _redis_running_script([0, 0, 5])

    limiter = TokenBucketRateLimiter(mock_redis)
    result = await limiter.check("tenant_a")
    assert result.allowed is False
    assert result.retry_after == 5


@pytest.mark.asyncio
async def test_rate_limit_counts_locally_on_redis_error():
    # Changed on purpose (package 7): it failed open; now this process's own bucket decides.
    mock_redis = _redis_running_script(Exception("Redis down"))

    limiter = TokenBucketRateLimiter(mock_redis)
    result = await limiter.check("tenant_a")
    assert result.allowed is True


@pytest.mark.asyncio
async def test_a_locally_counted_result_says_so():
    mock_redis = _redis_running_script(Exception("Redis down"))
    result = await TokenBucketRateLimiter(mock_redis).check("tenant_a")
    assert result.counted_locally is True and result.failed_open is False
    ok = _redis_running_script([1, 99, 0])
    assert (await TokenBucketRateLimiter(ok).check("tenant_a")).counted_locally is False
