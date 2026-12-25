import pytest
from unittest.mock import AsyncMock
from app.ratelimit.token_bucket import TokenBucketRateLimiter, RateLimitResult


@pytest.mark.asyncio
async def test_rate_limit_allows_under_capacity():
    mock_redis = AsyncMock()
    mock_redis.script_load.return_value = "sha123"
    mock_redis.evalsha.return_value = [1, 99, 0]

    limiter = TokenBucketRateLimiter(mock_redis)
    result = await limiter.check("tenant_a")
    assert result.allowed is True
    assert result.remaining == 99


@pytest.mark.asyncio
async def test_rate_limit_rejects_over_capacity():
    mock_redis = AsyncMock()
    mock_redis.script_load.return_value = "sha123"
    mock_redis.evalsha.return_value = [0, 0, 5]

    limiter = TokenBucketRateLimiter(mock_redis)
    result = await limiter.check("tenant_a")
    assert result.allowed is False
    assert result.retry_after == 5


@pytest.mark.asyncio
async def test_rate_limit_fails_open_on_redis_error():
    mock_redis = AsyncMock()
    mock_redis.script_load.side_effect = Exception("Redis down")

    limiter = TokenBucketRateLimiter(mock_redis)
    result = await limiter.check("tenant_a")
    assert result.allowed is True  # fail-open


@pytest.mark.asyncio
async def test_a_fail_open_result_says_its_remaining_count_is_unknown():
    mock_redis = AsyncMock()
    mock_redis.script_load.side_effect = Exception("Redis down")
    result = await TokenBucketRateLimiter(mock_redis).check("tenant_a")
    assert result.failed_open is True
    ok = AsyncMock()
    ok.script_load.return_value = "sha123"
    ok.evalsha.return_value = [1, 99, 0]
    assert (await TokenBucketRateLimiter(ok).check("tenant_a")).failed_open is False
