import pytest
import asyncio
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
async def test_rate_limit_fails_open_on_redis_error():
    mock_redis = _redis_running_script(Exception("Redis down"))

    limiter = TokenBucketRateLimiter(mock_redis)
    result = await limiter.check("tenant_a")
    assert result.allowed is True  # fail-open


@pytest.mark.asyncio
async def test_rate_limit_atomicity_1000_concurrent():
    """Simulate 1000 concurrent requests against a limit of 100.
    With a real Redis + Lua script, exactly 100 would pass.
    Here we simulate the Lua atomic behavior."""
    # Simulate atomic counter: first 100 allowed, rest rejected
    call_count = 0

    async def evalsha_side_effect(*args, **kwargs):
        nonlocal call_count
        call_count += 1
        if call_count <= 100:
            return [1, 100 - call_count, 0]
        return [0, 0, 10]

    mock_redis = _redis_running_script(evalsha_side_effect)

    limiter = TokenBucketRateLimiter(mock_redis)

    results = await asyncio.gather(
        *[limiter.check("tenant_a") for _ in range(1000)]
    )

    allowed = sum(1 for r in results if r.allowed)
    rejected = sum(1 for r in results if not r.allowed)

    assert allowed == 100
    assert rejected == 900


@pytest.mark.asyncio
async def test_a_fail_open_result_says_its_remaining_count_is_unknown():
    mock_redis = _redis_running_script(Exception("Redis down"))
    result = await TokenBucketRateLimiter(mock_redis).check("tenant_a")
    assert result.failed_open is True
    ok = _redis_running_script([1, 99, 0])
    assert (await TokenBucketRateLimiter(ok).check("tenant_a")).failed_open is False
