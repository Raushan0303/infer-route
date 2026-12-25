"""Token quotas per scope, against fakeredis: limits per call, counters that expire."""
import fakeredis
import pytest

from app.core.constants import RATE_LIMIT_KEY_PREFIX
from app.ratelimit.quota import UNLIMITED, QuotaEnforcer
from app.ratelimit.token_bucket import BucketSize, TokenBucketRateLimiter


@pytest.fixture
def redis():
    return fakeredis.FakeAsyncRedis(decode_responses=True)


@pytest.mark.asyncio
async def test_limits_are_per_call_and_default_to_the_settings(redis):
    quota = QuotaEnforcer(redis)
    await quota.consume("t1", 150)
    assert (await quota.check("t1", daily_limit=100)).allowed is False
    assert (await quota.check("t1", daily_limit=1000)).allowed is True
    assert (await quota.check("t1")).allowed is True  # the gateway-wide default is far larger
    assert (await quota.check("t1", daily_limit=UNLIMITED, monthly_limit=100)).allowed is False


@pytest.mark.asyncio
async def test_counters_expire_after_their_window(redis):
    quota = QuotaEnforcer(redis)
    await quota.consume("t1", 10)
    assert await quota.used("t1") == (10, 10)
    assert 86_400 < await redis.ttl(quota._daily_key("t1")) <= 2 * 86_400
    assert 31 * 86_400 < await redis.ttl(quota._monthly_key("t1")) <= 35 * 86_400


@pytest.mark.asyncio
async def test_a_bucket_is_sized_by_its_caller_and_expires(redis):
    limiter = TokenBucketRateLimiter(redis)
    size = BucketSize.per_minute(2)
    assert [(await limiter.check("t1", size=size)).allowed for _ in range(3)] == [True, True, False]
    assert (await limiter.check("t2")).allowed  # another bucket, default size
    assert 0 < await redis.ttl(f"{RATE_LIMIT_KEY_PREFIX}:t1:tokens") <= 120
