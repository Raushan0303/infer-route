"""Rate limits hold after Redis forgets its scripts, and a check let through uncounted is counted (X-NOSCRIPT).

A Redis restart, or a failover to a replica, drops every script loaded with
SCRIPT LOAD. The rate limiter loaded its script once and kept the hash, so
after a restart every check got NOSCRIPT, which it read as "Redis is down":
it let every request through, for every tenant, until the gateway itself
restarted, and nothing counted it. SCRIPT FLUSH does to scripts what a
restart does.

The real-Redis case flushes the server's scripts, which every client of that
server shares, so it runs only where the suite owns the server: set
INFERROUTE_TEST_REDIS_URL and INFERROUTE_TEST_REDIS_FLUSHABLE=1.
"""
import os
import uuid

import fakeredis
import pytest
import redis.asyncio as aioredis
from prometheus_client import REGISTRY

from app.ratelimit.outage import LimitsUnavailable
from app.ratelimit.quota import QuotaEnforcer
from app.ratelimit.token_bucket import BucketSize, TokenBucketRateLimiter

ONE_PER_HOUR = BucketSize(capacity=1, refill_per_s=1 / 3600)


def _failed_open(limit: str) -> float:
    return REGISTRY.get_sample_value("inferroute_limit_checks_failed_open_total", {"limit": limit}) or 0.0


async def _limits_hold_across_a_script_flush(redis) -> None:
    limiter = TokenBucketRateLimiter(redis)
    tenant = f"noscript-{uuid.uuid4().hex}"
    assert (await limiter.check(tenant, size=ONE_PER_HOUR)).allowed
    assert not (await limiter.check(tenant, size=ONE_PER_HOUR)).allowed

    await redis.script_flush()  # what a restart does to loaded scripts

    after = await limiter.check(tenant, size=ONE_PER_HOUR)
    assert not after.allowed and not after.failed_open  # still limited, and Redis was really asked
    fresh = await limiter.check(f"{tenant}-2", size=ONE_PER_HOUR)
    assert fresh.allowed and not fresh.failed_open


@pytest.mark.asyncio
async def test_rate_limits_hold_after_redis_forgets_its_scripts():
    await _limits_hold_across_a_script_flush(fakeredis.FakeAsyncRedis(decode_responses=True))


@pytest.mark.asyncio
@pytest.mark.skipif(not (os.environ.get("INFERROUTE_TEST_REDIS_URL")
                         and os.environ.get("INFERROUTE_TEST_REDIS_FLUSHABLE") == "1"),
                    reason="needs a Redis the suite owns: INFERROUTE_TEST_REDIS_URL and "
                           "INFERROUTE_TEST_REDIS_FLUSHABLE=1")
async def test_rate_limits_hold_after_a_real_redis_forgets_its_scripts():
    redis = aioredis.from_url(os.environ["INFERROUTE_TEST_REDIS_URL"], decode_responses=True)
    try:
        await _limits_hold_across_a_script_flush(redis)
    finally:
        await redis.aclose()


class _RedisAway:
    """Every command fails, as with Redis down or out of connections."""

    def register_script(self, script):
        async def run(**_):
            raise ConnectionError("Redis is away")
        return run

    async def mget(self, keys):
        raise ConnectionError("Redis is away")


def _without_store(limit: str, outcome: str) -> float:
    return REGISTRY.get_sample_value("inferroute_limit_checks_without_store_total",
                                     {"limit": limit, "outcome": outcome}) or 0.0


# Changed on purpose (package 7): a check Redis cannot answer is no longer let
# through uncounted. The rate limit counts in this process, the quota refuses
# (the defaults), and each is counted in inferroute_limit_checks_without_store_total.
@pytest.mark.asyncio
async def test_a_rate_limit_check_redis_cannot_answer_is_counted_locally_and_in_the_metric():
    before = _without_store("rate", "counted_locally")
    result = await TokenBucketRateLimiter(_RedisAway()).check("tenant-away")
    assert result.allowed and result.counted_locally and not result.failed_open
    assert _without_store("rate", "counted_locally") == before + 1


@pytest.mark.asyncio
async def test_a_quota_check_redis_cannot_answer_is_refused_and_counted():
    quota = QuotaEnforcer(_RedisAway())
    before, failed_open = _without_store("quota", "refused"), _failed_open("quota")
    with pytest.raises(LimitsUnavailable):
        await quota.reserve("tenant-away", 100)
    assert _without_store("quota", "refused") == before + 1
    assert (await quota.check("tenant-away")).allowed  # the read-only check still fails open, counted
    assert _failed_open("quota") == failed_open + 1


@pytest.mark.asyncio
async def test_a_check_redis_answered_is_not_counted_as_failed_open():
    redis = fakeredis.FakeAsyncRedis(decode_responses=True)
    before = (_failed_open("rate"), _failed_open("quota"), _without_store("rate", "counted_locally"),
              _without_store("quota", "refused"))
    assert (await TokenBucketRateLimiter(redis).check("tenant-up")).allowed
    assert (await QuotaEnforcer(redis).reserve("tenant-up", 10))[0].allowed
    assert (_failed_open("rate"), _failed_open("quota"), _without_store("rate", "counted_locally"),
            _without_store("quota", "refused")) == before
