"""The token bucket's Lua script, run for real: on fakeredis, and on a real Redis (tests/redis_server.py).

These replace a test that scripted a mock to allow 100 calls and then
asserted that 100 were allowed: it passed whatever the script did.
"""
import asyncio
from types import SimpleNamespace

import pytest

from app.ratelimit import token_bucket
from app.ratelimit.token_bucket import BucketSize, TokenBucketRateLimiter


@pytest.mark.asyncio
async def test_1000_concurrent_checks_let_exactly_the_bucket_in(redis):
    # Refilling a token would take 1,000 s, so no check can see one the others did not take.
    size = BucketSize(capacity=100, refill_per_s=0.001)
    limiter = TokenBucketRateLimiter(redis)
    # At most 50 in flight: a redis-py client refuses a 101st connection at once (its pool's
    # default size), and the limiter would fail open on those. 50 at a time still interleave at
    # the server, which is what the script must survive.
    in_flight = asyncio.Semaphore(50)

    async def check():
        async with in_flight:
            return await limiter.check("t_atomic", size=size)

    results = await asyncio.gather(*(check() for _ in range(1000)))

    assert not any(r.failed_open for r in results)  # every check was answered by the script
    assert sum(r.allowed for r in results) == 100
    refused = [r for r in results if not r.allowed]
    assert len(refused) == 900 and all(r.retry_after >= 1 for r in refused)


@pytest.mark.asyncio
async def test_an_idle_bucket_refills_to_its_capacity_and_no_further(redis, monkeypatch):
    clock = [1_000_000.0]
    monkeypatch.setattr(token_bucket, "time", SimpleNamespace(time=lambda: clock[0]))  # this module's clock only
    limiter = TokenBucketRateLimiter(redis)
    size = BucketSize(capacity=5, refill_per_s=1.0)
    assert (await limiter.check("t_idle", size=size)).allowed

    # Idle long enough to refill 8 tokens, yet within the keys' TTL (2 x capacity / refill = 10 s),
    # so the bucket's state is still there: it holds its capacity of 5, not 4 + 8.
    clock[0] += 8
    allowed = [(await limiter.check("t_idle", size=size)).allowed for _ in range(10)]
    assert allowed.count(True) == 5, allowed
