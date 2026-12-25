"""The gateway's own Redis client under a burst: callers past its pool wait for a connection.

redis-py's default pool raised at once for the 101st connection, and the rate
limiter and the quota fail open on any Redis error: a probe sent 1,000
concurrent checks at a 100-token bucket through a client built as app/main.py
built it, and all 1,000 were let through (900 of them failing open).
app/main.py's _redis_client makes callers past the pool wait instead.

fakeredis answers without suspending, so no two of its commands ever hold a
connection at once and no pool fills up: the burst runs on the real Redis
INFERROUTE_TEST_REDIS_URL names (tests/redis_server.py), and skips without one.
"""
import asyncio
import os

import pytest
import redis.asyncio as aioredis

from app import main
from app.core.config import settings
from app.ratelimit.token_bucket import BucketSize, TokenBucketRateLimiter
from tests.redis_server import REDIS_URL_VARIABLE, delete_money_keys, real_redis


@pytest.mark.asyncio
async def test_the_gateway_s_client_waits_for_a_connection_sized_from_the_settings(monkeypatch):
    monkeypatch.setattr(settings, "redis_max_connections", 7)
    monkeypatch.setattr(settings, "redis_pool_timeout_s", 1.5)
    client = main._redis_client()
    try:
        pool = client.connection_pool
        assert isinstance(pool, aioredis.BlockingConnectionPool)
        assert (pool.max_connections, pool.timeout) == (7, 1.5)
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_1000_unthrottled_checks_through_the_gateway_s_client_let_exactly_the_bucket_in(monkeypatch):
    probe = await real_redis()  # skips unless INFERROUTE_TEST_REDIS_URL names a Redis that answers
    monkeypatch.setattr(settings, "redis_url", os.environ[REDIS_URL_VARIABLE])
    await delete_money_keys(probe)
    client = main._redis_client()
    try:
        # Refilling a token would take 1,000 s, so no check can see one the others did not take.
        size = BucketSize(capacity=100, refill_per_s=0.001)
        limiter = TokenBucketRateLimiter(client)
        # All 1,000 at once, ten times the pool: none may fail open for want of a connection.
        results = await asyncio.gather(*(limiter.check("t_pool_burst", size=size) for _ in range(1000)))

        assert sum(r.failed_open for r in results) == 0
        assert sum(r.allowed for r in results) == 100
    finally:
        await client.aclose()
        await delete_money_keys(probe)
        await probe.aclose()

