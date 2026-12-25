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



@pytest.mark.asyncio
async def test_1000_budget_and_quota_holds_at_once_through_the_ledger_client_keep_both_caps(monkeypatch):
    # The money users' own client (app/main.py, _limits_redis_client): 1,000
    # holds at once, ten times its pool, each $0.01 against a $1 cap and 10
    # tokens against a 1,000-token day. Exactly 100 of each fit, and none is
    # refused for want of a connection (a 503) or let in unheld.
    from app.budget.ledger import BudgetExceeded, BudgetLedger, budget_scopes
    from app.ratelimit.quota import QuotaEnforcer

    probe = await real_redis()
    monkeypatch.setattr(settings, "ledger_redis_url", os.environ[REDIS_URL_VARIABLE])
    await delete_money_keys(probe)
    client = main._limits_redis_client()
    try:
        ledger, quota = BudgetLedger(client), QuotaEnforcer(client)
        scopes = budget_scopes("t_pool_money", None, tenant_monthly_usd=1.0, tenant_daily_usd=None)

        async def hold() -> str:
            try:
                await ledger.reserve(scopes, 0.01)
                return "held"
            except BudgetExceeded:
                return "402"

        budget = await asyncio.gather(*(hold() for _ in range(1000)), return_exceptions=True)
        assert (budget.count("held"), budget.count("402")) == (100, 900)
        quotas = await asyncio.gather(*(quota.reserve("t_pool_money", 10, daily_limit=1000, monthly_limit=10**9)
                                        for _ in range(1000)))
        assert sum(hold is not None for _, hold in quotas) == sum(result.allowed for result, _ in quotas) == 100
    finally:
        await client.aclose()
        await delete_money_keys(probe)
        await probe.aclose()
