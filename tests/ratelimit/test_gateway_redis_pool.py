"""The gateway's own Redis client under a burst: callers past its pool wait for a connection.

redis-py's default pool raised at once for the 101st connection, and the rate
limiter and the quota fail open on any Redis error: a probe sent 1,000
concurrent checks at a 100-token bucket through a client built as app/main.py
built it, and all 1,000 were let through (900 of them failing open).
app/main.py's _redis_client makes callers past the pool wait instead.

fakeredis answers without suspending, so no two of its commands ever hold a
connection at once and no pool fills up: the burst runs on the real Redis
INFERROUTE_TEST_REDIS_URL names (tests/redis_server.py), and skips without one.

Each burst runs twice: as fast as the machine is, and with the event loop held
for longer than a connect may take, as a slow machine holds it. There all of
the pool's connects ran out of time at once, and a hundred holds were refused
and a hundred checks let through that Redis had not counted.
"""
import asyncio
import contextlib
import os
import time
from collections.abc import Coroutine, Iterable

import pytest
import redis.asyncio as aioredis

from app import main
from app.core.config import settings
from app.ratelimit.token_bucket import BucketSize, TokenBucketRateLimiter
from tests.redis_server import REDIS_URL_VARIABLE, delete_money_keys, real_redis


SPEEDS = pytest.mark.parametrize("held_s", [0.0, 0.6], ids=["", "slow machine"])


async def _at_once(calls: Iterable[Coroutine], held_s: float) -> list:
    """What each of `calls` returned or raised, with the loop held for `held_s` once the first of them connect."""
    burst = asyncio.gather(*calls, return_exceptions=True)
    asyncio.get_running_loop().call_soon(time.sleep, held_s)
    return await burst


async def _close(client: aioredis.Redis) -> None:
    """Close `client`; a crowded machine may take longer over a hundred closes than redis-py allows one.

    By then the test has checked every answer, and the server drops what is left.
    """
    with contextlib.suppress(aioredis.TimeoutError):
        await client.aclose()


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


@SPEEDS
@pytest.mark.asyncio
async def test_1000_unthrottled_checks_through_the_gateway_s_client_let_exactly_the_bucket_in(monkeypatch, held_s):
    probe = await real_redis()  # skips unless INFERROUTE_TEST_REDIS_URL names a Redis that answers
    monkeypatch.setattr(settings, "redis_url", os.environ[REDIS_URL_VARIABLE])
    await delete_money_keys(probe)
    client = main._redis_client()
    try:
        # Refilling a token would take 1,000 s, so no check can see one the others did not take.
        size = BucketSize(capacity=100, refill_per_s=0.001)
        limiter = TokenBucketRateLimiter(client)
        # All 1,000 at once, ten times the pool: none may fail open for want of a connection.
        results = await _at_once((limiter.check("t_pool_burst", size=size) for _ in range(1000)), held_s)

        assert sum(r.failed_open or r.counted_locally for r in results) == 0
        assert sum(r.allowed for r in results) == 100
    finally:
        await _close(client)
        await delete_money_keys(probe)
        await probe.aclose()



@SPEEDS
@pytest.mark.asyncio
async def test_1000_budget_and_quota_holds_at_once_through_the_ledger_client_keep_both_caps(monkeypatch, held_s):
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

        budget = await _at_once((hold() for _ in range(1000)), held_s)
        assert (budget.count("held"), budget.count("402")) == (100, 900)
        await client.connection_pool.disconnect()  # the quota's burst connects anew
        quotas = await _at_once((quota.reserve("t_pool_money", 10, daily_limit=1000, monthly_limit=10**9)
                                 for _ in range(1000)), held_s)
        assert sum(hold is not None for _, hold in quotas) == sum(result.allowed for result, _ in quotas) == 100
    finally:
        await _close(client)
        await delete_money_keys(probe)
        await probe.aclose()
