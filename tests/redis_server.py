"""The Redis the money suites run their Lua on: fakeredis, and a real server where one is named.

The budget ledger, the token quota and the rate limiter keep their counts in
Lua scripts. fakeredis runs those scripts through its own Lua engine and
answers without ever suspending, so a script that only works there (a reply
type Redis converts differently, a command fakeredis accepts and Redis
refuses) would pass the suites. Each test that asks for `redis` therefore runs
twice: on fakeredis, and on the real Redis INFERROUTE_TEST_REDIS_URL names.
There is no default: set it to a throwaway database, for example
redis://127.0.0.1:6390/4. Without it the real case skips, and in CI
(INFERROUTE_TEST_REQUIRE_SERVICES=1) it fails.

The suites name fixed tenants ("t1"), so a real-Redis test starts and ends by
deleting every key under the gateway's budget, quota and rate-limit prefixes
in that database. Point INFERROUTE_TEST_REDIS_URL at a throwaway database
only, never one the gateway or anything else uses.

tests/conftest.py registers this module as a plugin (pytest_plugins), so any
test module can ask for `redis` without importing it.
"""
import os

import fakeredis
import pytest
import pytest_asyncio
import redis.asyncio as aioredis

from app.core.constants import QUOTA_DAILY_KEY_PREFIX, QUOTA_MONTHLY_KEY_PREFIX, RATE_LIMIT_KEY_PREFIX

REDIS_URL_VARIABLE = "INFERROUTE_TEST_REDIS_URL"
MONEY_KEY_PATTERNS = ("budget:*", f"{QUOTA_DAILY_KEY_PREFIX}:*", f"{QUOTA_MONTHLY_KEY_PREFIX}:*",
                      f"{RATE_LIMIT_KEY_PREFIX}:*")


async def delete_money_keys(client: aioredis.Redis) -> None:
    """Delete the keys the money suites write, and nothing else (never FLUSHDB: the server may be shared)."""
    for pattern in MONEY_KEY_PATTERNS:
        keys = [key async for key in client.scan_iter(match=pattern, count=500)]
        if keys:
            await client.delete(*keys)


async def real_redis() -> aioredis.Redis:
    """A client for the throwaway Redis INFERROUTE_TEST_REDIS_URL names; skips when there is none."""
    url = os.environ.get(REDIS_URL_VARIABLE)
    if not url:
        pytest.skip(f"{REDIS_URL_VARIABLE} is not set: no real Redis to run the Lua scripts on")
    client = aioredis.from_url(url, decode_responses=True)  # as app/main.py builds the gateway's
    try:
        await client.ping()
    except Exception as e:  # the reason only: the URL may carry a password
        await client.aclose()
        pytest.skip(f"the Redis {REDIS_URL_VARIABLE} names is not reachable ({type(e).__name__})")
    return client


@pytest_asyncio.fixture(params=["fakeredis", "real-redis"])
async def redis(request):
    if request.param == "fakeredis":
        yield fakeredis.FakeAsyncRedis(decode_responses=True)
        return
    client = await real_redis()
    await delete_money_keys(client)  # what a run that was killed midway left behind
    try:
        yield client
    finally:
        await delete_money_keys(client)
        await client.aclose()
