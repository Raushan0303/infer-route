"""Two gateway processes sharing one Redis and one Postgres: caps and usage rows hold across both.

Started at once, as two replicas of a deploy are, so they also race the schema migration. Calls
alternate between them. A limit kept in one process's memory would let each process allow the whole
limit; a usage row id one process hands out could collide with the other's; a key issued on one must
work on the other at once. Nightly (INFERROUTE_TEST_NIGHTLY=1): it starts real processes, and needs
INFERROUTE_TEST_REDIS_URL and INFERROUTE_TEST_POSTGRES_DSN.
"""
import asyncio
import time

import asyncpg
import pytest
import redis.asyncio as aioredis

from app.gateway.tenancy import tenant_id_for_name
from tests.redis_server import delete_money_keys
from tests.smoke.gateways import (
    ADMIN_TOKEN,
    COMPLETION_TOKENS,
    PROMPT_TOKENS,
    call,
    chat,
    gateways,
    smoke_redis_url,
    stub_provider,
)

pytestmark = pytest.mark.nightly

SECRET = "smoke-tenant-secret-" + "f" * 32
COST = (PROMPT_TOKENS * 0.59 + COMPLETION_TOKENS * 0.79) / 1e6  # one call's true cost, at Groq's list price
CAP_USD = 0.0006  # room for the worst case a call is held at (about 18 times COST), and for some calls


async def _clear(url: str) -> None:
    client = aioredis.from_url(url, decode_responses=True)
    try:
        await delete_money_keys(client)
    finally:
        await client.aclose()


async def _rows(dsn: str, tenant_id: str) -> list:
    conn = await asyncpg.connect(dsn)
    try:
        return await conn.fetch("SELECT id, request_id, COALESCE(cost_usd_exact, cost_usd) AS cost_usd FROM usage_log "
                                "WHERE tenant_id = $1 ORDER BY id",
                                tenant_id)
    finally:
        await conn.close()


def _rows_when_written(dsn: str, tenant_id: str, count: int) -> list:
    deadline = time.monotonic() + 10
    while True:
        rows = asyncio.run(_rows(dsn, tenant_id))
        if len(rows) >= count or time.monotonic() > deadline:
            return rows
        time.sleep(0.1)


def _admin(gateway, method: str, path: str, body: dict | None = None) -> dict:
    status, reply, _ = call(gateway, method, path, key=ADMIN_TOKEN, body=body)
    assert status in (200, 201), (status, reply.get("error"))  # never the reply: it may hold a key
    return reply


def test_caps_rate_limits_and_usage_rows_hold_across_two_processes(tmp_path, fresh_dsn):
    redis_url = smoke_redis_url()
    asyncio.run(_clear(redis_url))
    with stub_provider() as (provider_url, provider_calls), \
            gateways(tmp_path, 2, dsn=fresh_dsn, redis_url=redis_url, provider_url=provider_url,
                     INFERROUTE_TENANT_ID_SECRET=SECRET) as (a, b):
        # The operator works on A; the callers use both, B first.
        _admin(a, "PUT", "/v1/admin/tenants/capped", {"limits": {"monthly_usd": CAP_USD}})
        _admin(a, "PUT", "/v1/admin/tenants/six-a-minute", {"limits": {"requests_per_minute": 6}})
        capped = _admin(a, "POST", "/v1/admin/keys", {"tenant": "capped", "name": "smoke"})["key"]
        limited = _admin(a, "POST", "/v1/admin/keys", {"tenant": "six-a-minute", "name": "smoke"})["key"]

        # A USD cap: one ledger for both processes.
        served, refusal = [], None
        for turn in range(40):
            status, reply, headers = chat((b, a)[turn % 2], capped)
            if status == 402:
                refusal = reply["error"]
                break
            assert status == 200, (status, reply)
            served.append(headers["x-request-id"])
        assert refusal is not None, "the cap never refused a call"
        assert {chat(gateway, capped)[0] for gateway in (a, b)} == {402}  # both refuse from here on
        assert 2 <= len(served) <= CAP_USD / COST
        # One ledger, not one per process: each alone would know of its own half.
        assert refusal["spent_usd"] == pytest.approx(len(served) * COST, rel=1e-6)

        # A rate limit: one bucket for both processes (each alone would allow 6 of the 12).
        statuses = [chat((a, b)[turn % 2], limited)[0] for turn in range(12)]
        assert set(statuses) == {200, 429}
        assert statuses.count(200) in (6, 7), statuses  # 6, and at most one more refilled meanwhile

        assert len(provider_calls) == len(served) + statuses.count(200)  # nothing refused reached it

    # Every served call left one row, with an id of its own, whichever process wrote it.
    rows = _rows_when_written(fresh_dsn, tenant_id_for_name("capped", secret=SECRET), len(served))
    assert sorted(row["request_id"] for row in rows) == sorted(served)
    assert len({row["id"] for row in rows}) == len(rows)
    assert float(sum(row["cost_usd"] for row in rows)) == pytest.approx(refusal["spent_usd"], rel=1e-6)
    limited_rows = _rows_when_written(fresh_dsn, tenant_id_for_name("six-a-minute", secret=SECRET),
                                      statuses.count(200))
    assert len(limited_rows) == statuses.count(200)
    asyncio.run(_clear(redis_url))
