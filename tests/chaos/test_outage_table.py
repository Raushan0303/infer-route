"""Every row of README's outage table, proven on the assembled app (RR-8).

Each test takes away (or slows, or cuts off) one thing the gateway depends on while real requests run,
and checks what the row promises the caller, and the books: what was charged, and which usage rows
exist. Redis down is a port nothing listens on; Redis hung is a socket that accepts and never answers,
and on the suite's own Redis, CLIENT PAUSE; Redis flushed is FLUSHALL on the suite's own Redis; Postgres
down is a port nothing listens on; Postgres slow is a real table held locked; the provider faults are a
real provider socket (tests/chaos/faults.py) that errors, holds the request past the read timeout, or
closes mid-stream.

The tests that need a real Redis or Postgres skip without one (INFERROUTE_TEST_REDIS_URL with
INFERROUTE_TEST_REDIS_FLUSHABLE=1, INFERROUTE_TEST_POSTGRES_DSN), and fail in CI, where both are set.
The first test reads the table from README.md, as test_error_table.py does.
"""
import asyncio
import json
import os
import re
import time

import asyncpg
import pytest
import pytest_asyncio
import redis.asyncio as aioredis

from app import main
from app.auth.keys import Limits
from app.auth.registry import KeyRegistry
from app.auth.store import PostgresKeyStore
from app.budget import rebuild
from app.budget.ledger import BudgetLedger, budget_scopes
from app.cache.coalescer import RequestCoalescer
from app.cache.exact_cache import ExactMatchCache
from app.cache.pipeline import CachePipeline
from app.core.config import settings
from app.core.database import Database
from app.core.redis_store import RedisBreakers, redis_client
from app.gateway import routes, usage, usage_writer
from app.gateway.tenancy import tenant_id_for_name
from app.ratelimit.quota import QuotaEnforcer
from app.ratelimit.token_bucket import TokenBucketRateLimiter
from app.resilience.circuit_breaker import CircuitBreaker
from tests.chaos.faults import (
    GPT,
    GPT_PATTERNS,
    README,
    completion,
    expect,
    held,
    openai_upstream,
    provider_error,
    stream,
    stream_cut_off,
)
from tests.postgres_server import migrated
from tests.redis_server import delete_money_keys, real_redis

REAL_LOG_USAGE = routes._log_usage  # taken before a harness swaps in its capture
DOWN = "redis://127.0.0.1:1/0"  # nothing listens on port 1
OWNED_REDIS = pytest.mark.skipif(
    not (os.environ.get("INFERROUTE_TEST_REDIS_URL") and os.environ.get("INFERROUTE_TEST_REDIS_FLUSHABLE") == "1"),
    reason="needs a Redis the suite owns: INFERROUTE_TEST_REDIS_URL and INFERROUTE_TEST_REDIS_FLUSHABLE=1")
PROVEN: list[str] = []


def proves(outage: str):
    def mark(test):
        PROVEN.append(outage)
        return test
    return mark


def readme_outage_rows() -> list[str]:
    """The first cell of each row of README's outage table (under "#### Outages")."""
    text = README.read_text()
    table = text[text.index("#### Outages"):]
    table = table[table.index("| Outage |"):]
    rows = []
    for line in table.splitlines()[2:]:
        if not line.startswith("|"):
            break
        rows.append(re.sub(r"\s+", " ", line.strip("|").split("|")[0].strip()))
    return rows


def test_every_row_of_the_readme_outage_table_has_its_test():
    rows = readme_outage_rows()
    assert len(rows) >= 8
    assert sorted(set(rows)) == sorted(set(PROVEN)), (rows, PROVEN)


async def plan(harness, name: str, limits: Limits) -> str:
    await harness.keys.set_tenant_limits(name, limits)
    return await harness.issue(name)


def limits_on(harness, client) -> None:
    harness.set_state(rate_limiter=TokenBucketRateLimiter(client), quota_enforcer=QuotaEnforcer(client),
                      budget_ledger=BudgetLedger(client))


@pytest.fixture
def quick_redis(monkeypatch):
    """Redis timeouts of tenths of a second, so an outage row runs in well under a second."""
    monkeypatch.setattr(settings, "redis_connect_timeout_s", 0.2)
    monkeypatch.setattr(settings, "redis_socket_timeout_s", 0.2)
    monkeypatch.setattr(settings, "redis_breaker_failures", 3)


async def each_answer_while_redis_is_away(harness, waits: list[float] | None = None, held: list | None = None,
                                          opened: list[int] | None = None) -> dict[str, list]:
    """What each kind of plan gets while the limits' Redis is away: the statuses of two calls, and the last reply.

    `waits`, when given, gets how long each request took, in the order they were sent; `opened`, how many
    connections each opened to a hung Redis whose accepted connections are in `held`.
    """
    harness.keys_mode()
    keys = {
        "capped": await plan(harness, "capped", Limits(monthly_usd=5.0, quota_on_outage="local")),
        "default": await harness.issue("default"),  # the shipped defaults: rate limit local, quota closed
        "local": await plan(harness, "local", Limits(quota_on_outage="local", rate_limit_on_outage="local")),
        "rate-closed": await plan(harness, "rate-closed", Limits(quota_on_outage="local",
                                                                 rate_limit_on_outage="closed")),
        "two-a-minute": await plan(harness, "two-a-minute", Limits(requests_per_minute=2, quota_on_outage="local")),
    }
    answers = {}
    for name, key in keys.items():
        replies = []
        for _ in range(3 if name == "two-a-minute" else 2):
            started, connections = time.monotonic(), len(held or ())
            replies.append(await harness.chat(key, max_tokens=50))
            if waits is not None:
                waits.append(time.monotonic() - started)
            if opened is not None:
                opened.append(len(held or ()) - connections)
        answers[name] = replies
    return answers


def check_the_outage_answers(answers: dict[str, list]) -> None:
    for name in ("capped", "default", "rate-closed"):
        for r in answers[name]:
            expect(r, 503, "limits_unavailable", "seconds")
    assert [r.status_code for r in answers["local"]] == [200, 200]
    # A rate limit counted in this process still limits.
    assert [r.status_code for r in answers["two-a-minute"]] == [200, 200, 429]


@pytest.mark.asyncio
@proves("Redis down")
async def test_redis_down(harness, quick_redis):
    adapter = harness.sonnet()
    down = redis_client(DOWN, name="chaos-down")
    limits_on(harness, down)
    started = time.monotonic()
    answers = await each_answer_while_redis_is_away(harness)
    assert time.monotonic() - started < 3.0
    check_the_outage_answers(answers)
    assert len(adapter.requests) == 4  # only the calls the outage rules let through reached the provider
    await down.aclose()


@pytest.mark.asyncio
@proves("Redis hung")
async def test_redis_hung(harness, quick_redis):
    adapter = harness.sonnet()
    held: list = []  # each connection kept open, unread: a Redis that accepts and never answers
    server = await asyncio.start_server(lambda reader, writer: held.append(writer), "127.0.0.1", 0)
    hung = redis_client(f"redis://127.0.0.1:{server.sockets[0].getsockname()[1]}/0", name="chaos-hung")
    limits_on(harness, hung)
    waits: list[float] = []
    opened: list[int] = []
    answers = await each_answer_while_redis_is_away(harness, waits, held, opened)
    check_the_outage_answers(answers)
    assert len(adapter.requests) == 4
    # Each timed-out command drops its connection, so the connections the hung Redis took count the waits, and
    # count them exactly, where a stopwatch on a loaded runner does not (RC1-P21-2). Eleven requests, each with a
    # Redis step: the breaker's three failures, and after that no request waits on Redis at all. Without the
    # breaker each step would wait its timeout; without the timeouts, for ever.
    failures = settings.redis_breaker_failures
    assert sum(opened) == len(held) == failures, (opened, len(held))
    waited = [n for n in opened if n]
    assert opened[:len(waited)] == waited, opened  # only the first requests waited, until the breaker opened
    assert max(opened) <= MOST_REDIS_STEPS, opened  # one timeout per Redis step, three at most
    assert max(waits) < NOT_FOR_EVER_S, waits
    assert not any(writer.is_closing() for writer in held)  # hung, not refused or reset
    await hung.aclose()
    for writer in held:
        writer.close()
    server.close()


# The most limit steps one request takes in Redis: the rate limit, the token quota's reserve, and then the USD
# cap's hold or the quota's settle after the reply. With the caches on the same Redis a request takes more (the
# cache's read and write), but the breaker is shared, so README's "Redis hung" row bounds a request by the
# breaker's failure count, whichever client fails (test_redis_hung_with_the_caches_on_it_as_the_gateway_wires_them).
MOST_REDIS_STEPS = 3
# The stopwatch only shows that a wait ends: what a request waited for is counted in connections. A bound close to
# the timeouts (0.8 s for three of 0.2 s) failed on a loaded machine, which took 0.88 s (RC1-P21-2).
NOT_FOR_EVER_S = 5.0


@pytest.mark.asyncio
@proves("Redis hung")
@pytest.mark.parametrize("limits", [
    Limits(requests_per_minute=100, quota_on_outage="local", rate_limit_on_outage="local"),
    Limits(requests_per_minute=100, daily_tokens=10**6, monthly_tokens=10**7, quota_on_outage="local",
           rate_limit_on_outage="local"),
    Limits(requests_per_minute=100, quota_on_outage="local", rate_limit_on_outage="local", daily_usd=1.0,
           monthly_usd=5.0),
], ids=["rate-and-quota-local", "token-quotas-local", "rate-quota-and-caps"])
async def test_a_request_on_a_hung_redis_waits_one_timeout_per_redis_step(harness, quick_redis, monkeypatch,
                                                                         limits):
    # SK-P21-2: the first request meets a hung Redis once per limit it checks, each a whole command timeout,
    # before any breaker has opened. With the breaker kept shut (a high failure count), what bounds one request
    # is how many Redis steps it takes: README says three at most, about 3 s at the shipped 1 s timeout.
    monkeypatch.setattr(settings, "redis_breaker_failures", 50)
    harness.sonnet()
    held: list = []
    server = await asyncio.start_server(lambda reader, writer: held.append(writer), "127.0.0.1", 0)
    hung = redis_client(f"redis://127.0.0.1:{server.sockets[0].getsockname()[1]}/0", name="chaos-hung-steps")
    limits_on(harness, hung)
    harness.keys_mode()
    key = await plan(harness, "steps", limits)
    started = time.monotonic()
    r = await harness.chat(key, max_tokens=50)
    waited = time.monotonic() - started
    try:
        assert r.status_code == (503 if limits.monthly_usd else 200), r.text[:300]
        # Each timed-out command drops its connection, so the hung Redis counts the steps that waited.
        assert len(held) <= MOST_REDIS_STEPS, len(held)
        assert waited < NOT_FOR_EVER_S, waited
    finally:
        await hung.aclose()
        for writer in held:
            writer.close()
        server.close()


@pytest.mark.asyncio
@proves("Redis hung")
async def test_redis_hung_with_the_caches_on_it_as_the_gateway_wires_them(harness, quick_redis, monkeypatch):
    # SK-P21-2: by default the exact cache uses the same Redis as the limits (INFERROUTE_LEDGER_REDIS_URL unset).
    # With a breaker per client, the first request on a hung Redis waited five timeouts (the rate limit, the
    # quota, the cache's read, its write, the quota's settle) and the second one more, for the cache's breaker.
    # The clients are built as app/main.py's lifespan builds them: its helpers, one RedisBreakers for all.
    server_held: list = []
    server = await asyncio.start_server(lambda reader, writer: server_held.append(writer), "127.0.0.1", 0)
    monkeypatch.setattr(settings, "redis_url", f"redis://127.0.0.1:{server.sockets[0].getsockname()[1]}/0")
    monkeypatch.setattr(settings, "ledger_redis_url", "")
    breakers = RedisBreakers()
    limits, cache = main._limits_redis_client(breakers), main._redis_client(breakers=breakers)
    adapter = harness.sonnet()
    limits_on(harness, limits)
    harness.set_state(cache_pipeline=CachePipeline(
        exact_cache=ExactMatchCache(cache), semantic_cache=None, coalescer=RequestCoalescer(),
        routing_service=main.app.state.routing_service))
    harness.keys_mode()
    key = await plan(harness, "cached", Limits(requests_per_minute=100, quota_on_outage="local",
                                               rate_limit_on_outage="local"))
    opened, waits = [], []
    try:
        for n in range(6):
            started, connections = time.monotonic(), len(server_held)
            r = await harness.chat(key, max_tokens=50, messages=[{"role": "user", "content": f"question {n}"}])
            waits.append(time.monotonic() - started)
            opened.append(len(server_held) - connections)
            assert r.status_code == 200, r.text[:300]
        assert len(adapter.requests) == 6  # each was a cache miss, and served
        # The first request met the breaker's three failures (the rate limit, the quota, the cache's read), and
        # its cache write and settle were refused at once; no later request waited on Redis.
        assert opened == [settings.redis_breaker_failures] + [0] * 5, opened
        assert waits[0] < NOT_FOR_EVER_S, waits
    finally:
        await limits.aclose()
        await cache.aclose()
        for writer in server_held:
            writer.close()
        server.close()


@pytest.mark.asyncio
@OWNED_REDIS
@proves("Redis hung")
async def test_a_real_redis_that_hangs_then_wakes_is_used_again_after_the_breakers_cooldown(harness, quick_redis,
                                                                                           monkeypatch):
    monkeypatch.setattr(settings, "redis_breaker_cooldown_s", 0.5)
    url = os.environ["INFERROUTE_TEST_REDIS_URL"]
    client = redis_client(url, name="chaos-sleepy")
    await delete_money_keys(client)
    limits_on(harness, client)
    harness.sonnet()
    harness.keys_mode()
    capped = await plan(harness, "capped", Limits(monthly_usd=5.0))
    assert (await harness.chat(capped, max_tokens=50)).status_code == 200

    pauser = aioredis.from_url(url)
    await pauser.execute_command("CLIENT", "PAUSE", "1500", "ALL")  # Redis takes connections, answers nothing
    try:
        started = time.monotonic()
        during = [await harness.chat(capped, max_tokens=50) for _ in range(4)]
        assert time.monotonic() - started < 1.4  # answered while Redis is still asleep
        for r in during:
            expect(r, 503, "limits_unavailable", "seconds")
    finally:
        await pauser.execute_command("CLIENT", "UNPAUSE")
        await pauser.aclose()
    await asyncio.sleep(0.6)  # the breaker's cooldown: the next call tries Redis again
    assert (await harness.chat(capped, max_tokens=50)).status_code == 200
    await delete_money_keys(client)
    await client.aclose()


@pytest_asyncio.fixture
async def usage_db(fresh_dsn, monkeypatch):
    """usage_log on a real Postgres, written by the real _log_usage."""
    db = await migrated(fresh_dsn)
    for module in (usage_writer, usage, rebuild):
        monkeypatch.setattr(module, "db", db)
    monkeypatch.setattr(routes, "_log_usage", REAL_LOG_USAGE)
    yield db
    await db.close()


async def usage_rows(db: Database) -> list:
    pool = await db.get_pool()
    async with pool.acquire() as conn:
        return await conn.fetch("SELECT tenant_id, request_id, cost_usd, routing_decision FROM usage_log "
                                "ORDER BY id")


@pytest.mark.asyncio
@OWNED_REDIS
@proves("Redis flushed or restarted empty")
async def test_redis_flushed(harness, usage_db):
    ledger_redis = await real_redis()
    await delete_money_keys(ledger_redis)
    harness.sonnet()
    harness.keys_mode()
    harness.set_state(budget_ledger=BudgetLedger(ledger_redis, spend_log=usage_writer.spent_on_record))
    key = await plan(harness, "acme", Limits(monthly_usd=0.05))
    statuses = []
    while 402 not in statuses and len(statuses) < 60:
        statuses.append((await harness.chat(key, max_tokens=200)).status_code)
    assert statuses[-1] == 402 and set(statuses[:-1]) == {200}
    month = budget_scopes(tenant_id_for_name("acme"), None, tenant_monthly_usd=None, tenant_daily_usd=None)[0]
    spent = int(await ledger_redis.hget(month.ledger_key, "spent"))

    await ledger_redis.flushall()  # Redis lost everything: a restart without its append-only file

    r = await harness.chat(key, max_tokens=200)
    assert expect(r, 402, "budget_exceeded")["spent_usd"] == pytest.approx(spent / 1e9, abs=1e-9)
    assert len(await usage_rows(usage_db)) == statuses.count(200)  # the refused calls left no row
    await delete_money_keys(ledger_redis)
    await ledger_redis.aclose()


@pytest.mark.asyncio
@proves("Postgres down")
async def test_postgres_down(harness, monkeypatch, fresh_dsn):
    harness.sonnet()
    harness.keys_mode()
    key = await harness.issue("acme")
    monkeypatch.setattr(routes, "_log_usage", REAL_LOG_USAGE)
    monkeypatch.setattr(usage_writer, "USAGE_INSERT_TIMEOUT_S", 3600.0)  # a reply that waited for Postgres would hang
    monkeypatch.setattr(usage_writer, "db", Database(reconnect_backoff_s=3600.0))
    connects, answers = [], asyncio.Event()

    async def refuse_later(**_):
        connects.append(1)
        await answers.wait()
        raise ConnectionRefusedError("Postgres is down")

    with monkeypatch.context() as down:
        down.setattr(asyncpg, "create_pool", refuse_later)
        async with asyncio.timeout(60):  # only so that a hang fails: nothing here waits for a clock
            served = [await harness.chat(key, max_tokens=50) for _ in range(3)]
        assert [r.status_code for r in served] == [200] * 3  # and Postgres has not even said no yet
        assert usage_writer._outbox.waiting().rows == 3  # each row waits in the outbox, or in the claim of a pass
        answers.set()
        await usage_writer._writer.stop()  # its own pass may still run, and one pass runs at a time
        for _ in range(2):
            assert await usage_writer.replay_usage_outbox() == 0
        assert connects == [1]  # one try for all of it: while the backoff lasts, nobody pays for another
        assert usage_writer._outbox.waiting().rows == 3

    back = await migrated(fresh_dsn)  # Postgres is back
    monkeypatch.setattr(usage_writer, "db", back)
    try:
        assert await usage_writer.replay_usage_outbox() == 3
        assert await usage_writer.replay_usage_outbox() == 0  # written once
        rows = await usage_rows(back)
        assert sorted(row["request_id"] for row in rows) == sorted(r.headers["x-request-id"] for r in served)
    finally:
        await back.close()


@pytest.mark.asyncio
@proves("Postgres down")
async def test_with_the_postgres_key_store_down_a_cached_key_is_served_and_an_uncached_one_is_refused(
        harness, fresh_dsn):
    db = await migrated(fresh_dsn)
    store = PostgresKeyStore(db)
    harness.keys = registry = KeyRegistry(store)
    harness.set_state(key_registry=registry)
    harness.sonnet()
    auth = harness.keys_mode()
    cached, other = await harness.issue("acme", "cached"), await harness.issue("acme", "other")
    assert (await harness.chat(cached, max_tokens=50)).status_code == 200

    store._db = Database()  # Postgres goes away: the closed port
    try:
        assert (await harness.chat(cached, max_tokens=50)).status_code == 200  # from the 30 s cache
        auth._clock = lambda: time.monotonic() + settings.key_cache_ttl_s + 1  # which has run out by now
        assert (await harness.chat(cached, max_tokens=50)).status_code == 200  # vouched for in the last 10 minutes
        assert (await harness.request("GET", "/v1/models", key=cached)).status_code == 200
        feedback = await harness.request("POST", "/v1/feedback", key=cached, json={"trace_id": "t", "thumbs": "up"})
        expect(feedback, 503, "key_registry_unavailable")  # it would be stored, so it needs the registry's word
        expect(await harness.chat(other, max_tokens=50), 503, "key_registry_unavailable")
    finally:
        await db.close()


@pytest.mark.asyncio
@proves("Postgres slow")
async def test_postgres_slow(harness, monkeypatch, usage_db, fresh_dsn):
    monkeypatch.setattr(usage_writer, "USAGE_INSERT_TIMEOUT_S", 60.0)  # a reply that waited for its row would be stuck
    harness.sonnet()
    harness.keys_mode()
    key = await harness.issue("acme")
    locker = await asyncpg.connect(dsn=fresh_dsn)
    transaction = locker.transaction()
    await transaction.start()
    await locker.execute("LOCK TABLE usage_log IN ACCESS EXCLUSIVE MODE")  # every INSERT waits
    try:
        async with asyncio.timeout(NOT_FOR_EVER_S):
            r = await harness.chat(key, max_tokens=50)
        assert usage_writer._outbox.pending()  # the row waits on disk, not in the request
    finally:
        await transaction.rollback()
        await locker.close()
    assert r.status_code == 200
    await usage_writer.flush_usage()
    assert [row["request_id"] for row in await usage_rows(usage_db)] == [r.headers["x-request-id"]]


@pytest.mark.asyncio
@proves("A provider erroring")
async def test_a_provider_erroring_and_recovering(harness):
    now = 1000.0  # by hand: on a busy machine five calls outlast any cooldown short enough to wait for
    async with openai_upstream(provider_error(500, "down", error_type="server_error")) as (upstream, adapter):
        service = harness.providers(openai=(GPT, GPT_PATTERNS, adapter))
        service.register_circuit_breaker("openai", CircuitBreaker("openai", failure_threshold=5,
                                                                  cooldown_seconds=15, clock=lambda: now))
        harness.keys_mode()
        key = await harness.issue("acme")
        for _ in range(5):
            expect(await harness.chat(key, model=GPT), 502, "upstream_error")
        expect(await harness.chat(key, model=GPT), 503, "no_provider_available")  # open: nothing sent
        assert len(upstream.requests) == 5

        upstream.then(completion("back"))
        now += 15
        r = await harness.chat(key, model=GPT)  # the trial call after the cooldown
        assert r.status_code == 200 and r.json()["choices"][0]["message"]["content"] == "back"
        assert (await harness.chat(key, model=GPT)).status_code == 200  # closed again
        assert len(upstream.requests) == 7


@pytest.mark.asyncio
@proves("A provider timing out")
async def test_a_provider_timing_out(harness):
    async with openai_upstream(held(3.0, completion()), read_timeout=0.3) as (slow, first), \
            openai_upstream(completion()) as (other, second):
        harness.providers(openai=(GPT, GPT_PATTERNS, first), openai_eu=(GPT, GPT_PATTERNS, second))
        ledger = harness.budgets()
        harness.keys_mode()
        key = await plan(harness, "acme", Limits(monthly_usd=5.0))
        r = await harness.chat(key, model=GPT, max_tokens=100)
        expect(r, 504, "upstream_timeout_maybe_billed")
        assert (len(slow.requests), len(other.requests)) == (1, 0)
    (row,) = harness.usage_rows
    assert (row["cost_usd"], row["cost_status"]) == (None, "unknown")
    month = budget_scopes(tenant_id_for_name("acme"), None, tenant_monthly_usd=5.0, tenant_daily_usd=None)[0]
    charged = int(await ledger._redis.hget(month.ledger_key, "spent") or 0)
    assert charged > 0  # charged its bound: it may have been billed


@pytest.mark.asyncio
@proves("A provider cutting a stream off")
async def test_a_provider_cutting_a_stream_off(harness):
    async with openai_upstream(stream_cut_off("The answer ", "is"), stream("never sent")) as (upstream, adapter):
        harness.providers(openai=(GPT, GPT_PATTERNS, adapter))
        ledger = harness.budgets()
        harness.keys_mode()
        key = await plan(harness, "acme", Limits(monthly_usd=5.0))
        r = await harness.chat(key, model=GPT, max_tokens=100, stream=True)
        assert len(upstream.requests) == 1  # a stream that started is never sent again
    assert r.status_code == 200
    events = [line[len("data: "):] for line in r.text.splitlines() if line.startswith("data: ")]
    assert "[DONE]" not in events
    error = json.loads(events[-1])["error"]
    assert (error["code"], error["provider"]) == ("stream_cut_off_maybe_billed", "openai")
    text = "".join(choice["delta"].get("content") or "" for event in events[:-1]
                   for choice in json.loads(event).get("choices", []))
    assert text == "The answer is"
    (row,) = harness.usage_rows
    assert row["tenant_id"] == tenant_id_for_name("acme") and row["output_tokens"] > 0
    month = budget_scopes(tenant_id_for_name("acme"), None, tenant_monthly_usd=5.0, tenant_daily_usd=None)[0]
    assert int(await ledger._redis.hget(month.ledger_key, "spent") or 0) > 0
