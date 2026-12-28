"""GET /v1/usage: cost and tokens over any date range, grouped, and only ever the caller's own."""
import asyncio
from contextlib import asynccontextmanager
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from weakref import WeakValueDictionary

import pytest

from app.auth.keys import Limits
from app.gateway import usage
from app.gateway.tenancy import tenant_id_for_name
from tests.gateway.app_harness import ADMIN_TOKEN


@pytest.fixture(autouse=True)
def no_places_of_another_tests_loop(monkeypatch):
    """The app has one event loop; each test has its own, and a semaphore belongs to one."""
    monkeypatch.setattr(usage, "_places", WeakValueDictionary())
    monkeypatch.setattr(usage, "_turns", WeakValueDictionary())


class FakeUsageDB:
    def __init__(self, rows=None, fail: Exception | None = None):
        self.rows = rows or []
        self.fail = fail
        self.queries: list[tuple[str, tuple]] = []

    async def get_pool(self):
        if self.fail:
            raise self.fail
        db = self

        class Conn:
            async def fetch(self, sql, *args, **_):
                db.queries.append((sql, args))
                return db.rows

        class Pool:
            @asynccontextmanager
            async def acquire(self, **_):
                yield Conn()
        return Pool()


def row(key, requests=1, cost="0.0123456789", **counts):
    values = {"group_key": key, "requests": requests, "cache_hits": 0, "input_tokens": 0, "output_tokens": 0,
              "cache_read_tokens": 0, "cache_write_tokens": 0, "unpriced_requests": 0}
    return {**values, **counts, "cost_usd": Decimal(cost)}


@pytest.fixture
def usage_db(monkeypatch):
    fake = FakeUsageDB()
    monkeypatch.setattr(usage, "db", fake)
    return fake


async def get(harness, key, query=""):
    return await harness.request("GET", f"/v1/usage{query}", key=key)


@pytest.mark.asyncio
async def test_a_tenant_sees_its_own_usage_for_this_month_by_default(harness, usage_db):
    harness.keys_mode()
    key = await harness.issue("acme")
    usage_db.rows = [row("2026-12-01", requests=3, input_tokens=900, output_tokens=90, cost="0.5"),
                     row("2026-12-02", requests=2, cache_hits=1, input_tokens=100, cost="0.25", unpriced_requests=1)]
    r = await get(harness, key)
    assert r.status_code == 200, r.text
    body = r.json()
    sql, args = usage_db.queries[0]
    today = datetime.now(timezone.utc).date()
    assert args[0] == tenant_id_for_name("acme") == body["tenant_id"]
    assert args[1] == datetime(today.year, today.month, 1, tzinfo=timezone.utc)
    assert args[2] == datetime(today.year, today.month, today.day, tzinfo=timezone.utc) + timedelta(days=1)
    assert "to_char(created_at AT TIME ZONE 'UTC', 'YYYY-MM-DD') AS group_key" in sql
    assert body["group_by"] == "day" and [g["key"] for g in body["groups"]] == ["2026-12-01", "2026-12-02"]
    assert body["totals"] == {"requests": 5, "cache_hits": 1, "input_tokens": 1000, "output_tokens": 90,
                              "cache_read_tokens": 0, "cache_write_tokens": 0, "unpriced_requests": 1,
                              "cost_usd": 0.75}
    assert {"daily", "monthly", "reset_at"} <= set(body)  # the fields the endpoint always had


@pytest.mark.asyncio
@pytest.mark.parametrize("group_by,expression", [("model", "model AS group_key"), ("provider", "provider AS group_key"),
                                                 ("key", "key_id AS group_key")])
async def test_grouping_by_a_column(harness, usage_db, group_by, expression):
    harness.keys_mode()
    r = await get(harness, await harness.issue("acme"), f"?group_by={group_by}&start=2026-11-01&end=2026-11-30")
    assert r.status_code == 200
    sql, args = usage_db.queries[0]
    assert expression in sql and len(args) == 3
    assert args[1:] == (datetime(2026, 11, 1, tzinfo=timezone.utc), datetime(2026, 12, 1, tzinfo=timezone.utc))


@pytest.mark.asyncio
async def test_grouping_by_a_metadata_key_binds_the_key(harness, usage_db):
    harness.keys_mode()
    sneaky = "campaign'; DROP TABLE usage_log; --"
    r = await get(harness, await harness.issue("acme"), f"?group_by=metadata.{sneaky}")
    assert r.status_code == 200
    sql, args = usage_db.queries[0]
    assert "metadata ->> $4 AS group_key" in sql and "DROP" not in sql
    assert args[3] == sneaky


@pytest.mark.asyncio
async def test_a_tenant_cannot_read_another_tenants_usage(harness, usage_db):
    harness.keys_mode()
    key = await harness.issue("acme")
    for query in ("?tenant=other", f"?tenant_id={tenant_id_for_name('other')}"):
        r = await get(harness, key, query)
        assert r.status_code == 403 and r.json()["error"]["code"] == "other_tenant"
    assert (await get(harness, key, "?tenant=acme")).status_code == 200  # naming itself is fine
    assert usage_db.queries[0][1][0] == tenant_id_for_name("acme")


@pytest.mark.asyncio
async def test_the_admin_names_the_tenant(harness, usage_db):
    harness.keys_mode()
    await harness.keys.set_tenant_limits("acme", Limits(daily_tokens=5000))
    r = await get(harness, ADMIN_TOKEN, "?tenant=acme")
    assert r.status_code == 200 and r.json()["tenant"] == "acme"
    assert usage_db.queries[0][1][0] == tenant_id_for_name("acme")
    assert r.json()["daily"]["limit"] == 5000  # the tenant's own plan
    by_id = await get(harness, ADMIN_TOKEN, "?tenant_id=t_0123456789abcdef")
    assert by_id.status_code == 200 and usage_db.queries[1][1][0] == "t_0123456789abcdef"
    unnamed = await get(harness, ADMIN_TOKEN)
    assert unnamed.status_code == 400 and unnamed.json()["error"]["code"] == "missing_required_parameter"


@pytest.mark.asyncio
@pytest.mark.parametrize("query,param", [("?start=yesterday", "start"), ("?end=2026-13-01", "end"),
                                         ("?start=2026-12-10&end=2026-12-01", "end"),
                                         ("?start=2025-01-01&end=2026-12-01", "start"),
                                         ("?group_by=week", "group_by"), ("?group_by=metadata.", "group_by")])
async def test_bad_ranges_and_groupings_are_400s(harness, usage_db, query, param):
    harness.keys_mode()
    r = await get(harness, await harness.issue("acme"), query)
    assert r.status_code == 400 and r.json()["error"]["param"] == param
    assert not usage_db.queries


@pytest.mark.asyncio
async def test_a_down_usage_store_still_answers_with_the_live_budget_and_quota(harness, monkeypatch):
    # Changed on purpose: this was a 503, which lost the budget and quota
    # (in Redis, still answering) along with the history (in Postgres).
    monkeypatch.setattr(usage, "db", FakeUsageDB(fail=ConnectionRefusedError("no postgres")))
    harness.keys_mode()
    harness.budgets()
    await harness.keys.set_tenant_limits("acme", Limits(monthly_usd=5.0))
    r = await get(harness, await harness.issue("acme"))
    assert r.status_code == 200
    body = r.json()
    assert body["usage_store"] == "unavailable" and body["totals"] is None and body["groups"] is None
    assert body["budget"]["month"]["cap_usd"] == 5.0
    assert set(body["daily"]) == {"used", "limit", "remaining"}


@pytest.mark.asyncio
async def test_the_budget_shows_the_live_ledger(harness, usage_db):
    harness.sonnet()
    harness.keys_mode()
    harness.budgets()
    await harness.keys.set_tenant_limits("acme", Limits(monthly_usd=5.0))
    key = await harness.issue("acme")
    spent = (await harness.chat(key, max_tokens=500)).json()["cost_usd"]
    budget = (await get(harness, key)).json()["budget"]
    assert budget["month"]["cap_usd"] == 5.0 and budget["month"]["spent_usd"] == spent
    assert budget["month"]["remaining_usd"] == pytest.approx(5.0 - spent)
    assert budget["day"]["cap_usd"] is None and budget["day"]["remaining_usd"] is None


class SlowUsageDB(FakeUsageDB):
    """Each query of the tenants in `slow` takes `takes_s`; the most reads at once are counted."""

    def __init__(self, *slow: str, takes_s: float):
        super().__init__([row("2026-12-01")])
        self.slow, self.takes_s = {tenant_id_for_name(name) for name in slow}, takes_s
        self.now = self.most = 0

    async def get_pool(self):
        db = self

        class Conn:
            async def fetch(self, sql, tenant_id, *args, **_):
                if tenant_id in db.slow:
                    await asyncio.sleep(db.takes_s)
                return db.rows

        class Pool:
            @asynccontextmanager
            async def acquire(self, **_):
                db.now += 1
                db.most = max(db.most, db.now)
                try:
                    yield Conn()
                finally:
                    db.now -= 1
        return Pool()


@pytest.mark.asyncio
@pytest.mark.parametrize("busy,pool", [(2, 10), (4, 10), (1, 5)])
async def test_callers_with_slow_reads_leave_the_others_theirs(harness, monkeypatch, busy, pool):
    """Two of them held both places in turn, for seconds each: every other tenant's history was "unavailable"."""
    noisy = [f"noisy{n}" for n in range(busy)]
    db = SlowUsageDB(*noisy, takes_s=30)
    monkeypatch.setattr(usage, "db", db)
    monkeypatch.setattr(usage.settings, "postgres_pool_max_size", pool)
    monkeypatch.setattr(usage, "QUICK_S", 0.05)
    monkeypatch.setattr(usage, "POOL_ACQUIRE_TIMEOUT_S", 0.5)
    monkeypatch.setattr(usage, "READ_TIMEOUT_S", 3.0)
    harness.keys_mode()
    slow_keys, quiet = [await harness.issue(name) for name in noisy], await harness.issue("quiet")

    async def again_and_again(key):
        while True:
            await get(harness, key)

    loops = [asyncio.create_task(again_and_again(key)) for key in slow_keys]
    try:
        for _ in range(20):
            await asyncio.sleep(0.05)
            assert (await get(harness, quiet)).json()["usage_store"] == "ok"
    finally:
        for task in loops:
            task.cancel()
        await asyncio.gather(*loops, return_exceptions=True)
    assert db.most == 2 and db.now == 0  # and every place given back


@pytest.mark.asyncio
async def test_a_caller_kept_waiting_by_others_is_not_told_that_its_own_reads_are_in_the_way(harness, monkeypatch, caplog):
    monkeypatch.setattr(usage, "db", SlowUsageDB("noisy0", "noisy1", takes_s=2))
    monkeypatch.setattr(usage, "QUICK_S", 30)
    monkeypatch.setattr(usage, "POOL_ACQUIRE_TIMEOUT_S", 0.2)
    harness.keys_mode()
    slow = [asyncio.create_task(get(harness, await harness.issue(name))) for name in ("noisy0", "noisy1")]
    quiet = await harness.issue("quiet")
    await asyncio.sleep(0.1)
    answers = await asyncio.gather(*(get(harness, quiet) for _ in range(5)))
    assert [(r.status_code, r.json()["usage_store"]) for r in answers] == [(200, "unavailable")] * 5
    assert "the reads of other callers take every place" in caplog.text
    assert [(await task).json()["usage_store"] for task in slow] == ["ok", "ok"]


@pytest.mark.asyncio
async def test_a_slow_connect_to_postgres_is_not_cut_off(harness, monkeypatch):
    """Cut off after QUICK_S, it began the pool's 30 s of backoff: key lookups and usage writes were refused too."""
    db = SlowUsageDB(takes_s=0)
    steps, get_pool = [], db.get_pool

    async def slow_connect():
        if "connected" in steps:  # as the app's: the pool is open, and handed out at once
            return await get_pool()
        steps.append("begun")
        await asyncio.sleep(0.3)
        steps.append("connected")
        return await get_pool()

    monkeypatch.setattr(db, "get_pool", slow_connect)
    monkeypatch.setattr(usage, "db", db)
    monkeypatch.setattr(usage, "QUICK_S", 0.05)
    harness.keys_mode()
    assert (await get(harness, await harness.issue("acme"))).json()["usage_store"] == "ok"
    assert steps == ["begun", "connected"]


@pytest.mark.asyncio
async def test_a_caller_waiting_for_a_busy_pool_is_not_told_that_its_own_reads_are_in_the_way(harness, monkeypatch):
    class BusyDB(FakeUsageDB):
        async def get_pool(self):
            class Pool:
                @asynccontextmanager
                async def acquire(self, **_):
                    await asyncio.sleep(1)  # key lookups and usage writes have every connection
                    raise TimeoutError
                    yield
            return Pool()

    monkeypatch.setattr(usage, "db", BusyDB())
    monkeypatch.setattr(usage, "POOL_ACQUIRE_TIMEOUT_S", 0.2)
    monkeypatch.setattr(usage, "READ_TIMEOUT_S", 0.2)
    harness.keys_mode()
    key = await harness.issue("acme")
    answers = await asyncio.gather(*(get(harness, key) for _ in range(3)))
    assert [(r.status_code, r.json()["usage_store"]) for r in answers] == [(200, "unavailable")] * 3


@pytest.mark.asyncio
async def test_a_caller_whose_own_read_is_slow_is_told_to_wait_for_it(harness, monkeypatch):
    monkeypatch.setattr(usage, "db", SlowUsageDB("acme", takes_s=1))
    monkeypatch.setattr(usage, "POOL_ACQUIRE_TIMEOUT_S", 0.2)
    harness.keys_mode()
    key = await harness.issue("acme")
    first = asyncio.create_task(get(harness, key))
    await asyncio.sleep(0.1)
    second = await get(harness, key)
    assert (second.status_code, second.json()["error"]["code"]) == (429, "tenant_concurrency_limit")
    assert (await first).json()["usage_store"] == "ok"


@pytest.mark.asyncio
async def test_the_time_of_a_read_covers_both_of_its_queries(harness, monkeypatch):
    db = SlowUsageDB("acme", takes_s=0.4)
    db.rows = [row(f"run-{n}") for n in range(usage.MAX_GROUPS + 1)]  # more than one answer holds: the totals are asked for
    monkeypatch.setattr(usage, "db", db)
    monkeypatch.setattr(usage, "QUICK_S", 0.05)
    monkeypatch.setattr(usage, "READ_TIMEOUT_S", 0.6)
    harness.keys_mode()
    key = await harness.issue("acme")
    assert (await get(harness, key)).json()["usage_store"] == "unavailable"
    monkeypatch.setattr(usage, "READ_TIMEOUT_S", 5.0)
    assert (await get(harness, key)).json()["has_more"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize("query,param", [("?group_by=metadata.a%00b", "group_by"), ("?after=run%00", "after")])
async def test_a_nul_is_the_callers_mistake_and_no_outage(harness, usage_db, query, param):
    harness.keys_mode()
    r = await get(harness, await harness.issue("acme"), query)
    assert (r.status_code, r.json()["error"]["param"]) == (400, param) and not usage_db.queries


def test_the_query_parser_on_its_own():
    query = usage.parse_usage_query({"group_by": "metadata.run_id"}, "t_x", date(2026, 12, 25))
    assert (query.start, query.end, query.group_by) == (date(2026, 12, 1), date(2026, 12, 25), "metadata.run_id")
    totals, groups = usage.summarize([])
    assert totals["requests"] == 0 and totals["cost_usd"] == 0.0 and groups == []
