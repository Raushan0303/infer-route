"""The ledger against a real usage_log: rebuilt from it after a FLUSHALL, and reconciled with it each night.

Skipped without INFERROUTE_TEST_POSTGRES_DSN (tests/postgres_server.py) and,
for the Redis half, INFERROUTE_TEST_REDIS_URL. The FLUSHALL test empties the
whole Redis, so it also needs INFERROUTE_TEST_REDIS_FLUSHABLE=1: set it only
for a Redis of the suite's own.
"""
import asyncio
import os
from datetime import datetime, timedelta, timezone

import pytest
import pytest_asyncio

from app.auth.keys import Limits
from app.budget import rebuild, shared_runs
from app.budget.hold import BudgetHold
from app.budget.ledger import BudgetLedger, budget_scopes, to_nanos
from app.budget.rebuild import WaitingRows
from app.budget.shared_runs import rebuilds_at_once
from app.core.config import settings
from app.core.database import Database
from app.gateway import routes, usage, usage_writer
from app.gateway.tenancy import tenant_id_for_name
from app.gateway.usage_outbox import UsageOutbox
from app import main
from app.main import _tokens_on_record
from app.ratelimit import quota as quota_module
from app.ratelimit.quota import QuotaEnforcer, TokenSumTooSlow
from prometheus_client import REGISTRY
from tests.budget.test_shared_runs import once_so_many_wait
from tests.postgres_server import migrated
from tests.redis_server import delete_money_keys, real_redis

REAL_LOG_USAGE = routes._log_usage  # taken before a harness swaps in its capture
NOW = datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)


@pytest.fixture(autouse=True)
def _no_run_is_slow(monkeypatch):
    """However loaded the machine is: a slow run starts again (app/budget/shared_runs.py), and these tests count sums."""
    monkeypatch.setattr(shared_runs, "QUICK_S", 3600)


@pytest_asyncio.fixture
async def usage_db(fresh_dsn, monkeypatch, tmp_path):
    db = await migrated(fresh_dsn)
    async with (await db.get_pool()).acquire() as conn:  # nothing to add once the schema has it
        await conn.execute("ALTER TABLE usage_log ADD COLUMN IF NOT EXISTS charged_usd NUMERIC(20, 10)")
    for module in (usage_writer, usage, rebuild):
        monkeypatch.setattr(module, "db", db)
    monkeypatch.setattr(usage_writer, "_outbox", UsageOutbox(tmp_path / "usage_outbox.jsonl"))
    yield db
    await db.close()


@pytest_asyncio.fixture
async def app_pool(usage_db, fresh_dsn, monkeypatch):
    """usage_db through a pool of 10, as the app has: migrated() opens one of 4 (SK-MONEY-21)."""
    monkeypatch.setattr(settings, "postgres_pool_max_size", 10)
    db = Database()
    await db.connect(fresh_dsn, 1, settings.postgres_pool_max_size)
    for module in (usage_writer, usage, rebuild):
        monkeypatch.setattr(module, "db", db)
    yield await db.get_pool()
    await db.close()


@pytest.fixture
def harness(monkeypatch, tmp_path):
    from tests.gateway.app_harness import Harness
    harness = Harness(monkeypatch, tmp_path)
    yield harness
    harness.restore()


@pytest_asyncio.fixture
async def ledger_redis():
    client = await real_redis()
    await delete_money_keys(client)
    yield client
    await delete_money_keys(client)
    await client.aclose()


async def insert(db, tenant_id: str, *, cost=None, exact=None, key_id=None, at: datetime = NOW) -> None:
    await insert_row(db, tenant_id=tenant_id, cost_usd=cost, cost_usd_exact=exact, key_id=key_id, created_at=at)


async def insert_row(db, **values) -> None:
    """A usage row with these columns; the rest are the table's defaults."""
    row = {"provider": "anthropic", "model": "claude-haiku-5-5", "created_at": NOW} | values
    places = ", ".join(f"${i}" for i in range(1, len(row) + 1))
    pool = await db.get_pool()
    async with pool.acquire() as conn:
        await conn.execute(f"INSERT INTO usage_log ({', '.join(row)}) VALUES ({places})", *row.values())


@pytest.mark.asyncio
async def test_spent_in_log_sums_the_scopes_own_rows_for_its_own_period(usage_db):
    await insert(usage_db, "t1", exact=1.2345678901)
    await insert(usage_db, "t1", cost=0.5)  # a row from before cost_usd_exact
    await insert(usage_db, "t1", cost=None)  # unknown cost: nothing to add
    await insert(usage_db, "t1", exact=2.0, key_id="key_a")
    await insert(usage_db, "t1", exact=7.0, at=NOW - timedelta(days=30))  # last month
    await insert(usage_db, "t1", exact=3.0, at=NOW - timedelta(days=1))  # this month, not today
    await insert(usage_db, "t2", exact=9.0)
    month, day, key_month, key_day = budget_scopes("t1", "key_a", tenant_monthly_usd=None, tenant_daily_usd=None,
                                                   now=NOW)
    assert await rebuild.spent_in_log(month) == to_nanos(1.2345678901 + 0.5 + 2.0 + 3.0)
    assert await rebuild.spent_in_log(day) == to_nanos(1.2345678901 + 0.5 + 2.0)
    assert await rebuild.spent_in_log(key_month) == await rebuild.spent_in_log(key_day) == to_nanos(2.0)


async def insert_charged_calls(db, tenant_id: str, at: datetime) -> float:
    """Calls whose charge to the cap is not their cost, and one from before the column; what they were charged."""
    for cost, exact, charged in [
        (None, None, 15.0),  # never answered: its cost is unknown, and it was charged its bound
        (0.02, 0.02, 1.5),  # a stream that broke off: the cost is a floor, and the whole hold was charged
        (0.25, 0.25, 0.25),
        (0.5, 0.5, 0.0),  # a cost the tenant was not charged for
        (3.0, None, None),  # written before charged_usd
    ]:
        await insert_row(db, tenant_id=tenant_id, cost_usd=cost, cost_usd_exact=exact, charged_usd=charged,
                         created_at=at)
    return 15.0 + 1.5 + 0.25 + 3.0


@pytest.mark.asyncio
async def test_a_rebuilt_ledger_has_what_each_call_was_charged_not_what_it_cost(usage_db):
    # Rebuilt from the costs, the cap reopened by $16.48 for the first two alone (MONEY-N4).
    charged = await insert_charged_calls(usage_db, "t-charged", NOW)
    for scope in budget_scopes("t-charged", None, tenant_monthly_usd=None, tenant_daily_usd=None, now=NOW):
        assert await rebuild.spent_in_log(scope) == to_nanos(charged)


@pytest.mark.asyncio
async def test_the_reconcile_raises_a_ledger_to_what_was_charged(usage_db, ledger_redis):
    charged = await insert_charged_calls(usage_db, "t-charged", NOW - timedelta(hours=1))
    ledger = BudgetLedger(ledger_redis)
    scopes = budget_scopes("t-charged", None, tenant_monthly_usd=None, tenant_daily_usd=None, now=NOW)
    await ledger.settle(scopes, None, charged)
    assert (await rebuild.reconcile(ledger, now=NOW)).raised == []  # level with the log: nothing to report either
    await ledger_redis.delete(scopes[0].ledger_key)
    assert (await rebuild.reconcile(ledger, now=NOW)).raised == [(scopes[0].ledger_key, to_nanos(charged))]


@pytest.mark.asyncio
async def test_tokens_in_log_sums_what_a_quota_counts(usage_db):
    async def insert(**values):
        await insert_row(usage_db, **({"tenant_id": "t1", "input_tokens": 100, "output_tokens": 10} | values))

    await insert()
    await insert(key_id="key_a", output_tokens=20)
    await insert(created_at=NOW - timedelta(days=1), input_tokens=1000)
    await insert(cache_hit=True)  # used nothing
    await insert(purpose="gateway_internal")  # the gateway's own call: never held against a quota
    await insert(tenant_id="t2")
    midnight = NOW.replace(hour=0)
    assert await rebuild.tokens_in_log("t1", None, midnight) == 110 + 120
    assert await rebuild.tokens_in_log("t1", None, midnight.replace(day=1)) == 110 + 120 + 1010
    assert await rebuild.tokens_in_log("t1", "key_a", midnight) == 120
    assert await rebuild.tokens_in_log("nobody", None, midnight) == 0


@pytest.mark.asyncio
async def test_a_quota_redis_lost_is_rebuilt_from_usage_log_and_the_rows_waiting_for_it(usage_db, ledger_redis):
    """As app/main.py builds it: a tenant at its limit stays refused after Redis lost its counters (MONEY-N3)."""
    now = datetime.now(timezone.utc)
    await insert_row(usage_db, tenant_id="t-quota", input_tokens=500, output_tokens=100, created_at=now)
    usage_writer._outbox.append({"row": {"tenant_id": "t-quota", "provider": "p", "model": "m", "input_tokens": 300,
                                   "output_tokens": 50, "cost_usd": 0.1}, "created_at": now.isoformat()})
    quota = QuotaEnforcer(ledger_redis, token_log=_tokens_on_record)
    refused, _ = await quota.reserve("t-quota", 51, daily_limit=1000, on_outage="closed")
    assert not refused.allowed and refused.daily_remaining == 50
    assert await quota.used("t-quota") == (950, 950)


def _bill_a_call(tenant_id: str, tokens: int, key_id: str | None = None) -> None:
    """A call just served: its row waits in the outbox."""
    usage_writer._outbox.append({"row": {"tenant_id": tenant_id, "provider": "p", "model": "m", "input_tokens": tokens,
                                   "output_tokens": 0, "cost_usd": 0.1, "key_id": key_id},
                           "created_at": datetime.now(timezone.utc).isoformat()})


@pytest.mark.asyncio
async def test_a_quota_waits_for_the_rows_another_pass_is_writing(usage_db, ledger_redis, monkeypatch):
    # The pass that finds another one busy writes nothing: the quota was rebuilt without those rows, for good.
    _bill_a_call("t-busy", 1000)
    writing, go_on = asyncio.Event(), asyncio.Event()
    insert_batch = usage_writer._insert_batch

    async def slow(rows):
        writing.set()
        await go_on.wait()
        return await insert_batch(rows)

    monkeypatch.setattr(usage_writer, "_insert_batch", slow)
    other_pass = asyncio.create_task(usage_writer.replay_usage_outbox())
    await writing.wait()
    quota = QuotaEnforcer(ledger_redis, token_log=_tokens_on_record)
    call = asyncio.create_task(quota.reserve("t-busy", 100, daily_limit=1000, on_outage="closed"))
    await asyncio.wait([call], timeout=0.2)
    assert not call.done()
    go_on.set()
    refused, _ = await call
    await other_pass
    assert not refused.allowed
    assert await quota.used("t-busy") == (1000, 1000)


@pytest.mark.asyncio
async def test_a_quota_is_not_marked_whole_while_its_rows_cannot_be_written(usage_db, ledger_redis, monkeypatch):
    _bill_a_call("t-refused", 1000)
    insert_batch = usage_writer._insert_batch

    async def refuse(rows):
        raise ConnectionRefusedError("Postgres takes no writes")

    monkeypatch.setattr(usage_writer, "_insert_batch", refuse)
    now = [100.0]
    quota = QuotaEnforcer(ledger_redis, token_log=_tokens_on_record, clock=lambda: now[0])
    allowed, hold = await quota.reserve("t-refused", 100, daily_limit=1000, on_outage="closed")
    assert allowed.allowed  # a Postgres outage refuses nobody
    await hold.release()

    monkeypatch.setattr(usage_writer, "_insert_batch", insert_batch)
    now[0] += 30
    refused, _ = await quota.reserve("t-refused", 100, daily_limit=1000, on_outage="closed")
    assert not refused.allowed
    assert await quota.used("t-refused") == (1000, 1000)


@pytest.mark.asyncio
async def test_a_tenants_slow_sum_is_told_apart_from_a_postgres_that_is_away(usage_db, monkeypatch):
    # Postgres stops the sum and says so. Its limit is made short, not the wait: a loaded machine changes nothing.
    monkeypatch.setattr(rebuild, "_SUM_TIME_SHARE", 0.0001)
    monkeypatch.setattr(rebuild, "_TOKENS_SQL", rebuild._TOKENS_SQL + " AND pg_sleep(600) IS NOT NULL")
    await insert_row(usage_db, tenant_id="t-slow", input_tokens=1)
    with pytest.raises(TokenSumTooSlow):
        await rebuild.tokens_in_log("t-slow", None, NOW - timedelta(days=1), within_s=300)
    async with (await usage_db.get_pool()).acquire() as conn:  # the limit was that sum's alone
        assert await conn.fetchval("SHOW statement_timeout") == "0"


@pytest.mark.asyncio
async def test_a_burst_of_one_tenants_slow_sums_leaves_the_others_their_rebuilds(usage_db, app_pool, ledger_redis,
                                                                                monkeypatch):
    # Each call summed for itself: from about 30 at once the pool's 10 connections were gone, a small tenant at its
    # limit was let in, and nobody's counter was rebuilt for 30 s (SK-MONEY-15).
    # The limits are long, so that a loaded machine is not taken for a full pool.
    lock = 734_519
    for module, name in ((rebuild, "REBUILD_QUERY_TIMEOUT_S"), (main, "REBUILD_QUERY_TIMEOUT_S"),
                         (quota_module, "_REBUILD_WAIT_S")):
        monkeypatch.setattr(module, name, 60.0)
    monkeypatch.setattr(rebuild, "_TOKENS_SQL", rebuild._TOKENS_SQL.replace(
        "SELECT ", f"SELECT (CASE WHEN $1 = 't-big' THEN (SELECT 0 FROM pg_advisory_xact_lock_shared({lock})) "
                   "ELSE 0 END) + ", 1))
    await insert_row(usage_db, tenant_id="t-small", input_tokens=2000, created_at=datetime.now(timezone.utc))
    quota = QuotaEnforcer(ledger_redis, token_log=_tokens_on_record)
    assert app_pool.get_max_size() == 10
    async with (await usage_db.get_pool()).acquire() as conn:  # not one of the app's connections
        await conn.execute(f"SELECT pg_advisory_lock({lock})")
        burst = [asyncio.create_task(quota.reserve("t-big", 1, daily_limit=2000)) for _ in range(60)]
        while not quota._rebuilds._runs:  # noqa: ASYNC110 - a dict, with no event to wait on
            await asyncio.sleep(0.01)
        refused, _ = await quota.reserve("t-small", 500, daily_limit=2000)
        assert not refused.allowed
        await conn.execute(f"SELECT pg_advisory_unlock({lock})")
    assert all(result.allowed for result, _ in await asyncio.gather(*burst))
    assert quota._log_asked_again_at < 0  # usage_log was never taken to be away


class Queries(list):
    """Every sum sent to Postgres, held back until `go_on`."""

    def __init__(self):
        super().__init__()
        self.go_on = asyncio.Event()
        self.go_on.set()


@pytest.fixture
def queries(monkeypatch) -> Queries:
    sent, answered_within = Queries(), rebuild._answered_within

    async def noted(seconds, query):
        sent.append(query)
        await sent.go_on.wait()
        return await answered_within(seconds, query)

    monkeypatch.setattr(rebuild, "_answered_within", noted)
    return sent


@pytest.mark.asyncio
async def test_a_tenants_keys_are_summed_by_one_query_each_with_its_own_tokens(usage_db, queries):
    for i, key in enumerate(("key_a", "key_b", "key_c", None)):
        await insert_row(usage_db, tenant_id="t1", key_id=key, input_tokens=100 + i, charged_usd=i)
    await insert_row(usage_db, tenant_id="t2", key_id="key_a", input_tokens=5000, charged_usd=50)
    _bill_a_call("t1", 7, key_id="key_b")  # its row waits in the outbox
    midnight = NOW.replace(hour=0)
    asked = [("t1", "key_a"), ("t1", "key_b"), ("t1", "key_b"), ("t1", "none"), ("t2", "key_a")]
    assert await asyncio.gather(*(_tokens_on_record(tenant, key, midnight) for tenant, key in asked)) \
        == [100, 108, 108, 0, 5000]
    assert len(queries) == 2  # one for each tenant

    queries.clear()
    scopes = {(tenant, key): budget_scopes(tenant, key, tenant_monthly_usd=None, tenant_daily_usd=None, now=NOW)[2]
              for tenant, key in asked}
    assert await asyncio.gather(*(usage_writer.spent_on_record(scopes[each]) for each in asked)) \
        == [0, to_nanos(1.1), to_nanos(1.1), 0, to_nanos(50)]
    assert len(queries) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("day_alone", [False, True])
async def test_a_tenants_month_and_day_are_summed_by_one_query(usage_db, queries, day_alone):
    await insert_charged_calls(usage_db, "t1", NOW)
    await insert_row(usage_db, tenant_id="t1", charged_usd=4, created_at=NOW - timedelta(days=1))
    await insert_row(usage_db, tenant_id="t1", charged_usd=8, created_at=NOW - timedelta(days=30))
    await insert_row(usage_db, tenant_id="t1", charged_usd=16, created_at=NOW + timedelta(days=1))
    month, day = budget_scopes("t1", None, tenant_monthly_usd=None, tenant_daily_usd=None, now=NOW)
    today = await rebuild.spent_in_log(day)
    queries.clear()
    scopes = [day] if day_alone else [month, day]
    assert await asyncio.gather(*(rebuild.spent_in_log(scope) for scope in scopes)) \
        == [today + to_nanos(4 + 16), today][-len(scopes):]
    assert today == to_nanos(19.75) and len(queries) == 1


@pytest.mark.asyncio
async def test_forty_keys_cost_a_few_sums_in_dollars_and_in_tokens(usage_db, ledger_redis, queries):
    # One sum each and the tenant's own again for each: 160, one after another (SK-MONEY-17).
    now = datetime.now(timezone.utc)
    keys = [f"key_{i}" for i in range(40)]
    for key in keys:
        await insert_row(usage_db, tenant_id="t-keys", key_id=key, input_tokens=2000, charged_usd=1.0, created_at=now)
    ledger = BudgetLedger(ledger_redis, spend_log=usage_writer.spent_on_record)
    queries.go_on = once_so_many_wait(ledger._rebuilds, 4 * len(keys))
    every = [budget_scopes("t-keys", key, tenant_monthly_usd=100, tenant_daily_usd=100, key_monthly_usd=2,
                           key_daily_usd=2, now=now) for key in keys]
    await asyncio.gather(*(ledger.reserve(scopes, 0.5) for scopes in every))
    assert [balance.spent_usd for balance in await ledger.balances(every[7])] == [40.0, 40.0, 1.0, 1.0]
    assert len(queries) == 3  # the tenant's month and day in one, the keys' months, and their days

    queries.clear()
    quota = QuotaEnforcer(ledger_redis, token_log=_tokens_on_record)
    queries.go_on = once_so_many_wait(quota._rebuilds, len(keys))
    results = await asyncio.gather(*(quota.reserve(f"t-keys:key:{key}", 1, daily_limit=2000) for key in keys))
    assert not any(result.allowed for result, _ in results)
    print(len(queries))
    assert len(queries) <= 4  # for each window one that began with the first key, and one for the rest


@pytest.mark.asyncio
async def test_every_quota_the_app_rebuilds_at_once_waits_for_one_pass(usage_db, ledger_redis, monkeypatch):
    # The pass is held until every rebuild that may run at once waits for the rows: each with a wait of its own
    # would have started another by then. (Unheld, it was often over first, and the test saw nothing.)
    passes, waiting, all_wait = 0, 0, asyncio.Event()
    replay_pass, written = usage_writer._replay_pass, WaitingRows.written

    async def counted():
        nonlocal passes
        passes += 1
        await all_wait.wait()
        return await replay_pass()

    async def noted(self):
        nonlocal waiting
        waiting += 1
        if waiting == rebuilds_at_once():
            asyncio.get_running_loop().call_soon(all_wait.set)  # once this one has done what it does first
        return await written(self)

    monkeypatch.setattr(usage_writer, "_replay_pass", counted)
    monkeypatch.setattr(WaitingRows, "written", noted)
    quota = QuotaEnforcer(ledger_redis, token_log=_tokens_on_record)
    for i in range(20):
        _bill_a_call(f"t-herd-{i}", 1000)
    results = await asyncio.gather(*(quota.reserve(f"t-herd-{i}", 100, daily_limit=1000, on_outage="closed")
                                     for i in range(20)))
    assert not any(result.allowed for result, _ in results)
    assert passes == 1


def _drift(direction: str) -> float:
    return REGISTRY.get_sample_value("inferroute_budget_ledger_drift_usd", {"direction": direction})


@pytest.mark.asyncio
async def test_a_rebuild_counts_the_rows_still_in_the_outbox_or_refuses(usage_db, monkeypatch):
    """Rows wait for a batch: a ledger rebuilt from usage_log alone would be short of the calls just billed."""
    month = budget_scopes("t-waiting", None, tenant_monthly_usd=None, tenant_daily_usd=None, now=NOW)[0]

    def bill(usd: float) -> None:
        usage_writer._outbox.append({"row": {"tenant_id": "t-waiting", "provider": "p", "model": "m", "input_tokens": 1,
                                       "output_tokens": 1, "cost_usd": usd}, "created_at": NOW.isoformat()})

    bill(1.5)
    assert await rebuild.spent_in_log(month) == 0
    assert await usage_writer.spent_on_record(month) == to_nanos(1.5)

    async def refuse(rows):
        raise ConnectionRefusedError("Postgres takes no writes")

    bill(2.0)
    monkeypatch.setattr(usage_writer, "_insert_batch", refuse)
    with pytest.raises(RuntimeError, match="could not be written"):  # never $1.50, which the tenant is past
        await usage_writer.spent_on_record(month)


@pytest.mark.asyncio
async def test_reconcile_raises_a_ledger_below_the_log_and_only_reports_one_above(usage_db, ledger_redis):
    ledger = BudgetLedger(ledger_redis)
    now = NOW
    hour_ago = now - timedelta(hours=1)
    below, above, fresh = "t-below", "t-above", "t-fresh"
    await insert(usage_db, below, exact=4.0, key_id="key_a", at=hour_ago)
    await insert(usage_db, above, exact=1.0, at=hour_ago)
    await insert(usage_db, fresh, exact=5.0, at=now - timedelta(seconds=30))  # its hold may not have settled yet
    below_scopes = budget_scopes(below, "key_a", tenant_monthly_usd=None, tenant_daily_usd=None, now=now)
    await ledger.settle(below_scopes, None, 1.0)  # Redis lost $3 of it
    above_scopes = budget_scopes(above, None, tenant_monthly_usd=None, tenant_daily_usd=None, now=now)
    await ledger.settle(above_scopes, None, 1.5)  # an unknown cost charged at its bound

    report = await rebuild.reconcile(ledger, now=now, settle_margin_s=900)

    for scope in below_scopes:
        assert int(await ledger_redis.hget(scope.ledger_key, "spent")) == to_nanos(4.0), scope.ledger_key
    assert int(await ledger_redis.hget(above_scopes[0].ledger_key, "spent")) == to_nanos(1.5)  # never lowered
    fresh_month = budget_scopes(fresh, None, tenant_monthly_usd=None, tenant_daily_usd=None, now=now)[0]
    assert await ledger_redis.hget(fresh_month.ledger_key, "spent") is None  # within the margin: left alone
    # $3 short in the tenant's and the key's month and day; $0.50 over in the other tenant's month and day.
    assert report.below_log_nanos == to_nanos(3.0) * 4
    assert report.above_log_nanos == to_nanos(0.5) * 2
    assert _drift("ledger_below_log") == 12.0 and _drift("ledger_above_log") == 1.0
    assert len(report.raised) == 4


@pytest.mark.asyncio
async def test_one_instance_reconciles_each_night(usage_db, ledger_redis):
    night = datetime.now(timezone.utc).replace(hour=3, minute=0, second=0, microsecond=0)
    await ledger_redis.delete(f"budget:reconcile:{night:%Y%m%d}")
    first, second = (rebuild.NightlyReconcile(BudgetLedger(ledger_redis), ledger_redis, hour_utc=3,
                                              settle_margin_s=900) for _ in range(2))
    try:
        assert await first.run_once(night) is not None
        assert await second.run_once(night) is None  # the other instance took tonight's lock
    finally:
        await ledger_redis.delete(f"budget:reconcile:{night:%Y%m%d}")
    assert first.seconds_until_next_run(night.replace(hour=2)) == 3600
    assert first.seconds_until_next_run(night) == 86_400


@pytest.mark.asyncio
@pytest.mark.skipif(os.environ.get("INFERROUTE_TEST_REDIS_FLUSHABLE") != "1",
                    reason="FLUSHALL needs a Redis the suite owns: INFERROUTE_TEST_REDIS_FLUSHABLE=1")
async def test_a_flushall_mid_month_leaves_a_capped_tenant_at_its_cap(harness, monkeypatch, usage_db,
                                                                      ledger_redis):
    """The real app: a capped tenant spends to its cap, Redis loses everything, and the cap still holds."""
    monkeypatch.setattr(routes, "_log_usage", REAL_LOG_USAGE)
    harness.sonnet()
    harness.keys_mode()
    harness.set_state(budget_ledger=BudgetLedger(ledger_redis, spend_log=usage_writer.spent_on_record))
    await harness.keys.set_tenant_limits("acme", Limits(monthly_usd=0.05))
    key = await harness.issue("acme")
    statuses = []
    while 402 not in statuses and len(statuses) < 60:
        statuses.append((await harness.chat(key, max_tokens=200)).status_code)
    assert statuses[-1] == 402 and set(statuses[:-1]) == {200}
    month = budget_scopes(tenant_id_for_name("acme"), None, tenant_monthly_usd=None, tenant_daily_usd=None)[0]
    spent = int(await ledger_redis.hget(month.ledger_key, "spent"))
    assert spent == await usage_writer.spent_on_record(month)  # every billed call has its row, in usage_log or on its way

    await ledger_redis.flushall()

    r = await harness.chat(key, max_tokens=200)
    assert r.status_code == 402, r.text
    assert r.json()["error"]["spent_usd"] == pytest.approx(spent / 1e9, abs=1e-9)
    await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_reconcile_sums_every_key_of_a_tenant_into_the_tenants_own_scopes(usage_db, ledger_redis):
    # The tenant's month is its keys' rows and its rows without a key, together: $1 + $2 + $0.50. Each key's
    # own scopes have its rows alone. Found by mutation testing: a sum that lost or reversed a row passed.
    ledger = BudgetLedger(ledger_redis)
    hour_ago = NOW - timedelta(hours=1)
    await insert(usage_db, "t-keys", exact=1.0, key_id="key_1", at=hour_ago)
    await insert(usage_db, "t-keys", exact=2.0, key_id="key_2", at=hour_ago)
    await insert(usage_db, "t-keys", exact=0.5, at=hour_ago)

    report = await rebuild.reconcile(ledger, now=NOW, settle_margin_s=900)

    def spent(key_id):
        return [ledger_redis.hget(scope.ledger_key, "spent") for scope in budget_scopes(
            "t-keys", key_id, tenant_monthly_usd=None, tenant_daily_usd=None, now=NOW)]
    tenant_month, tenant_day, key1_month, key1_day = [int(await value) for value in spent("key_1")]
    _, _, key2_month, key2_day = [int(await value) for value in spent("key_2")]
    assert (tenant_month, tenant_day) == (to_nanos(3.5), to_nanos(3.5))
    assert (key1_month, key1_day, key2_month, key2_day) == (to_nanos(1.0),) * 2 + (to_nanos(2.0),) * 2
    assert report.scopes == 6 and report.below_log_nanos == to_nanos(3.5) * 2 + to_nanos(3.0) * 2


@pytest.mark.asyncio
async def test_reconcile_counts_the_first_of_the_month_and_allows_a_nano_dollar_a_row(usage_db, ledger_redis):
    # Each row rounds to a nano-dollar, so a ledger may differ from the log by one per row and not have drifted.
    ledger = BudgetLedger(ledger_redis)
    first = budget_scopes("t-first", None, tenant_monthly_usd=None, tenant_daily_usd=None, now=NOW)[0]
    await insert(usage_db, "t-first", exact=1.000000002, at=datetime(2026, 12, 1, 0, 30, tzinfo=timezone.utc))
    await ledger.settle([first], None, 1.0)  # the ledger missed 2 nanos of its one row: drift
    level = budget_scopes("t-level", None, tenant_monthly_usd=None, tenant_daily_usd=None, now=NOW)
    await insert(usage_db, "t-level", exact=1.0, at=NOW - timedelta(hours=1))
    await ledger.settle(level, None, 1.000000001)  # 1 nano over in month and day: one row's rounding

    report = await rebuild.reconcile(ledger, now=NOW, settle_margin_s=900)

    assert report.raised == [(first.ledger_key, 2)]
    assert (report.below_log_nanos, report.above_log_nanos) == (2, 0)


@pytest.mark.asyncio
async def test_a_tenant_past_its_token_quota_stays_refused_when_redis_loses_its_keys(harness, monkeypatch, usage_db,
                                                                                    ledger_redis):
    """The real app: a tenant uses its daily tokens, Redis loses every quota key, and the quota still holds."""
    monkeypatch.setattr(routes, "_log_usage", REAL_LOG_USAGE)
    harness.sonnet()
    harness.keys_mode()
    harness.set_state(quota_enforcer=QuotaEnforcer(ledger_redis, token_log=_tokens_on_record))
    await harness.keys.set_tenant_limits("acme", Limits(daily_tokens=2_000))
    key = await harness.issue("acme")
    statuses = []
    while 429 not in statuses and len(statuses) < 60:
        statuses.append((await harness.chat(key, max_tokens=200)).status_code)
    assert statuses[-1] == 429 and set(statuses[:-1]) == {200}

    await delete_money_keys(ledger_redis)

    r = await harness.chat(key, max_tokens=200)
    assert (r.status_code, r.json()["error"]["code"]) == (429, "quota_exceeded")


@pytest.mark.asyncio
async def test_a_call_over_the_end_of_a_month_is_counted_once_after_the_reconcile(usage_db, redis):
    """Held in one month and answered in the next, which is where its row is dated (MONEY-R1)."""
    ledger = BudgetLedger(redis)
    now = datetime.now(timezone.utc)
    held_in, ends_in = (budget_scopes("t-edge", None, tenant_monthly_usd=100, tenant_daily_usd=None, now=at)
                        for at in (now - timedelta(days=40), now))
    hold = BudgetHold(ledger, held_in, await ledger.reserve(held_in, 60.0), "t-edge")
    await hold.settle(50.0)
    async with (await usage_db.get_pool()).acquire() as conn:
        await conn.execute("INSERT INTO usage_log (tenant_id, provider, model, input_tokens, output_tokens, cost_usd, "
                           "cost_usd_exact, charged_usd, created_at) "
                           "VALUES ('t-edge', 'anthropic', 'm', 1, 1, 50, 50, 50, $1)", now)

    report = await rebuild.reconcile(ledger, now=now + timedelta(seconds=1), settle_margin_s=0)

    assert report.raised == [] and (report.below_log_nanos, report.above_log_nanos) == (0, 0)
    assert [balance.spent_usd for balance in await ledger.balances(held_in + ends_in)] == [0, 0, 50, 50]
