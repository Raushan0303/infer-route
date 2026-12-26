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
from app.budget import rebuild
from app.budget.ledger import BudgetLedger, budget_scopes, to_nanos
from app.gateway import routes, usage
from app.gateway.tenancy import tenant_id_for_name
from app.gateway.usage_outbox import UsageOutbox
from prometheus_client import REGISTRY
from tests.postgres_server import migrated
from tests.redis_server import delete_money_keys, real_redis

REAL_LOG_USAGE = routes._log_usage  # taken before a harness swaps in its capture
NOW = datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)


@pytest_asyncio.fixture
async def usage_db(fresh_dsn, monkeypatch, tmp_path):
    db = await migrated(fresh_dsn)
    for module in (routes, usage, rebuild):
        monkeypatch.setattr(module, "db", db)
    monkeypatch.setattr(routes, "_outbox", UsageOutbox(tmp_path / "usage_outbox.jsonl"))
    yield db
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
    pool = await db.get_pool()
    async with pool.acquire() as conn:
        await conn.execute(
            "INSERT INTO usage_log (tenant_id, provider, model, cost_usd, cost_usd_exact, key_id, created_at) "
            "VALUES ($1, 'anthropic', 'claude-haiku-5-5', $2, $3, $4, $5)", tenant_id, cost, exact, key_id, at)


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


def _drift(direction: str) -> float:
    return REGISTRY.get_sample_value("inferroute_budget_ledger_drift_usd", {"direction": direction})


@pytest.mark.asyncio
async def test_a_rebuild_counts_the_rows_still_in_the_outbox_or_refuses(usage_db, monkeypatch):
    """Rows wait for a batch: a ledger rebuilt from usage_log alone would be short of the calls just billed."""
    month = budget_scopes("t-waiting", None, tenant_monthly_usd=None, tenant_daily_usd=None, now=NOW)[0]

    def bill(usd: float) -> None:
        routes._outbox.append({"row": {"tenant_id": "t-waiting", "provider": "p", "model": "m", "input_tokens": 1,
                                       "output_tokens": 1, "cost_usd": usd}, "created_at": NOW.isoformat()})

    bill(1.5)
    assert await rebuild.spent_in_log(month) == 0
    assert await routes.spent_on_record(month) == to_nanos(1.5)

    async def refuse(rows):
        raise ConnectionRefusedError("Postgres takes no writes")

    bill(2.0)
    monkeypatch.setattr(routes, "_insert_batch", refuse)
    with pytest.raises(RuntimeError, match="could not be written"):  # never $1.50, which the tenant is past
        await routes.spent_on_record(month)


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
    harness.set_state(budget_ledger=BudgetLedger(ledger_redis, spend_log=routes.spent_on_record))
    await harness.keys.set_tenant_limits("acme", Limits(monthly_usd=0.05))
    key = await harness.issue("acme")
    statuses = []
    while 402 not in statuses and len(statuses) < 60:
        statuses.append((await harness.chat(key, max_tokens=200)).status_code)
    assert statuses[-1] == 402 and set(statuses[:-1]) == {200}
    month = budget_scopes(tenant_id_for_name("acme"), None, tenant_monthly_usd=None, tenant_daily_usd=None)[0]
    spent = int(await ledger_redis.hget(month.ledger_key, "spent"))
    assert spent == await routes.spent_on_record(month)  # every billed call has its row, in usage_log or on its way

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
