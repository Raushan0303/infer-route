"""The nightly reconcile's arithmetic, its report, and the loop that runs it (Q-03).

ci/mutate.py planted bugs here that the suite let through: a drift one nano-dollar past what rounding
explains that went unreported, a raised amount with the wrong sign, a report logged at the wrong level,
and a nightly loop that never slept, never ran, or kept running after stop(). These run on fakeredis;
tests/budget/test_rebuild_postgres.py has the ones that need usage_log itself.
"""
import asyncio
import logging
from datetime import datetime, timezone

import fakeredis
import pytest

from app.budget import rebuild
from app.budget.ledger import BudgetLedger, budget_scopes
from app.budget.rebuild import NightlyReconcile, ReconcileReport, _Logged

NOW = datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)


@pytest.fixture
def redis():
    return fakeredis.FakeAsyncRedis(decode_responses=True)


async def scope_spending(redis, tenant: str, nanos: int):
    month = budget_scopes(tenant, None, tenant_monthly_usd=None, tenant_daily_usd=None, now=NOW)[0]
    await redis.hset(month.ledger_key, mapping={"spent": nanos, "rebuilt": 1})
    return month


@pytest.mark.asyncio
@pytest.mark.parametrize("ledger_nanos, below, above, raised", [
    (1_000_000_000 - 2, 0, 0, []),  # 2 rows, 2 nanos under: rounding, not drift
    (1_000_000_000 - 3, 3, 0, [3]),  # one nano more: raised to the log, by exactly that
    (1_000_000_000 + 2, 0, 0, []),
    (1_000_000_000 + 3, 0, 3, []),  # above the log: reported, never lowered
], ids=["under-by-rounding", "under", "over-by-rounding", "over"])
async def test_drift_past_what_rounding_each_row_explains_is_reported_and_only_drift_below_is_raised(
        redis, ledger_nanos, below, above, raised):
    month = await scope_spending(redis, "t1", ledger_nanos)
    report = ReconcileReport()
    await rebuild._reconcile_tenant(BudgetLedger(redis), [(month, _Logged(1_000_000_000, rows=2))], report)
    assert (report.scopes, report.below_log_nanos, report.above_log_nanos) == (1, below, above)
    assert report.raised == [(month.ledger_key, amount) for amount in raised]
    assert int(await redis.hget(month.ledger_key, "spent")) == ledger_nanos + sum(raised)


@pytest.mark.asyncio
@pytest.mark.parametrize("settled_meanwhile", [1_000_000, 1_000_005], ids=["to-the-log", "past-the-log"])
async def test_a_ledger_that_a_settle_brought_up_first_is_not_reported_as_raised(redis, settled_meanwhile):
    # The settle lands between the read that found the ledger short and the write that would raise it.
    month = await scope_spending(redis, "t1", 1_000)
    ledger, report = BudgetLedger(redis), ReconcileReport()
    raise_to_log = ledger.raise_to_log

    async def after_a_settle(below):
        await redis.hset(month.ledger_key, "spent", settled_meanwhile)
        return await raise_to_log(below)

    ledger.raise_to_log = after_a_settle
    await rebuild._reconcile_tenant(ledger, [(month, _Logged(1_000_000, rows=2))], report)
    assert report.raised == []  # not a raise of 0, nor of -5: the log and the metric would count a ledger raised
    assert int(await redis.hget(month.ledger_key, "spent")) == settled_meanwhile


def test_a_reconcile_that_raised_ledgers_warns_and_names_the_five_largest(caplog):
    report = ReconcileReport(scopes=9, below_log_nanos=21_000_000_000)
    report.raised = [(f"budget:{{t{i}}}:tenant:month:2026-12", i * 1_000_000_000) for i in range(1, 7)]
    with caplog.at_level(logging.INFO, logger="inferroute"):
        rebuild._publish(report)
    (record,) = [r for r in caplog.records if "Budget reconcile" in r.getMessage()]
    assert record.levelno == logging.WARNING
    named = [f"t{i}" for i in range(1, 7) if f"{{t{i}}}" in record.getMessage()]
    assert named == ["t2", "t3", "t4", "t5", "t6"]  # the largest five; t1's $1 is left out


def test_a_reconcile_that_raised_nothing_is_an_info_line(caplog):
    with caplog.at_level(logging.INFO, logger="inferroute"):
        rebuild._publish(ReconcileReport(scopes=3))
    (record,) = [r for r in caplog.records if "Budget reconcile" in r.getMessage()]
    assert record.levelno == logging.INFO and "none below it" in record.getMessage()


class Counted(NightlyReconcile):
    """The loop under test, with its wait and its run replaced: what it waits for and how often it runs."""

    def __init__(self, redis, wait_s: float):
        super().__init__(BudgetLedger(redis), redis, hour_utc=3, settle_margin_s=900)
        self.wait_s = wait_s
        self.runs = 0
        self.ran = asyncio.Event()

    def seconds_until_next_run(self, now):
        return self.wait_s

    async def run_once(self, now=None):
        self.runs += 1
        self.ran.set()
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_the_loop_runs_when_its_hour_comes_and_stop_ends_it(redis):
    nightly = Counted(redis, wait_s=0)
    nightly.start()
    await asyncio.wait_for(nightly.ran.wait(), 1)
    task = nightly._task
    await asyncio.wait_for(nightly.stop(), 1)
    assert task.done() and nightly._task is None
    runs = nightly.runs
    for _ in range(20):
        await asyncio.sleep(0)
    assert nightly.runs == runs  # stopped: no run after stop()
    await nightly.stop()  # a second stop is harmless


@pytest.mark.asyncio
async def test_the_loop_waits_for_its_hour_before_it_runs(redis):
    nightly = Counted(redis, wait_s=3600)
    nightly.start()
    for _ in range(20):
        await asyncio.sleep(0)
    assert nightly.runs == 0
    await asyncio.wait_for(nightly.stop(), 1)


@pytest.mark.asyncio
async def test_run_once_takes_the_lock_of_the_night_it_is_given(redis, monkeypatch):
    async def reconciled(ledger, *, now, settle_margin_s):
        return ReconcileReport(scopes=now.day)
    monkeypatch.setattr(rebuild, "reconcile", reconciled)
    nightly = NightlyReconcile(BudgetLedger(redis), redis, hour_utc=3, settle_margin_s=900)
    night = datetime(2026, 1, 2, 3, 0, tzinfo=timezone.utc)
    report = await nightly.run_once(night)
    assert report.scopes == 2  # reconciled as of the night given, not the wall clock's
    assert await redis.exists("budget:reconcile:20260102") == 1
    assert await nightly.run_once(night) is None
