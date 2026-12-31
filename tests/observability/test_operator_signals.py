"""Two signals the alerts need that the gateway did not export (package 14, OP-03, OBS-08, MON-09).

- inferroute_usage_outbox_pending_bytes: the outbox had only counters, which
  start at zero in each process while the file outlives it, so after a
  restart nothing said how much of the bill still waited on local disk.
- inferroute_budget_settle_failures_total: a settle Redis could not take was
  only logged, so no alert could see the ledger falling behind.
"""
import asyncio
import os
import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

import fakeredis
import pytest
from prometheus_client import REGISTRY
from prometheus_client.registry import CollectorRegistry

import app.main  # noqa: F401 - registers the outbox gauge on the gateway's registry
from app.adapters.errors import ProviderError
from app.budget.ledger import BudgetLedger
from app.core.config import settings
from app.gateway import usage_writer
from app.gateway.usage_outbox import UsageOutbox
from app.observability.outbox_gauge import FREE_BYTES, MIN_FREE_BYTES, OLDEST_ROW_AGE, PENDING_BYTES, register_outbox_gauge
from tests.budget.test_hold import DownRedis, hold_for


def _pending_bytes(registry=REGISTRY) -> float | None:
    return registry.get_sample_value(PENDING_BYTES)


def test_the_gauge_is_the_size_of_every_row_waiting(tmp_path):
    box = UsageOutbox(tmp_path / "usage_outbox.jsonl")
    registry = CollectorRegistry()
    register_outbox_gauge(lambda: box, registry)
    assert _pending_bytes(registry) == 0

    box.append({"row": {"request_id": "req_1"}})
    box.append({"row": {"request_id": "req_2"}})
    assert _pending_bytes(registry) == box.path.stat().st_size > 0


@pytest.mark.asyncio
async def test_rows_in_a_claim_a_replay_left_unfinished_still_count(tmp_path):
    box = UsageOutbox(tmp_path / "usage_outbox.jsonl")
    registry = CollectorRegistry()
    register_outbox_gauge(lambda: box, registry)
    for n in range(3):
        box.append({"row": {"request_id": f"req_{n}"}})
    before = _pending_bytes(registry)

    async def postgres_is_away(row):
        raise ConnectionRefusedError("Postgres is away")

    assert await box.replay(postgres_is_away) == 0
    assert not box.path.exists() or box.path.stat().st_size == 0, "the rows moved to a claim"
    assert _pending_bytes(registry) == before

    async def postgres_takes_it(row):
        return None

    assert await box.replay(postgres_takes_it) == 3
    assert _pending_bytes(registry) == 0


def test_the_age_is_the_oldest_waiting_row_s_whichever_file_holds_it(tmp_path):
    """Busy and stuck outboxes both hold bytes; the age tells them apart. An earlier build's file counts in both."""
    earlier = UsageOutbox(tmp_path / "usage_outbox.jsonl")
    box = UsageOutbox(tmp_path / "usage_outbox.jsonl.v2", earlier=[earlier.path])
    registry = CollectorRegistry()
    register_outbox_gauge(lambda: box, registry)

    def age() -> float:
        return registry.get_sample_value(OLDEST_ROW_AGE)

    assert age() == 0
    now = datetime.now(timezone.utc)
    box.append({"row": {"request_id": "req_2"}, "created_at": now.isoformat()})
    assert 0 <= age() < 60
    earlier.append({"row": {"request_id": "req_1"}, "created_at": (now - timedelta(minutes=10)).isoformat()})
    assert 590 < age() < 660
    assert _pending_bytes(registry) == box.path.stat().st_size + earlier.path.stat().st_size


def test_a_new_process_reports_rows_an_earlier_one_left(tmp_path):
    """The counters start again at zero; the gauge reads the disk, so it is right after a restart."""
    path = tmp_path / "usage_outbox.jsonl"
    UsageOutbox(path).append({"row": {"request_id": "req_1"}})
    registry = CollectorRegistry()
    register_outbox_gauge(lambda: UsageOutbox(path), registry)  # a fresh outbox object, as at startup
    assert _pending_bytes(registry) == path.stat().st_size


def test_the_free_bytes_are_the_outbox_volume_s_before_its_folder_is_made_too(tmp_path, monkeypatch):
    """RUN-R5: a disk that filled was seen only when a billing row had been lost."""
    asked = []

    def disk_usage(folder):
        asked.append(Path(folder))
        return shutil._ntuple_diskusage(100, 58, 42)

    monkeypatch.setattr("app.gateway.usage_outbox.shutil.disk_usage", disk_usage)
    registry = CollectorRegistry()
    register_outbox_gauge(lambda: UsageOutbox(tmp_path / "not-made-yet" / "outbox.jsonl"), registry)
    assert registry.get_sample_value(FREE_BYTES) == 42
    assert set(asked) == {tmp_path}


def test_a_volume_that_cannot_be_asked_reads_as_full_and_the_scrape_goes_on(tmp_path, monkeypatch):
    def gone(folder):
        raise OSError(5, os.strerror(5))

    monkeypatch.setattr("app.gateway.usage_outbox.shutil.disk_usage", gone)
    registry = CollectorRegistry()
    register_outbox_gauge(lambda: UsageOutbox(tmp_path / "outbox.jsonl"), registry)
    assert registry.get_sample_value(FREE_BYTES) == 0  # no series would page nobody
    assert registry.get_sample_value(MIN_FREE_BYTES) == settings.usage_outbox_min_free_bytes
    assert _pending_bytes(registry) == 0 and registry.get_sample_value(OLDEST_ROW_AGE) == 0


def test_the_gateway_exports_the_outbox_its_routes_write_to(monkeypatch, tmp_path):
    box = UsageOutbox(tmp_path / "elsewhere.jsonl")
    monkeypatch.setattr(usage_writer, "_outbox", box)
    assert _pending_bytes() == 0
    box.append({"row": {"request_id": "req_1"}})
    assert _pending_bytes() == box.path.stat().st_size


def _settle_failures() -> float:
    return REGISTRY.get_sample_value("inferroute_budget_settle_failures_total") or 0.0


@pytest.mark.asyncio
async def test_a_settle_redis_cannot_take_is_counted():
    before = _settle_failures()
    async with await hold_for(BudgetLedger(DownRedis())) as hold:  # uncapped: the call goes ahead
        await hold.settle(0.25)
    assert _settle_failures() == before + 1


@pytest.mark.asyncio
async def test_a_settle_that_reaches_redis_counts_nothing():
    before = _settle_failures()
    ledger = BudgetLedger(fakeredis.FakeAsyncRedis(decode_responses=True))
    async with await hold_for(ledger, monthly_usd=5.0) as hold:
        await hold.settle(0.25)
    assert _settle_failures() == before


# -- inferroute_budget_reconcile_last_success_timestamp_seconds: the cluster's, on every instance ------
#
# One instance a night takes the reconcile lock. A gauge each process kept for itself said 0 on every
# other instance, and on every process started since: BudgetReconcileStale fired for ever on a healthy
# cluster of two (probe_reconcile_gauge.py at the builder's tree: 0.0 after the losing run).

LAST_SUCCESS = "inferroute_budget_reconcile_last_success_timestamp_seconds"


def _last_success() -> float | None:
    return REGISTRY.get_sample_value(LAST_SUCCESS)


def _nightly(redis):
    from app.budget.rebuild import NightlyReconcile
    return NightlyReconcile(BudgetLedger(redis), redis, hour_utc=3, settle_margin_s=900)


@pytest.mark.asyncio
async def test_an_instance_that_did_not_take_the_lock_exports_the_winners_success(monkeypatch):
    from datetime import datetime, timezone

    from app.budget import rebuild

    async def reconciled(ledger, *, now, settle_margin_s):
        report = rebuild.ReconcileReport()
        rebuild._publish(report)
        return report

    monkeypatch.setattr(rebuild, "reconcile", reconciled)
    redis = fakeredis.FakeAsyncRedis(decode_responses=True)
    night = datetime(2026, 12, 26, 3, tzinfo=timezone.utc)
    winner, loser = _nightly(redis), _nightly(redis)
    report = await winner.run_once(night)
    assert report is not None and report.finished_at > 0
    rebuild.budget_reconcile_last_success.set(0)  # the losing process: nothing of its own
    assert await loser.run_once(night) is None
    assert _last_success() == report.finished_at


@pytest.mark.asyncio
async def test_a_process_started_after_the_night_exports_that_nights_success():
    from app.budget.rebuild import LAST_SUCCESS_KEY, budget_reconcile_last_success

    redis = fakeredis.FakeAsyncRedis(decode_responses=True)
    await redis.set(LAST_SUCCESS_KEY, "1798254000.5")
    budget_reconcile_last_success.set(0)  # a fresh process
    nightly = _nightly(redis)
    nightly.seconds_until_next_run = lambda now: 3600.0
    nightly.start()
    try:
        for _ in range(20):
            await asyncio.sleep(0)
    finally:
        await nightly.stop()
    assert _last_success() == 1798254000.5


@pytest.mark.asyncio
async def test_before_any_reconcile_finished_the_clock_starts_at_the_first_instance():
    import time

    from app.budget.rebuild import LAST_SUCCESS_KEY

    redis = fakeredis.FakeAsyncRedis(decode_responses=True)
    before = time.time()
    await _nightly(redis).export_last_success()
    started = float(await redis.get(LAST_SUCCESS_KEY))
    assert before <= started == _last_success()
    await _nightly(redis).export_last_success()  # a second instance, later: the same start
    assert float(await redis.get(LAST_SUCCESS_KEY)) == started == _last_success()


@pytest.mark.asyncio
async def test_a_redis_that_cannot_be_read_leaves_the_gauge_and_raises_nothing():
    from app.budget.rebuild import budget_reconcile_last_success

    class Unreachable(DownRedis):
        async def set(self, *args, **kwargs):
            raise ConnectionError("connection refused")

    budget_reconcile_last_success.set(42.0)
    await _nightly(Unreachable()).export_last_success()
    assert _last_success() == 42.0


def test_the_limit_counters_are_exported_at_zero_before_any_check():
    """A fresh process exports every limit/outcome the code counts, at 0, so the first outage's rise is seen.

    Run in a new interpreter: in this one, other tests have counted already.
    """
    import json
    import subprocess
    import sys

    script = (
        "import json\n"
        "from prometheus_client import REGISTRY\n"
        "import app.observability.metrics  # noqa: F401\n"
        "got = {}\n"
        "for name in ('inferroute_limit_checks_failed_open_total', 'inferroute_limit_checks_without_store_total'):\n"
        "    for metric in REGISTRY.collect():\n"
        "        for sample in metric.samples:\n"
        "            if sample.name == name:\n"
        "                got[name + json.dumps(sample.labels, sort_keys=True)] = sample.value\n"
        "print(json.dumps(got))\n")
    found = json.loads(subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True,
                                      cwd=Path(__file__).resolve().parents[2]).stdout)
    expected = {"inferroute_limit_checks_failed_open_total" + json.dumps({"limit": limit}) for limit in ("quota", "rate")}
    expected |= {"inferroute_limit_checks_without_store_total" + json.dumps({"limit": limit, "outcome": outcome},
                                                                              sort_keys=True)
                 for limit, outcome in (("rate", "counted_locally"), ("rate", "refused"), ("quota", "counted_locally"),
                                        ("quota", "refused"), ("budget", "refused"))}
    assert set(found) == expected and set(found.values()) == {0.0}


@pytest.mark.asyncio
async def test_a_call_a_provider_refuses_is_counted_for_its_tenant_and_a_provider_failure_is_not(harness):
    """ProviderRefusesCallers reads it: one tenant's bug, or many tenants' at once (RUN-O2)."""
    harness.keys_mode()
    key = await harness.issue("acme")
    harness.sonnet(ProviderError.from_status("anthropic", 400, "messages: at least one message is required"),
                   ProviderError.unavailable("anthropic", "internal error", status=500))

    def counted() -> dict[str, float]:
        return {sample.labels["tenant_id"]: sample.value
                for family in REGISTRY.collect() if family.name == "inferroute_provider_caller_errors"
                for sample in family.samples
                if sample.name.endswith("_total") and sample.labels["provider"] == "anthropic"}

    before = counted()
    assert (await harness.chat(key, max_tokens=50)).status_code == 400
    after = counted()
    [tenant] = [one for one in after if after[one] != before.get(one, 0)]
    assert after[tenant] - before.get(tenant, 0) == 1
    assert "acme" not in tenant, "the opaque id, never the tenant's name"
    assert (await harness.chat(key, max_tokens=50)).status_code == 502
    assert counted() == after
