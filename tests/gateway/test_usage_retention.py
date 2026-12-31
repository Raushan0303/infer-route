"""usage_log retention (SEC-G11, OP-11): rows past usage_retention_days are purged, a batch at a time.

The purge itself runs on a real Postgres (skipped without
INFERROUTE_TEST_POSTGRES_DSN); the background loop around it on fakes.
"""
import asyncio
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.core.config import MIN_USAGE_RETENTION_DAYS, Settings, settings
from app.gateway import usage_retention
from app.gateway.usage_retention import UsageRetention, purge_expired_usage
from app.main import app
from tests.postgres_server import migrated

NOW = datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)


async def _rows(conn, **ages_by_tenant: list[int]) -> None:
    for tenant_id, ages in ages_by_tenant.items():
        for days in ages:
            await conn.execute("INSERT INTO usage_log (tenant_id, provider, model, created_at) "
                               "VALUES ($1, 'p', 'm', $2)", tenant_id, NOW - timedelta(days=days))


@pytest.mark.asyncio
async def test_rows_older_than_the_window_are_purged_and_the_rest_kept(fresh_dsn, monkeypatch):
    monkeypatch.setattr(usage_retention, "_BATCH_ROWS", 2)  # several batches
    db = await migrated(fresh_dsn)
    try:
        pool = await db.get_pool()
        async with pool.acquire() as conn:
            # A deleted tenant's rows are kept like any other's: until they are older than the window.
            await _rows(conn, t_live=[1, 399, 401, 500, 900], t_deleted=[10, 401, 402])
        assert await purge_expired_usage(db, 400, NOW) == 5
        async with pool.acquire() as conn:
            left = await conn.fetch("SELECT tenant_id, created_at FROM usage_log ORDER BY tenant_id, created_at")
        assert [(r["tenant_id"], (NOW - r["created_at"]).days) for r in left] == [
            ("t_deleted", 10), ("t_live", 399), ("t_live", 1)]
        assert await purge_expired_usage(db, 400, NOW) == 0
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_one_instance_purges_at_a_time(fresh_dsn):
    db = await migrated(fresh_dsn)
    try:
        pool = await db.get_pool()
        async with pool.acquire() as conn:
            await _rows(conn, t_a=[500])
            await conn.execute("SELECT pg_advisory_lock($1)", usage_retention._PURGE_LOCK)  # another instance
            try:
                assert await purge_expired_usage(db, 400, NOW) == 0
            finally:
                await conn.execute("SELECT pg_advisory_unlock($1)", usage_retention._PURGE_LOCK)
        assert await purge_expired_usage(db, 400, NOW) == 1
    finally:
        await db.close()


class DownDatabase:
    calls = 0

    async def get_pool(self):
        DownDatabase.calls += 1
        raise ConnectionRefusedError("Postgres is away")


@pytest.mark.asyncio
async def test_the_background_purge_runs_every_interval_and_survives_a_failure():
    DownDatabase.calls = 0
    retention = UsageRetention(DownDatabase(), 400, interval_s=0.01, first_delay_s=0, clock=lambda: NOW)
    retention.start()
    await asyncio.sleep(0.1)
    await retention.stop()
    assert DownDatabase.calls >= 2  # a failure is logged, and the next interval tries again


@pytest.mark.asyncio
async def test_a_window_of_zero_keeps_every_row():
    DownDatabase.calls = 0
    retention = UsageRetention(DownDatabase(), 0, interval_s=0.01, first_delay_s=0)
    retention.start()
    await asyncio.sleep(0.05)
    await retention.stop()
    assert DownDatabase.calls == 0


@pytest.mark.parametrize("days", [1, 7, 31, MIN_USAGE_RETENTION_DAYS - 1])
def test_a_window_shorter_than_two_months_is_refused_at_startup(days):
    # 7 was accepted, and its purge took this month's rows: the ones package 7's ledger rebuild and nightly
    # reconcile sum to know a tenant's month-to-date spend, so a capped tenant could spend past its cap.
    with pytest.raises(ValidationError, match="usage_retention_days"):
        Settings(usage_retention_days=days)
    for kept in (0, MIN_USAGE_RETENTION_DAYS, 400):
        assert Settings(usage_retention_days=kept).usage_retention_days == kept


def test_the_gateway_runs_the_purge_while_it_serves_and_stops_it_at_shutdown(monkeypatch):
    monkeypatch.setattr(settings, "health_check_interval_s", 3600.0)  # one probe at startup, refused by the guard
    with TestClient(app, base_url="http://127.0.0.1"):
        retention = app.state.usage_retention
        assert retention.running
    assert not retention.running
