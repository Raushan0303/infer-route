"""usage_log as the bill of record, against a real Postgres (MON-05).

Each row says how its cost was worked out (unit prices, the price table's
version, the region); a call that several models billed for is a row per
model; the admin export gives one tenant's rows for one month, in JSON or
CSV; closing a month freezes it, and a row that arrives for it later is
billed in the next open month, pointing back to its own. Skipped without
INFERROUTE_TEST_POSTGRES_DSN (tests/postgres_server.py).
"""
import csv
import io
import json
from datetime import datetime, timezone

import asyncpg
import pytest
import pytest_asyncio

from app.auth.authenticator import Authenticator
from app.budget import rebuild
from app.budget.ledger import budget_scopes
from app.core.config import settings
from app.gateway import routes, usage, usage_export, usage_writer
from app.gateway.models import InferRouteUsage, ModelUsage
from app.gateway.tenancy import tenant_id_for_name
from app.gateway.usage_row import UsageRow
from app.routing.pricing import PRICE_VERSION
from tests.gateway.app_harness import ADMIN_TOKEN, READONLY_ADMIN_TOKEN, reply
from tests.postgres_server import migrated

REAL_LOG_USAGE = routes._log_usage  # taken before a harness swaps in its capture


@pytest_asyncio.fixture
async def bill(fresh_dsn, monkeypatch, harness):
    db = await migrated(fresh_dsn)
    for module in (usage_writer, usage, usage_export, rebuild):
        monkeypatch.setattr(module, "db", db)
    monkeypatch.setattr(routes, "_log_usage", REAL_LOG_USAGE)
    harness.set_state(auth=Authenticator(mode="keys", registry=harness.keys, admin_token=ADMIN_TOKEN,
                                         readonly_admin_token=READONLY_ADMIN_TOKEN))
    yield db
    await db.close()


async def _rows(db) -> list:
    await usage_writer.flush_usage()
    pool = await db.get_pool()
    async with pool.acquire() as conn:
        return await conn.fetch("SELECT * FROM usage_log ORDER BY id")


async def _insert(db, tenant: str, made: str, cost: float, request_id: str) -> None:
    """A row made at `made` (ISO time), written now: as a replayed row is."""
    row = UsageRow(tenant_id_for_name(tenant), "anthropic", "claude-sonnet-5-5", 100, 10, cost_usd=cost,
                   request_id=request_id, routing_decision="direct", cost_status="priced",
                   price_version=PRICE_VERSION, unit_prices={"input": 2.0, "output": 10.0})
    assert await usage_writer._insert_usage(row, datetime.fromisoformat(made))


@pytest.mark.asyncio
async def test_a_row_says_how_its_cost_was_worked_out(bill, harness):
    harness.sonnet(reply(usage=InferRouteUsage(input_tokens=1000, output_tokens=200, inference_geo="us")))
    key = await harness.issue("acme")
    r = await harness.chat(key)
    assert r.status_code == 200
    [row] = await _rows(bill)
    # Sonnet 5.5 at $2 / $10 per 1M, US-only inference at 1.1x.
    assert json.loads(row["unit_prices"]) == {"input": 2.2, "output": 11.0, "cache_read": 0.11,
                                              "cache_write_5m": 2.75, "cache_write_1h": 4.4}
    assert (row["price_version"], row["region"], row["purpose"], row["part"]) == (PRICE_VERSION, "us", "tenant", 0)
    assert float(row["cost_usd_exact"]) == pytest.approx((1000 * 2.2 + 200 * 11.0) / 1e6)
    assert row["billing_period"] == datetime.now(timezone.utc).strftime("%Y-%m") and row["belongs_to_period"] is None


@pytest.mark.asyncio
async def test_a_call_two_models_billed_for_is_a_row_for_each(bill, harness):
    # A server-side fallback: Opus 5.5 read the prompt and declined, Sonnet 5.5 answered.
    parts = [ModelUsage(model="claude-opus-5-5", input_tokens=1000, output_tokens=0),
             ModelUsage(model="claude-sonnet-5-5", input_tokens=1000, output_tokens=200)]
    harness.sonnet(reply(usage=InferRouteUsage(input_tokens=2000, output_tokens=200), billed_usage=parts,
                         finish_reason="stop"))
    key = await harness.issue("acme")
    r = await harness.chat(key)
    rows = await _rows(bill)
    assert [(row["part"], row["model"], row["input_tokens"], row["output_tokens"], row["finish_reason"])
            for row in rows] == [(0, "claude-opus-5-5", 1000, 0, None), (1, "claude-sonnet-5-5", 1000, 200, "stop")]
    assert float(rows[0]["cost_usd_exact"]) == pytest.approx(1000 * 4.0 / 1e6)  # each at its own rates
    assert float(rows[1]["cost_usd_exact"]) == pytest.approx((1000 * 2.0 + 200 * 10.0) / 1e6)
    assert sum(float(row["cost_usd_exact"]) for row in rows) == pytest.approx(r.json()["cost_usd"])
    assert len({row["row_id"] for row in rows}) == 2 and {row["request_id"] for row in rows} == {
        r.headers["x-request-id"]}
    # Still one request in /v1/usage.
    totals = (await harness.request("GET", "/v1/usage", key=key)).json()["totals"]
    assert totals["requests"] == 1 and totals["cost_usd"] == pytest.approx(r.json()["cost_usd"])


@pytest.mark.asyncio
async def test_the_export_is_one_tenants_rows_for_one_month(bill, harness):
    await _insert(bill, "acme", "2026-11-30T23:59:59+00:00", 0.25, "req_nov")
    await _insert(bill, "acme", "2026-12-01T00:00:00+00:00", 0.5, "req_dec")
    await _insert(bill, "other", "2026-11-15T12:00:00+00:00", 9.0, "req_other")

    r = await harness.request("GET", "/v1/admin/usage/export?tenant=acme&period=2026-11", key=READONLY_ADMIN_TOKEN)
    assert r.status_code == 200, r.text
    body = r.json()
    assert (body["tenant"], body["period"], body["closed"]) == ("acme", "2026-11", False)
    assert [row["request_id"] for row in body["rows"]] == ["req_nov"]
    [row] = body["rows"]
    assert (row["cost_usd"], row["price_version"], row["unit_prices"]) == (0.25, PRICE_VERSION,
                                                                           {"input": 2.0, "output": 10.0})
    assert body["totals"]["cost_usd"] == 0.25 and body["totals"]["calls"] == 1

    r = await harness.request("GET", "/v1/admin/usage/export?tenant=acme&period=2026-12&format=csv",
                              key=ADMIN_TOKEN)
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/csv")
    [header, *lines] = list(csv.reader(io.StringIO(r.text)))
    assert header == list(usage_export._CSV_COLUMNS)
    [line] = lines
    values = dict(zip(header, line, strict=True))
    assert (values["request_id"], values["unit_price_output"], values["cost_usd"]) == ("req_dec", "10.0", "0.5")


@pytest.mark.asyncio
async def test_a_closed_month_is_frozen_and_a_late_row_goes_to_the_next_open_one(bill, harness):
    await _insert(bill, "acme", "2026-11-10T08:00:00+00:00", 1.0, "req_on_time")

    r = await harness.request("POST", "/v1/admin/usage/periods/2026-11/close", key=ADMIN_TOKEN)
    assert r.status_code == 200, r.text
    assert (r.json()["already_closed"], r.json()["row_count"], r.json()["cost_usd"]) == (False, 1, 1.0)

    # A row made in November that reached usage_log only now (it waited in an outbox).
    await _insert(bill, "acme", "2026-11-29T22:00:00+00:00", 2.0, "req_late")
    late = next(row for row in await _rows(bill) if row["request_id"] == "req_late")
    assert (late["billing_period"], late["belongs_to_period"]) == ("2026-12", "2026-11")

    november = (await harness.request("GET", "/v1/admin/usage/export?tenant=acme&period=2026-11",
                                      key=ADMIN_TOKEN)).json()
    december = (await harness.request("GET", "/v1/admin/usage/export?tenant=acme&period=2026-12",
                                      key=ADMIN_TOKEN)).json()
    assert november["closed"] and [row["request_id"] for row in november["rows"]] == ["req_on_time"]
    assert [(row["request_id"], row["belongs_to_period"]) for row in december["rows"]] == [("req_late", "2026-11")]
    assert december["totals"]["late_rows"] == 1

    pool = await bill.get_pool()
    async with pool.acquire() as conn:
        with pytest.raises(asyncpg.ObjectNotInPrerequisiteStateError):
            await conn.execute("UPDATE usage_log SET cost_usd_exact = 0 WHERE request_id = 'req_on_time'")
        audit = await conn.fetchrow("SELECT actor, action, subject FROM audit_log")
    assert tuple(audit) == ("admin", "usage_period.close", "2026-11")

    again = await harness.request("POST", "/v1/admin/usage/periods/2026-11/close", key=ADMIN_TOKEN)
    assert again.status_code == 200 and again.json()["already_closed"] is True
    periods = (await harness.request("GET", "/v1/admin/usage/periods", key=READONLY_ADMIN_TOKEN)).json()
    assert [p["period"] for p in periods["periods"]] == ["2026-11"]


@pytest.mark.asyncio
async def test_a_close_waits_for_the_inserts_in_flight_so_none_lands_in_the_period_after_it(bill, harness):
    import asyncio
    pool = await bill.get_pool()
    async with pool.acquire() as writer:
        transaction = writer.transaction()
        await transaction.start()
        row = UsageRow(tenant_id_for_name("acme"), "anthropic", "claude-sonnet-5-5", 1, 1, cost_usd=3.0,
                       request_id="req_in_flight")
        await writer.execute(usage_writer._USAGE_INSERT, *row.insert_args(), datetime(2026, 11, 20, tzinfo=timezone.utc))
        close = asyncio.ensure_future(harness.request("POST", "/v1/admin/usage/periods/2026-11/close",
                                                      key=ADMIN_TOKEN))
        await asyncio.sleep(0.3)
        assert not close.done()  # waiting for the insert, which billed itself in November
        await transaction.commit()
        r = await close
    assert r.status_code == 200 and (r.json()["row_count"], r.json()["cost_usd"]) == (1, 3.0)


@pytest.mark.parametrize("counted", [False, True])
@pytest.mark.asyncio
async def test_the_gateways_own_rows_count_in_a_tenants_spend_only_when_the_setting_says(bill, harness, monkeypatch,
                                                                                          counted):
    monkeypatch.setattr(settings, "gateway_internal_counts_against_caps", counted)
    harness.keys_mode()
    key = await harness.issue("acme")
    acme = tenant_id_for_name("acme")
    now = datetime.now(timezone.utc)
    for row in (UsageRow(acme, "anthropic", "claude-sonnet-5-5", 100, 10, cost_usd=1.0, request_id="req_1"),
                UsageRow(acme, "anthropic", "claude-haiku-4-5", 400, 12, cost_usd=0.25, request_id="req_1",
                         purpose="gateway_internal", routing_decision="system:classifier")):
        assert await usage_writer._insert_usage(row, now)
    r = await harness.request("GET", "/v1/usage", key=key)
    assert r.status_code == 200, r.text
    expected = 1.25 if counted else 1.0
    assert (r.json()["totals"]["cost_usd"], r.json()["totals"]["requests"]) == (expected, 2 if counted else 1)
    scope = budget_scopes(acme, None, tenant_monthly_usd=None, tenant_daily_usd=None)[0]
    assert await rebuild.spent_in_log(scope) == int(expected * 1e9)
