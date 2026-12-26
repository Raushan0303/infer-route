"""The bill: one tenant's usage_log rows for one billing period, and closing a period (MON-05).

    GET  /v1/admin/usage/export?tenant=<name>&period=2026-12&format=json|csv   admin, read-only admin
    GET  /v1/admin/usage/periods                                              the closed periods (same)
    POST /v1/admin/usage/periods/{period}/close                               admin

usage_log is the bill of record: an invoice is built from these rows alone.
Each row says what was used, by which model, at which unit prices (and the
price table's version), where the provider ran it, and how its cost was
arrived at. A period is a calendar month in UTC.

Closing a period freezes it: its rows can no longer change, and a row that
arrives for it later (one that waited in an instance's outbox through an
outage, or a call billed after its process died) is billed in the first open
period after it, with belongs_to_period naming the month it was made in, as
Lago does with late events. Both are enforced in Postgres, by the trigger on
usage_log (app/core/database.py), so every writer obeys them. Closing waits
for the inserts in flight (a short table lock), so none lands in the period
after it is closed; totals are summed after the close commits, when the
period can no longer change.
"""
import csv
import io
import json
import logging
import re
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from decimal import Decimal

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from app.core.database import db
from app.gateway.access import admin_named_tenant_id
from app.gateway.admin import ADMIN_ONLY, OPERATOR_READ, _actor, _permit, require_operator
from app.gateway.errors import GatewayError

logger = logging.getLogger("inferroute")
usage_export_router = APIRouter(prefix="/v1/admin/usage", dependencies=[Depends(require_operator)])

_PERIOD = re.compile(r"^(\d{4})-(0[1-9]|1[0-2])$")
_FORMATS = ("json", "csv")
# How many rows the export fetches from Postgres at a time while it streams them.
_FETCH_ROWS = 1000

# A row of a period: billed in it (billing_period), or, for a row written
# before the column, made in it (its created_at's month).
_IN_PERIOD = ("tenant_id = $1 AND (billing_period = $2 OR (billing_period IS NULL "
              "AND created_at >= $3 AND created_at < $4))")
_COST = "COALESCE(cost_usd_exact, cost_usd)"

_ROWS_SQL = f"""
SELECT row_id::text AS row_id, created_at, COALESCE(billing_period, $2) AS billing_period, belongs_to_period,
       request_id, key_id, purpose, part, provider, model, requested_model, routing_decision, cache_hit,
       input_tokens, output_tokens, cache_read_tokens, cache_write_tokens, cache_write_1h_tokens,
       unit_prices, price_version, region, {_COST} AS cost_usd, cost_status, finish_reason, metadata, sanitized
FROM usage_log
WHERE {_IN_PERIOD}
ORDER BY created_at, id
"""

_TOTALS_SQL = f"""
SELECT COUNT(*) AS rows,
       COUNT(*) FILTER (WHERE part = 0 AND purpose <> 'gateway_internal') AS calls,
       COALESCE(SUM({_COST}) FILTER (WHERE purpose <> 'gateway_internal'), 0) AS cost_usd,
       COALESCE(SUM({_COST}) FILTER (WHERE purpose = 'gateway_internal'), 0) AS gateway_internal_cost_usd,
       COUNT(*) FILTER (WHERE {_COST} IS NULL) AS unpriced_rows,
       COUNT(*) FILTER (WHERE cost_status = 'unconfirmed') AS unconfirmed_rows,
       COUNT(*) FILTER (WHERE belongs_to_period IS NOT NULL) AS late_rows,
       COALESCE(array_agg(DISTINCT price_version) FILTER (WHERE price_version IS NOT NULL), '{{}}') AS price_versions
FROM usage_log
WHERE {_IN_PERIOD}
"""

_PERIOD_ALL_TENANTS = ("(billing_period = $1 OR (billing_period IS NULL AND created_at >= $2 "
                       "AND created_at < $3))")
_CLOSE_SQL = """INSERT INTO usage_periods (period, closed_at, closed_by, row_count, cost_usd)
                VALUES ($1, $2, $3, 0, 0) ON CONFLICT (period) DO NOTHING"""
_SUMMARY_SQL = f"SELECT COUNT(*), COALESCE(SUM({_COST}), 0) FROM usage_log WHERE {_PERIOD_ALL_TENANTS}"
_AUDIT_SQL = """INSERT INTO audit_log (at, actor, action, tenant, subject, request_id, detail)
                VALUES ($1, $2, 'usage_period.close', NULL, $3, $4, '{}'::jsonb)"""

# The CSV's columns, in order: each row's fields, with its unit prices one column each.
_UNIT_PRICES = ("input", "output", "cache_read", "cache_write_5m", "cache_write_1h")
_CSV_COLUMNS = (
    "row_id", "created_at", "billing_period", "belongs_to_period", "request_id", "key_id", "purpose", "part",
    "provider", "model", "requested_model", "routing_decision", "cache_hit", "input_tokens", "output_tokens",
    "cache_read_tokens", "cache_write_tokens", "cache_write_1h_tokens",
    *(f"unit_price_{name}" for name in _UNIT_PRICES), "price_version", "region", "cost_usd", "cost_status",
    "finish_reason", "metadata", "sanitized",
)


def parse_period(value: str | None, param: str = "period") -> tuple[str, datetime, datetime]:
    """'YYYY-MM' -> (period, its first instant, the next month's first instant), in UTC. A 400 otherwise."""
    match = _PERIOD.match(value or "")
    if match is None:
        raise GatewayError(400, f"{param} is a calendar month in UTC, like 2026-12", code="invalid_value",
                           param=param)
    year, month = int(match[1]), int(match[2])
    start = datetime(year, month, 1, tzinfo=timezone.utc)
    end = datetime(year + month // 12, month % 12 + 1, 1, tzinfo=timezone.utc)
    return match[0], start, end


def _usage_store_down(e: Exception) -> GatewayError:
    logger.warning("The usage export could not read usage_log: %s", e)
    return GatewayError(503, "usage_log is unavailable", error_type="server_error", code="usage_store_unavailable")


def _plain(value):
    """A value as JSON has it: Decimals as numbers, times in ISO 8601, JSON columns parsed."""
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, datetime):
        return value.isoformat()
    return value


def _export_row(record) -> dict:
    row = {name: _plain(record[name]) for name in record.keys()}
    for name in ("unit_prices", "metadata"):
        if isinstance(row[name], str):
            row[name] = json.loads(row[name])
    return row


def _csv_line(row: dict) -> str:
    prices = row.get("unit_prices") or {}
    values = {**row, **{f"unit_price_{name}": prices.get(name) for name in _UNIT_PRICES},
              "metadata": json.dumps(row.get("metadata") or {}, separators=(",", ":"))}
    out = io.StringIO()
    csv.writer(out).writerow(["" if values.get(column) is None else values[column] for column in _CSV_COLUMNS])
    return out.getvalue()


async def _closed(conn, period: str):
    return await conn.fetchrow("SELECT closed_at, closed_by, row_count, cost_usd FROM usage_periods "
                               "WHERE period = $1", period)


@usage_export_router.get("/export")
async def export_usage(request: Request, period: str | None = None, tenant: str | None = None,
                       tenant_id: str | None = None, format: str = "json"):
    _permit(request, OPERATOR_READ)
    if format not in _FORMATS:
        raise GatewayError(400, "format is json or csv", code="invalid_value", param="format")
    period, start, end = parse_period(period)
    target = admin_named_tenant_id(tenant, tenant_id)
    args = (target, period, start, end)
    try:
        pool = await db.get_pool()
        async with pool.acquire() as conn:
            totals = await conn.fetchrow(_TOTALS_SQL, *args)
            closed = await _closed(conn, period)
    except Exception as e:
        raise _usage_store_down(e) from None
    head = {
        "tenant": tenant, "tenant_id": target, "period": period, "closed": closed is not None,
        "closed_at": closed["closed_at"].isoformat() if closed else None,
        "totals": {name: _plain(totals[name]) for name in totals.keys()},
    }
    if format == "csv":
        filename = f"usage-{period}-{target}.csv"
        return StreamingResponse(_csv_body(args), media_type="text/csv; charset=utf-8",
                                 headers={"Content-Disposition": f'attachment; filename="{filename}"',
                                          "X-InferRoute-Period-Closed": "true" if closed else "false"})
    return StreamingResponse(_json_body(head, args), media_type="application/json")


async def _rows(args: tuple) -> AsyncIterator[dict]:
    """The period's rows, oldest first, read from Postgres a batch at a time (a month can be millions)."""
    pool = await db.get_pool()
    async with pool.acquire() as conn:
        async with conn.transaction(readonly=True):
            async for record in conn.cursor(_ROWS_SQL, *args, prefetch=_FETCH_ROWS):
                yield _export_row(record)


async def _json_body(head: dict, args: tuple) -> AsyncIterator[str]:
    yield json.dumps(head)[:-1] + ', "rows": ['
    first = True
    async for row in _rows(args):
        yield ("" if first else ",") + json.dumps(row)
        first = False
    yield "]}"


async def _csv_body(args: tuple) -> AsyncIterator[str]:
    out = io.StringIO()
    csv.writer(out).writerow(_CSV_COLUMNS)
    yield out.getvalue()
    async for row in _rows(args):
        yield _csv_line(row)


@usage_export_router.get("/periods")
async def list_closed_periods(request: Request):
    _permit(request, OPERATOR_READ)
    try:
        pool = await db.get_pool()
        async with pool.acquire() as conn:
            records = await conn.fetch("SELECT period, closed_at, closed_by, row_count, cost_usd FROM usage_periods "
                                       "ORDER BY period")
    except Exception as e:
        raise _usage_store_down(e) from None
    return {"periods": [{name: _plain(record[name]) for name in record.keys()} for record in records]}


@usage_export_router.post("/periods/{period}/close")
async def close_period(period: str, request: Request):
    principal = _permit(request, ADMIN_ONLY)
    period, start, end = parse_period(period)
    now = datetime.now(timezone.utc)
    if end > now:
        raise GatewayError(409, f"{period} is not over yet: it can be closed from {end.isoformat()}",
                           error_type="invalid_request_error", code="period_not_over")
    actor = _actor(request, principal)
    try:
        pool = await db.get_pool()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SET LOCAL lock_timeout = '5s'")
                # Waits for the inserts in flight, and holds new ones back until the
                # close commits: none can land in the period once it is closed.
                await conn.execute("LOCK TABLE usage_log IN SHARE ROW EXCLUSIVE MODE")
                newly = await conn.execute(_CLOSE_SQL, period, now, actor.name) == "INSERT 0 1"
                if newly:
                    await conn.execute(_AUDIT_SQL, now, actor.name, period, actor.request_id)
            if newly:
                # Summed after the commit: the period can no longer change, and inserts are not held meanwhile.
                count, cost = await conn.fetchrow(_SUMMARY_SQL, period, start, end)
                await conn.execute("UPDATE usage_periods SET row_count = $2, cost_usd = $3 WHERE period = $1",
                                   period, count, cost)
            closed = await _closed(conn, period)
    except Exception as e:
        raise _usage_store_down(e) from None
    if newly:
        logger.info("Billing period %s closed by %s: %d rows, $%s", period, actor.name, closed["row_count"],
                    closed["cost_usd"])
    return {"period": period, "closed": True, "already_closed": not newly,
            **{name: _plain(closed[name]) for name in closed.keys()}}

