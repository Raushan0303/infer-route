"""GET /v1/usage: what a tenant used and spent, in tokens and dollars, over any date range.

    GET /v1/usage?start=2026-12-01&end=2026-12-25&group_by=metadata.campaign

- start, end: UTC dates, both included. Default: this month so far.
- group_by: day (default), model, provider, key, or metadata.<key> for any
  metadata key a call carried (campaign, run_id, ...).
- One answer lists at most MAX_GROUPS groups; has_more says there are others,
  and after=<the last key of this answer> gets the next. totals cover them all.
- A tenant sees only its own usage. The admin token names one: tenant=<name>
  (or tenant_id=<id> for an open-mode tenant).

Tokens count billed calls only; cache hits are counted as cache_hits and
cost nothing. cost_usd sums the calls whose price was known, and
unpriced_requests counts the others, so a non-zero count means the cost is
a lower bound. budget shows the live ledger for this month and day, and
storage what the tenant's RAG documents take now.
"""
import asyncio
import logging
import time
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal
from weakref import WeakValueDictionary

from fastapi import APIRouter, Request

from app.auth.authenticator import Principal, default_tenant_limits
from app.auth.keys import Limits
from app.auth.store import KeyStoreError
from app.budget.ledger import BudgetStoreUnavailable, budget_scopes
from app.core.config import settings
from app.core import tenant_storage
from app.core.connection_share import NoPlace, held, shared_connection, tenant_connection
from app.core.database import POOL_ACQUIRE_TIMEOUT_S, db
from app.gateway.access import current_principal, readable_tenant_id
from app.gateway.errors import GatewayError
from app.gateway.text_check import refuse_unstorable
from app.rag.store import RAG_STORE

logger = logging.getLogger("inferroute")
usage_router = APIRouter()

MAX_RANGE_DAYS = 366
METADATA_GROUP = "metadata."
# The most groups in one answer. A tenant that puts a run id on its calls has one group per run: 30,000 of them were
# 4.8 MiB, built on the event loop in 0.6 s (SEC-R2).
MAX_GROUPS = 1000
# One read may sum millions of rows. A caller has one at a time, and all of them together a fifth of the Postgres
# pool, which key lookups and usage writes share: 15 reads of one tenant took every connection of it. A read that is
# not done in QUICK_S begins again among the slow ones, with READ_TIMEOUT_S for all it asks Postgres.
QUICK_S = 1.0
READ_TIMEOUT_S = 10.0
_turns: WeakValueDictionary[str, "_Turn"] = WeakValueDictionary()  # by caller; gone once no read of it is about
_places: WeakValueDictionary[str, asyncio.Semaphore] = WeakValueDictionary()  # gone once no read holds or awaits one
# Fixed SQL for each grouping; a metadata key is a bind parameter, never SQL text.
_GROUP_SQL = {
    "day": "to_char(created_at AT TIME ZONE 'UTC', 'YYYY-MM-DD')",
    "model": "model",
    "provider": "provider",
    "key": "key_id",
}

_USAGE_SQL = """
SELECT {group} AS group_key,
       COUNT(*) FILTER (WHERE COALESCE(part, 0) = 0) AS requests,
       COUNT(*) FILTER (WHERE COALESCE(cache_hit, FALSE)) AS cache_hits,
       COALESCE(SUM(input_tokens) FILTER (WHERE NOT COALESCE(cache_hit, FALSE)), 0) AS input_tokens,
       COALESCE(SUM(output_tokens) FILTER (WHERE NOT COALESCE(cache_hit, FALSE)), 0) AS output_tokens,
       COALESCE(SUM(cache_read_tokens) FILTER (WHERE NOT COALESCE(cache_hit, FALSE)), 0) AS cache_read_tokens,
       COALESCE(SUM(cache_write_tokens) FILTER (WHERE NOT COALESCE(cache_hit, FALSE)), 0) AS cache_write_tokens,
       COALESCE(SUM(COALESCE(cost_usd_exact, cost_usd)), 0) AS cost_usd,
       COUNT(*) FILTER (WHERE COALESCE(cost_usd_exact, cost_usd) IS NULL) AS unpriced_requests
FROM usage_log
WHERE tenant_id = $1 AND created_at >= $2 AND created_at < $3{counted}
GROUP BY 1
ORDER BY 1
LIMIT {limit}
"""

def counted_purposes_sql() -> str:
    """The rows a tenant's spend counts: the gateway's own calls only when they count against caps.

    A call billed by several models (a server-side fallback) has a row per
    model, `part` 0 first, so `requests` counts part 0 only.
    """
    return "" if settings.gateway_internal_counts_against_caps else " AND purpose <> 'gateway_internal'"


_COUNTS = ("requests", "cache_hits", "input_tokens", "output_tokens", "cache_read_tokens",
           "cache_write_tokens", "unpriced_requests")


@dataclass(frozen=True)
class UsageQuery:
    tenant_id: str
    start: date
    end: date  # included
    group_by: str
    after: str | None = None  # the last group the caller has: only those after it are wanted

    @property
    def start_at(self) -> datetime:
        return datetime(self.start.year, self.start.month, self.start.day, tzinfo=timezone.utc)

    @property
    def end_before(self) -> datetime:
        return datetime(self.end.year, self.end.month, self.end.day, tzinfo=timezone.utc) + timedelta(days=1)

    def sql(self) -> tuple[str, list]:
        args: list = [self.tenant_id, self.start_at, self.end_before]
        if self.group_by.startswith(METADATA_GROUP):
            args.append(self.group_by[len(METADATA_GROUP):])
            group = "metadata ->> $4"
        else:
            group = _GROUP_SQL[self.group_by]
        where = counted_purposes_sql()
        if self.after is not None:
            args.append(self.after)
            where += f" AND ({group} > ${len(args)} OR {group} IS NULL)"  # the calls without the key come last
        return _USAGE_SQL.format(group=group, counted=where, limit=MAX_GROUPS + 1), args  # one more: is there more?

    def totals_sql(self) -> tuple[str, list]:
        """Every group's calls in one row, for an answer that does not hold every group."""
        return (_USAGE_SQL.format(group="NULL", counted=counted_purposes_sql(), limit=1),
                [self.tenant_id, self.start_at, self.end_before])


def _date(value: str | None, param: str, default: date) -> date:
    if not value:
        return default
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise GatewayError(400, f"{param} must be a date like 2026-12-01", code="invalid_value",
                           param=param) from None


def _group_by(value: str | None) -> str:
    value = value or "day"
    if value in _GROUP_SQL:
        return value
    if value.startswith(METADATA_GROUP) and 0 < len(value) - len(METADATA_GROUP) <= 64:
        return value
    raise GatewayError(400, "group_by is day, model, provider, key or metadata.<key>", code="invalid_value",
                       param="group_by")


def parse_usage_query(params, tenant_id: str, today: date) -> UsageQuery:
    end = _date(params.get("end"), "end", today)
    start = _date(params.get("start"), "start", end.replace(day=1))
    if end < start:
        raise GatewayError(400, "end is before start", code="invalid_value", param="end")
    if (end - start).days >= MAX_RANGE_DAYS:
        raise GatewayError(400, f"A range covers at most {MAX_RANGE_DAYS} days", code="invalid_value",
                           param="start")
    group_by, after = _group_by(params.get("group_by")), params.get("after")
    for param, value in (("group_by", group_by), ("after", after)):
        refuse_unstorable(value or "", param)  # it failed the query, and looked like an outage
    return UsageQuery(tenant_id=tenant_id, start=start, end=end, group_by=group_by, after=after)


def _number(value) -> float:
    return round(float(value), 9) if isinstance(value, Decimal) else round(float(value or 0), 9)


def summarize(rows) -> tuple[dict, list[dict]]:
    """(totals, groups) from the query's rows."""
    groups = []
    totals = {name: 0 for name in _COUNTS} | {"cost_usd": 0.0}
    for row in rows:
        group = {"key": row["group_key"], **{name: int(row[name]) for name in _COUNTS},
                 "cost_usd": _number(row["cost_usd"])}
        groups.append(group)
        for name in _COUNTS:
            totals[name] += group[name]
        totals["cost_usd"] += group["cost_usd"]
    totals["cost_usd"] = round(totals["cost_usd"], 9)
    return totals, groups


class UsageStoreUnavailable(RuntimeError):
    """Postgres could not answer the usage query."""


@dataclass(eq=False)
class _Turn:
    """One caller's reads run one at a time: `place` is held by the one whose turn it is."""

    place: asyncio.Semaphore = field(default_factory=lambda: asyncio.Semaphore(1))
    reading: bool = False  # that one has had a connection: it is slow itself, and does not only wait for others


async def _read(query: UsageQuery, turn: _Turn) -> tuple[list, list]:
    async with shared_connection(db) as conn:
        turn.reading = True
        sql, args = query.sql()
        rows = await conn.fetch(sql, *args)
        if query.after is None and len(rows) <= MAX_GROUPS:
            return rows, rows
        sql, args = query.totals_sql()
        return rows, await conn.fetch(sql, *args)


def _reads_at_once(pool: int) -> tuple[int, int]:
    """(all callers' reads, the slow ones of them) that may run at once with `pool` connections to Postgres."""
    reads = max(2, pool // 5) if pool >= 4 else 1  # two, so that a slow read leaves one
    return reads, max(1, reads - 1)


async def _read_among_the_others(query: UsageQuery, turn: _Turn) -> tuple[list, list]:
    """Read in a place among every caller's reads, begun again in the slow ones' if it is not quick.

    Two callers whose reads took seconds held both places in turn, and every
    other tenant's read was refused. A quick place now comes free within
    QUICK_S, and the slow reads never have all of them.
    """
    await db.get_pool()  # under no limit of ours: a connect cut off part way keeps everyone out for 30 s
    reads, slow_reads = _reads_at_once(settings.postgres_pool_max_size)
    places = _places.setdefault("every caller", asyncio.Semaphore(reads))
    slow = _places.setdefault("slow reads", asyncio.Semaphore(slow_reads))
    async with held(places, POOL_ACQUIRE_TIMEOUT_S):
        try:
            async with asyncio.timeout(QUICK_S) as quick:
                return await _read(query, turn)
        except TimeoutError:
            if not quick.expired():
                raise
    async with held(slow, READ_TIMEOUT_S), held(places, POOL_ACQUIRE_TIMEOUT_S), asyncio.timeout(READ_TIMEOUT_S):
        return await _read(query, turn)


async def fetch_usage(query: UsageQuery, caller: str) -> tuple[list, list]:
    """(the rows of this answer's groups and of one more if there is one, the rows that make the totals).

    A dashboard that sends its four reads together gets all four, one after
    the other. The 429 is for a caller whose own reads take longer than that.
    """
    turn = _turns.setdefault(caller, _Turn())
    try:
        async with held(turn.place, POOL_ACQUIRE_TIMEOUT_S):
            try:
                return await _read_among_the_others(query, turn)
            except NoPlace:
                logger.warning("Usage read refused: the reads of other callers take every place")
                raise UsageStoreUnavailable("other callers' usage reads take every place") from None
            except Exception as e:
                logger.warning("Usage query failed: %s: %s", type(e).__name__, e)
                raise UsageStoreUnavailable(str(e)) from None
            finally:
                turn.reading = False
    except NoPlace:
        if not turn.reading:  # the caller's earlier read only waits, for the others' reads: that is not its doing
            raise UsageStoreUnavailable("other callers' usage reads take every place") from None
        raise GatewayError(429, "An earlier usage read of yours is still running; send the next when it ends",
                           error_type="rate_limit_error", code="tenant_concurrency_limit",
                           headers={"Retry-After": "1"}, extra={"limit": 1}) from None


async def _target(request: Request, principal: Principal) -> tuple[str, str | None, Limits]:
    """(tenant_id, tenant name, its effective limits) for the usage being asked about."""
    tenant, tenant_id = request.query_params.get("tenant"), request.query_params.get("tenant_id")
    target_id = readable_tenant_id(principal, tenant, tenant_id)
    if not principal.reads_every_tenant:
        return target_id, principal.tenant, principal.tenant_limits.over(default_tenant_limits())
    return target_id, tenant, (await _plan(request, tenant)).over(default_tenant_limits())


async def _plan(request: Request, tenant: str | None) -> Limits:
    """A named tenant's own limits from the registry (none when it has no policy or is unnamed)."""
    registry = getattr(request.app.state, "key_registry", None)
    if not tenant or registry is None:
        return Limits()
    try:
        policy = await registry.tenant_policy(tenant)
    except KeyStoreError:
        raise GatewayError(503, "The key registry is unavailable", error_type="server_error",
                           code="key_registry_unavailable") from None
    return policy.limits if policy else Limits()


async def _budget_view(request: Request, tenant_id: str, limits) -> dict | None:
    ledger = getattr(request.app.state, "budget_ledger", None)
    if ledger is None:
        return None
    scopes = budget_scopes(tenant_id, None, tenant_monthly_usd=limits.monthly_usd,
                           tenant_daily_usd=limits.daily_usd)
    try:
        balances = await ledger.balances(scopes)
    except BudgetStoreUnavailable:
        return {"status": "unavailable"}
    return {
        balance.scope.period: {
            "cap_usd": balance.scope.cap_usd,
            "spent_usd": balance.spent_usd,
            "reserved_usd": balance.reserved_usd,
            "remaining_usd": balance.remaining_usd,
            "resets_at": balance.scope.resets_at,
        }
        for balance in balances
    }


async def _storage_view(tenant_id: str, limits: Limits, *, postgres_answers: bool) -> dict:
    """What the tenant's RAG documents take of Postgres, as they are counted against its limit; null when not known."""
    limit, used = limits.rag_storage_bytes or settings.rag_storage_max_bytes_per_tenant, None
    if postgres_answers:
        try:
            async with tenant_connection(db, tenant_id) as conn:
                used = (await tenant_storage.read(conn, tenant_id, RAG_STORE, limit)).bytes
        except Exception as e:  # no RAG table here, or no connection came free
            logger.debug("The tenant's storage could not be read: %s", e)
    return {"rag": {"used_bytes": used, "limit_bytes": limit}}


async def _quota_view(request: Request, tenant_id: str, limits) -> dict:
    """Today's and this month's token counters (Redis), as the endpoint always reported them."""
    daily_used = monthly_used = 0
    quota_enforcer = getattr(request.app.state, "quota_enforcer", None)
    if quota_enforcer is not None:
        try:
            daily_used, monthly_used = await quota_enforcer.used(tenant_id)
        except Exception as e:
            logger.debug("Quota counters unavailable: %s", e)
    daily_limit, monthly_limit = limits.daily_tokens, limits.monthly_tokens
    reset_at = int(time.time()) + quota_enforcer._seconds_until_midnight_utc() if quota_enforcer else 0
    return {
        "daily": {"used": daily_used, "limit": daily_limit, "remaining": max(0, daily_limit - daily_used)},
        "monthly": {"used": monthly_used, "limit": monthly_limit,
                    "remaining": max(0, monthly_limit - monthly_used)},
        "reset_at": reset_at,
    }


@usage_router.get("/v1/usage")
async def get_usage(request: Request):
    principal = current_principal(request)
    tenant_id, tenant, limits = await _target(request, principal)
    query = parse_usage_query(request.query_params, tenant_id, datetime.now(timezone.utc).date())
    try:
        rows, all_rows = await fetch_usage(query, principal.tenant_id)
        _, groups = summarize(rows[:MAX_GROUPS])
        totals, _ = summarize(all_rows)
        usage_store, has_more = "ok", len(rows) > MAX_GROUPS
    except UsageStoreUnavailable:
        # The budget and quota live in Redis and still answer, so the caller
        # (a dashboard, an agent checking its headroom) keeps them, told the
        # history is missing, rather than losing the whole reply to a 503.
        totals, groups, usage_store, has_more = None, None, "unavailable", None
    return {
        "tenant_id": tenant_id,
        "tenant": tenant,
        "start": query.start.isoformat(),
        "end": query.end.isoformat(),
        "group_by": query.group_by,
        "usage_store": usage_store,
        "totals": totals,
        "groups": groups,
        "has_more": has_more,
        "storage": await _storage_view(tenant_id, limits, postgres_answers=usage_store == "ok"),
        "budget": await _budget_view(request, tenant_id, limits),
        **await _quota_view(request, tenant_id, limits),
    }
