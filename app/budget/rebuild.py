"""usage_log, the record of truth for money: rebuild a lost ledger from it, and reconcile the two each night.

The ledger in Redis is what a cap is checked against; usage_log in Postgres
is what was billed. They differ by design: the ledger charges an unknown
cost at its bound and an expired reservation in full, and a row still in the
outbox is not in the log yet. So the ledger may be above the log, and that
is reported; the ledger below the log means Redis lost charges, and that is
corrected (MON-01, OP-01):

- spent_in_log: a scope's spend for its period, which the ledger reads when
  Redis may have lost the scope (app/budget/ledger.py, the tenant's epoch);
- reconcile: for every tenant and key with usage this month, the ledger's
  month and day against the log's. A ledger below the log is raised to it
  (never lowered), and both directions go to inferroute_budget_ledger_drift_usd;
- NightlyReconcile: runs reconcile once a night, on one instance (a Redis lock).
"""
import asyncio
import logging
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from decimal import Decimal

from app.budget.ledger import NANOS_PER_USD, BudgetLedger, BudgetScope, budget_scopes, to_usd
from app.core.config import settings
from app.core.database import db
from app.observability.metrics import (
    budget_ledger_drift_usd,
    budget_ledger_rebuilds_total,
    budget_reconcile_last_success,
)

logger = logging.getLogger("inferroute")

# A rebuild runs on a request's path, after Redis lost the ledger: long enough
# to sum a busy tenant's month on the (tenant_id, created_at) index, short
# enough that the request still gets an answer (a 503 to retry, past it).
REBUILD_QUERY_TIMEOUT_S = 5.0
# The nightly query sums a whole month for every tenant.
RECONCILE_QUERY_TIMEOUT_S = 300.0

_COST = "COALESCE(cost_usd_exact, cost_usd)"
# {cost} is _counted_cost(): what the ledger is charged for a row.
_SPENT_SQL = ("SELECT COALESCE(SUM({cost}), 0) FROM usage_log "
              "WHERE tenant_id = $1 AND created_at >= $2 AND created_at < $3")
_KEY_SPENT_SQL = _SPENT_SQL + " AND key_id = $4"

# Per tenant and key: the month's and the day's spend and row count, up to the cutoff.
_RECONCILE_SQL = """
SELECT tenant_id, key_id,
       COALESCE(SUM({cost}), 0) AS month_usd, COUNT(*) AS month_rows,
       COALESCE(SUM({cost}) FILTER (WHERE created_at >= $2), 0) AS day_usd,
       COUNT(*) FILTER (WHERE created_at >= $2) AS day_rows
FROM usage_log
WHERE created_at >= $1 AND created_at < $3
GROUP BY tenant_id, key_id
"""


def _counted_cost() -> str:
    """A row's cost as its ledger counts it: the gateway's own calls (purpose gateway_internal, package 11)
    are not charged to the tenant unless INFERROUTE_GATEWAY_INTERNAL_COUNTS_AGAINST_CAPS is on."""
    if settings.gateway_internal_counts_against_caps:
        return _COST
    return f"CASE WHEN purpose = 'gateway_internal' THEN 0 ELSE {_COST} END"


def _nanos(usd) -> int:
    return int((Decimal(usd or 0) * NANOS_PER_USD).to_integral_value())


async def spent_in_log(scope: BudgetScope) -> int:
    """What usage_log has for the scope's tenant (or key) in its period, in nano-dollars. Raises when Postgres does."""
    starts = datetime.fromtimestamp(scope.starts_at, timezone.utc)
    ends = datetime.fromtimestamp(scope.resets_at, timezone.utc)
    sql, args = (_KEY_SPENT_SQL, [scope.tenant_id, starts, ends, scope.key_id]) if scope.key_id else \
        (_SPENT_SQL, [scope.tenant_id, starts, ends])
    sql = sql.format(cost=_counted_cost())
    async with asyncio.timeout(REBUILD_QUERY_TIMEOUT_S):
        pool = await db.get_pool()
        async with pool.acquire() as conn:
            return _nanos(await conn.fetchval(sql, *args))


@dataclass
class _Logged:
    """One scope's spend in the log, and how many rows it sums (each rounds by under a nano-dollar)."""

    nanos: int = 0
    rows: int = 0

    def add(self, usd, rows: int) -> None:
        self.nanos += _nanos(usd)
        self.rows += rows


@dataclass
class ReconcileReport:
    scopes: int = 0
    below_log_nanos: int = 0  # what the ledger missed, now raised to the log
    above_log_nanos: int = 0
    raised: list[tuple[str, int]] = field(default_factory=list)  # (ledger key, nanos added)
    finished_at: float = 0.0  # unix seconds


async def reconcile(ledger: BudgetLedger, *, now: datetime | None = None,
                    settle_margin_s: float = 900) -> ReconcileReport:
    """Compare every ledger with usage_log for this month and today; raise each one that is below.

    Rows newer than `settle_margin_s` are left out, and the ledger is read
    after the query: a call whose row is written but whose hold has not
    settled yet would otherwise look missing, and raising the ledger for it
    would charge it twice once it settles. For the same reason a hold that
    expired unsettled is charged before the ledger is read, as the tenant's
    next reservation would charge it: its call counts at its bound, once.
    That holds while Redis still has the scope's ledger hash. An evicted
    ledger's holds are left in :pending for the next reservation's rebuild,
    which counts them at their bound on top of the log it raises to: a call
    whose row was written but whose settle was lost counts twice then. That
    errs safe (it refuses early, by at most the hold's bound), and telling a
    held call with a row from one without would need more than the log's sums.
    """
    now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    logged = await _logged_by_scope(now, now - timedelta(seconds=settle_margin_s))
    report = ReconcileReport()
    by_tenant: dict[str, list[tuple[BudgetScope, _Logged]]] = defaultdict(list)
    for scope, entry in logged:
        by_tenant[scope.tenant_id].append((scope, entry))
    for entries in by_tenant.values():  # one tenant's keys share a Redis Cluster slot
        await _reconcile_tenant(ledger, entries, report)
    _publish(report)
    return report


async def _logged_by_scope(now: datetime, cutoff: datetime) -> list[tuple[BudgetScope, _Logged]]:
    month_start = datetime(now.year, now.month, 1, tzinfo=timezone.utc)
    day_start = datetime(now.year, now.month, now.day, tzinfo=timezone.utc)
    async with asyncio.timeout(RECONCILE_QUERY_TIMEOUT_S):
        pool = await db.get_pool()
        async with pool.acquire() as conn:
            rows = await conn.fetch(_RECONCILE_SQL.format(cost=_counted_cost()), month_start, day_start, cutoff, timeout=RECONCILE_QUERY_TIMEOUT_S)
    totals: dict[str, _Logged] = defaultdict(_Logged)
    scopes: dict[str, BudgetScope] = {}
    for row in rows:
        tenant_month, tenant_day, *key_scopes = budget_scopes(
            row["tenant_id"], row["key_id"], tenant_monthly_usd=None, tenant_daily_usd=None, now=now)
        pairs = [(tenant_month, row["month_usd"], row["month_rows"]), (tenant_day, row["day_usd"], row["day_rows"])]
        if key_scopes:
            key_month, key_day = key_scopes
            pairs += [(key_month, row["month_usd"], row["month_rows"]), (key_day, row["day_usd"], row["day_rows"])]
        for scope, usd, count in pairs:
            scopes.setdefault(scope.ledger_key, scope)
            totals[scope.ledger_key].add(usd, int(count))
    return [(scopes[key], totals[key]) for key in scopes]


async def _reconcile_tenant(ledger: BudgetLedger, entries: list[tuple[BudgetScope, _Logged]],
                            report: ReconcileReport) -> None:
    spent = await ledger.charge_expired([scope for scope, _ in entries])
    below: list[tuple[BudgetScope, int]] = []
    for (scope, entry), in_ledger in zip(entries, spent, strict=True):
        report.scopes += 1
        drift = entry.nanos - in_ledger
        if drift > entry.rows:  # past what rounding each row to a nano-dollar can explain
            below.append((scope, entry.nanos))
            report.below_log_nanos += drift
        elif drift < -entry.rows:
            report.above_log_nanos += -drift
    before = await ledger.raise_to_log(below) if below else []
    for (scope, nanos), was in zip(below, before, strict=True):
        if was is not None and nanos > was:
            report.raised.append((scope.ledger_key, nanos - was))
            budget_ledger_rebuilds_total.labels(reason="reconcile").inc()


def _publish(report: ReconcileReport) -> None:
    budget_ledger_drift_usd.labels(direction="ledger_below_log").set(to_usd(report.below_log_nanos))
    budget_ledger_drift_usd.labels(direction="ledger_above_log").set(to_usd(report.above_log_nanos))
    report.finished_at = time.time()
    budget_reconcile_last_success.set(report.finished_at)
    if report.raised:
        largest = sorted(report.raised, key=lambda item: -item[1])[:5]
        logger.warning("Budget reconcile: %d of %d ledgers were below usage_log by $%.6f in all, and were raised "
                       "to it. Largest: %s", len(report.raised), report.scopes, to_usd(report.below_log_nanos),
                       ", ".join(f"{key} +${to_usd(nanos):.6f}" for key, nanos in largest))
    else:
        logger.info("Budget reconcile: %d ledgers checked against usage_log, none below it ($%.6f above it in all)",
                    report.scopes, to_usd(report.above_log_nanos))


# When a reconcile last finished on any instance (unix seconds), kept in the
# ledger Redis beside the nightly lock. Only the instance that took the lock
# reconciles, so a gauge each process kept for itself said 0 on every other
# one, and on every process started since, and an alert on it fired for ever
# on a healthy cluster of two. Every instance exports this shared time instead.
LAST_SUCCESS_KEY = "budget:reconcile:last_success"


class NightlyReconcile:
    """Runs reconcile once a night at `hour_utc`, on whichever instance takes that night's Redis lock first."""

    def __init__(self, ledger: BudgetLedger, redis, *, hour_utc: int, settle_margin_s: float):
        self._ledger = ledger
        self._redis = redis
        self._hour_utc = hour_utc
        self._settle_margin_s = settle_margin_s
        self._task: asyncio.Task | None = None

    def start(self) -> None:
        self._task = asyncio.create_task(self._loop(), name="budget-reconcile")

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None

    def seconds_until_next_run(self, now: datetime) -> float:
        run_at = now.replace(hour=self._hour_utc, minute=0, second=0, microsecond=0)
        if run_at <= now:
            run_at += timedelta(days=1)
        return (run_at - now).total_seconds()

    async def _loop(self) -> None:
        await self.export_last_success()
        while True:
            await asyncio.sleep(self.seconds_until_next_run(datetime.now(timezone.utc)))
            await self.run_once()

    async def export_last_success(self) -> None:
        """Set this process's gauge to the cluster's last success, read from Redis. Never raises.

        Where no reconcile has finished yet (a new deployment, or Redis lost
        the key), the clock starts now: a reconcile that never succeeds is
        then reported a day after the first instance began waiting for one.
        """
        try:
            await self._redis.set(LAST_SUCCESS_KEY, repr(time.time()), nx=True)
            budget_reconcile_last_success.set(float(await self._redis.get(LAST_SUCCESS_KEY)))
        except Exception as e:
            logger.warning("Could not read when the budget reconcile last finished (%s: %s)", type(e).__name__, e)

    async def run_once(self, now: datetime | None = None) -> ReconcileReport | None:
        """Reconcile, unless another instance already took tonight's lock. Never raises: it runs again tomorrow."""
        now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
        try:
            lock = f"budget:reconcile:{now:%Y%m%d}"
            if not await self._redis.set(lock, "1", nx=True, ex=2 * 86_400):
                await self.export_last_success()  # the last night's, until the instance with the lock finishes
                return None
            report = await reconcile(self._ledger, now=now, settle_margin_s=self._settle_margin_s)
        except Exception as e:
            logger.warning("Budget reconcile failed, tried again tomorrow (%s: %s)", type(e).__name__, e)
            return None
        try:
            await self._redis.set(LAST_SUCCESS_KEY, repr(report.finished_at))
        except Exception as e:
            logger.warning("Budget reconcile finished, but could not record it in Redis (%s: %s)",
                           type(e).__name__, e)
        return report
