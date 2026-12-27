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
from collections.abc import Awaitable, Callable, Coroutine, Hashable
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any, TypeVar

from app.budget.ledger import NANOS_PER_USD, BudgetLedger, BudgetScope, budget_scopes, to_usd
from app.core.config import settings
from app.core.database import QueryCanceledError, db
from app.gateway.usage_outbox import ReplayResult
from app.observability.logs import start_outside_request
from app.observability.metrics import (
    budget_ledger_drift_usd,
    budget_ledger_rebuilds_total,
    budget_reconcile_last_success,
)
from app.ratelimit.quota import NoConnectionFree, TokenSumTooSlow

logger = logging.getLogger("inferroute")

Answer = TypeVar("Answer")
Window = tuple[datetime, datetime]  # from, until
SumsOf = Callable[[list], Awaitable[dict]]

# A rebuild runs on a request's path, after Redis lost the ledger: long enough
# to sum a busy tenant's month on the (tenant_id, created_at) index, short
# enough that the request still gets an answer (a 503 to retry, past it).
REBUILD_QUERY_TIMEOUT_S = 5.0
# How often a rebuild looks again whether another pass has written the outbox's rows.
_BUSY_WAIT_S = 0.02
# The part of the time left that Postgres gives a token sum, and the outbox its rows' write: the rest is for the
# answer to come back in, before the caller gives up without one.
_SUM_TIME_SHARE = 0.9
# The nightly query sums a whole month for every tenant.
RECONCILE_QUERY_TIMEOUT_S = 300.0

# What a row's call was charged to the caps. charged_usd says it (MONEY-N4); it differs from the cost where the
# cost is unknown (an attempt nobody answered is charged its bound, and its cost is NULL) or estimated (a stream
# that broke off is charged its whole hold). Rows from before the column fall back to the cost.
_COST = "COALESCE(charged_usd, cost_usd_exact, cost_usd)"
# {cost} is _counted_cost(): what the ledger is charged for a row.
_SPENT_SQL = ("SELECT COALESCE(SUM({cost}), 0) FROM usage_log "
              "WHERE tenant_id = $1 AND created_at >= $2 AND created_at < $3")
_KEY_SPENT_SQL = (_SPENT_SQL.replace(" FROM usage_log", ", key_id FROM usage_log")
                  + " AND key_id = ANY($4::text[]) GROUP BY key_id")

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
    """A row's charge as its ledger counts it: the gateway's own calls (purpose gateway_internal, package 11)
    are not charged to the tenant unless INFERROUTE_GATEWAY_INTERNAL_COUNTS_AGAINST_CAPS is on."""
    if settings.gateway_internal_counts_against_caps:
        return _COST
    return f"CASE WHEN purpose = 'gateway_internal' THEN 0 ELSE {_COST} END"


def _nanos(usd) -> int:
    return int((Decimal(usd or 0) * NANOS_PER_USD).to_integral_value())


def _no_answer(what: str) -> TimeoutError:
    """The error for `what` that did not come in time: a pool that is busy is not a Postgres that is away.

    What waits for a connection while every one the pool may open is in use has learned nothing of Postgres.
    """
    pool = db._pool  # as it is: get_pool() would connect, and wait for that
    if pool is not None and pool.get_idle_size() == 0 and pool.get_size() >= pool.get_max_size():
        return NoConnectionFree(f"{what}: every Postgres connection was in use")
    return TimeoutError(what)


def _nobody_may_read(task: asyncio.Task) -> None:
    """Take a finished task's error, so that asyncio does not report it when every caller has left."""
    if not task.cancelled():
        task.exception()


class WaitingRows:
    """The usage rows this instance's outbox holds, and one wait for them that every rebuild shares.

    usage_log's sum is short of these rows until they are written. After a
    Redis loss every tenant's first call needs them there, all at once. Each
    used to run passes of its own: a pass finds another one under way in no
    time, so 300 callers made 25,000 of them, which kept the event loop from
    the one that wrote.
    """

    def __init__(self, waiting: Callable[[], bool], replay_pass: Callable[[], Awaitable[ReplayResult]]):
        self._waiting = waiting
        self._replay_pass = replay_pass
        self._write: asyncio.Task[bool] | None = None  # the last one started: whether it wrote them all

    async def written(self) -> None:
        """Return once usage_log has the rows the outbox held when this was called.

        Raises when they cannot be written: a counter rebuilt without them
        would pass for whole. It ends a little before a rebuild's limit, so
        that its caller learns why (_no_answer). One that gives up leaves the
        write to the others.
        """
        try:
            async with asyncio.timeout(REBUILD_QUERY_TIMEOUT_S * _SUM_TIME_SHARE):
                await self._written()
        except TimeoutError:
            raise _no_answer("usage rows in the outbox were not written in time") from None

    async def _written(self) -> None:
        before = self._write
        if before is not None and not before.done():
            await asyncio.wait([before])  # it may have begun before this caller's rows came in
        if not self._waiting():
            return
        if self._write is before:  # else another caller that waited for it has started the next one
            self._write = start_outside_request(self._write_them())
            self._write.add_done_callback(_nobody_may_read)
        write = self._write
        assert write is not None
        await asyncio.wait([write])
        if not write.result():
            raise RuntimeError("usage rows in the outbox could not be written")

    async def _write_them(self) -> bool:
        """Whether what waited when it began is written, by this pass or another. False: Postgres does not take the rows."""
        async with asyncio.timeout(REBUILD_QUERY_TIMEOUT_S):  # as long as its first caller may wait
            while self._waiting():
                result = await self._replay_pass()
                if not result.busy:
                    return result.finished  # what came in since is of calls after this one began
                await asyncio.sleep(_BUSY_WAIT_S)  # another pass is writing them
            return True


async def _answered_within(seconds: float, query: Coroutine[Any, Any, Answer]) -> Answer:
    """`query`'s result, or TimeoutError once `seconds` are over: not later, whatever its connection does.

    A cancelled asyncpg query first waits for the server to confirm the
    cancel, and for the connection to be reset. With a Postgres that hangs,
    that kept a request 30 s past its 5 (the pool's command timeout). So a
    query that ran out of time cleans up on its own, with nobody waiting.
    """
    task = asyncio.create_task(query)
    task.add_done_callback(_nobody_may_read)
    try:
        await asyncio.wait([task], timeout=seconds)
        if not task.done():
            raise TimeoutError(f"no answer from Postgres within {seconds:.1f} s")
        return task.result()
    finally:
        task.cancel()  # does nothing to one that is done


class _OneQuery:
    """Sums asked for in the same moment that one query can answer: a tenant's month and day, or its keys' over one window.

    They are rebuilt together (app/budget/shared_runs.py), and each asks for
    its own sum. One query reads the rows of them all anyway: the index is by
    tenant and time.
    """

    def __init__(self) -> None:
        self._asked: dict[Hashable, _Asked] = {}  # by what they have in common, until their query is sent

    async def sum(self, common: Hashable, each: Hashable, query: SumsOf) -> int:
        """The sum for `each`, 0 when the answer has none. The first caller's `query` answers for all of `common`."""
        asked = self._asked.get(common)
        if asked is None:
            asked = self._asked[common] = _Asked()
            asked.answer = asyncio.create_task(self._send(common, asked, query))
            asked.answer.add_done_callback(_nobody_may_read)
        asked.of.append(each)
        asked.callers += 1
        try:
            await asyncio.wait([asked.answer])
            return asked.answer.result().get(each, 0)
        finally:
            asked.callers -= 1
            if not asked.callers:
                asked.answer.cancel()  # does nothing to one that is done

    async def _send(self, common: Hashable, asked: "_Asked", query: SumsOf) -> dict:
        try:
            await asyncio.sleep(0)  # until every caller that is ready now has asked
        finally:
            del self._asked[common]
        return await query(asked.of)


class _Asked:
    def __init__(self) -> None:
        self.of: list = []
        self.callers = 0
        self.answer: asyncio.Task[dict]


_spends, _key_tokens = _OneQuery(), _OneQuery()


async def spent_in_log(scope: BudgetScope) -> int:
    """What usage_log has for the scope's tenant (or key) in its period, in nano-dollars. Raises when Postgres does."""
    window = (datetime.fromtimestamp(scope.starts_at, timezone.utc),
              datetime.fromtimestamp(scope.resets_at, timezone.utc))
    if scope.key_id:
        return await _spends.sum((scope.tenant_id, window), scope.key_id,
                                 lambda keys: _spent_by_key(scope.tenant_id, window, keys))
    # The caller needs the month and the day both, so a day that waits for the month's rows costs it nothing.
    return await _spends.sum(scope.tenant_id, window, lambda windows: _spent_by_window(scope.tenant_id, windows))


async def _spent_by_key(tenant_id: str, window: Window, keys: list[str]) -> dict[str, int]:
    return {key: _nanos(usd) for usd, key in await _spent_rows(_KEY_SPENT_SQL, tenant_id, *window, keys)}


async def _spent_by_window(tenant_id: str, windows: list[Window]) -> dict[Window, int]:
    """One pass over the rows of them all, with a column for the part in each."""
    starts, ends = zip(*windows, strict=True)
    columns, args = "", [tenant_id, min(starts), max(ends)]
    for window in windows:
        columns += (f", COALESCE(SUM({{cost}}) FILTER (WHERE created_at >= ${len(args) + 1} "
                    f"AND created_at < ${len(args) + 2}), 0)")
        args += window
    [(_, *spent)] = await _spent_rows(_SPENT_SQL.replace(" FROM usage_log", columns + " FROM usage_log"), *args)
    return {window: _nanos(usd) for window, usd in zip(windows, spent, strict=True)}


async def _spent_rows(sql: str, *args) -> list:
    async def rows() -> list:
        pool = await db.get_pool()
        async with pool.acquire() as conn:
            return await conn.fetch(sql.replace("{cost}", _counted_cost()), *args)

    return await _answered_within(REBUILD_QUERY_TIMEOUT_S, rows())


# What a token quota counts: the calls a provider billed the tenant's own requests for. A cache hit used
# nothing, and the gateway's own calls are never held against a quota.
_TOKENS_SQL = ("SELECT COALESCE(SUM(input_tokens + output_tokens), 0) FROM usage_log "
               "WHERE tenant_id = $1 AND created_at >= $2 AND NOT COALESCE(cache_hit, FALSE) "
               "AND purpose <> 'gateway_internal'")
_KEY_TOKENS_SQL = (_TOKENS_SQL.replace(" FROM usage_log", ", key_id FROM usage_log")
                   + " AND key_id = ANY($3::text[]) GROUP BY key_id")


async def tokens_in_log(tenant_id: str, key_id: str | None, since: datetime, *,
                        within_s: float = REBUILD_QUERY_TIMEOUT_S) -> int:
    """The tokens usage_log has for a tenant (or one of its keys) since `since`. Raises when Postgres does.

    What a token quota is rebuilt from when Redis lost it (app/ratelimit/quota.py).
    An attempt that was never answered is in the log without its tokens (the
    provider never said), so the hold the quota charged for it is not here.
    """
    async def by_key(keys: list[str]) -> dict[str, int]:
        return {key: int(tokens) for tokens, key in await _token_rows(within_s, _KEY_TOKENS_SQL, tenant_id, since, keys)}

    if key_id:
        return await _key_tokens.sum((tenant_id, since), key_id, by_key)
    [[tokens]] = await _token_rows(within_s, _TOKENS_SQL, tenant_id, since)
    return int(tokens)


async def _token_rows(within_s: float, sql: str, *args) -> list:
    """The rows of a token sum.

    Postgres itself stops a sum that takes too long, a little before
    `within_s` is over: its answer (TokenSumTooSlow) says that it is there and
    this one sum is slow. So does a busy pool, when the sum never got a
    connection. No answer at all is a TimeoutError.
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + within_s
    asked = False

    async def rows() -> list:
        nonlocal asked
        pool = await db.get_pool()
        async with pool.acquire() as conn, conn.transaction(readonly=True):
            asked = True
            limit_ms = max(1, int((deadline - loop.time()) * _SUM_TIME_SHARE * 1000))
            await conn.execute(f"SET LOCAL statement_timeout = {limit_ms}")  # for this transaction alone
            try:
                return await conn.fetch(sql, *args)
            except QueryCanceledError as e:
                raise TokenSumTooSlow(f"the sum was stopped after {limit_ms} ms") from e

    try:
        return await _answered_within(within_s, rows())
    except TokenSumTooSlow:
        raise
    except TimeoutError as e:
        if asked:
            raise
        raise _no_answer(str(e)) from None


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
