"""Readiness: whether this instance can serve a request right now, for a load balancer to route by.

Liveness (GET /v1/health/live) asks only whether the process answers. A
gateway that answers but whose Postgres, ledger Redis or key store is gone
fails every request it is sent (a 503 key_registry_unavailable, a capped
tenant's 503 limits_unavailable, usage rows spooled to the local outbox), and
health used to say "ok" all the same, so the load balancer kept routing here
and nobody was told (OP-03, RR-10). Readiness (GET /v1/health/ready, and the
old GET /v1/health) runs one probe per dependency and answers 503 when any
of them fails, or once shutdown has begun.

Postgres is the exception (RUN-P1). A chat does not need it: its key is known
from the cache and its usage row waits in the outbox. But every instance asks
the same Postgres, so its failover of a minute took all of them out of the
load balancer together, and stopped every call the outbox was built to save.
So an instance stays ready through the outage for as long as it can serve one
(PostgresRideOut). Its checks still say "down", and dependency_up is 0.

Each probe is cut off after INFERROUTE_READY_CHECK_TIMEOUT_S, and every probe
runs at once, so a ready check takes at most that long. The route is public
(a load balancer has no key), so a verdict is reused for REUSE_S and callers
that arrive while one is being worked out wait for it: a flood of anonymous
ready checks costs Postgres and Redis at most one probe each per second, and
cannot take the pool the usage rows are written through.

The gateway also asks itself, every WATCH_EVERY_S (Readiness.watch). The gauge
the alerts read was set only when somebody asked, and the shipped deployment
has no load balancer: its image's probe asks liveness, Prometheus /metrics
(RUN-N6).

To add a check, add one line to standard_checks().
"""
from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path

import asyncpg  # type: ignore[import-untyped]  # no stubs; ci/mypy-baseline.txt lists the other modules

from app.auth.store import PostgresKeyStore
from app.core.database import refuse_schema_behind
from app.gateway.usage_outbox import takes_rows
from app.gateway.usage_writer import usage_rows_stuck
from app.observability.metrics import dependency_up

logger = logging.getLogger("inferroute")

OK = "ok"
# How long one verdict is reused. Short next to any probe interval (Kubernetes's
# shortest is 1 s), long enough that a flood of checks reaches no dependency.
REUSE_S = 1.0
WATCH_EVERY_S = 15.0  # Prometheus's scrape interval (prometheus.yml): each scrape finds a verdict no older
# A key hash no key can have (hash_api_key gives 64 hex digits): the key store's
# probe looks it up as a request's key lookup does.
_NO_SUCH_KEY_HASH = "readiness-probe-" + "0" * 48
# Rows that have waited this long are not waiting for their batch, nor for one retry: Postgres does not take them.
ROWS_STUCK_AFTER_S = 30.0


@dataclass(frozen=True)
class ReadyCheck:
    """One dependency: `probe` returns when it can serve, and raises (or hangs) when it cannot."""

    name: str
    probe: Callable[[], Awaitable[object]]
    on_postgres: bool = False  # it fails whenever Postgres is away


@dataclass(frozen=True)
class Verdict:
    """Each check's outcome: "ok", or "down: <why>" (an exception's type, never its text)."""

    checks: dict[str, str] = field(default_factory=dict)
    ridden_out: frozenset[str] = frozenset()  # checks that are down and do not stop this instance for now

    @property
    def ready(self) -> bool:
        return all(outcome == OK or name in self.ridden_out for name, outcome in self.checks.items())


class PostgresRideOut:
    """Whether this instance can go on serving model calls while Postgres is away.

    It can when all three hold:
    - it has had Postgres since it started: a new instance knows no key, and
      would refuse every call it was sent;
    - the outage is shorter than `limit_s`, after which the keys it knows
      stop working (None: keys are not kept in Postgres);
    - the volume of the usage outbox has room and can be written: every
      call's usage row waits there, and a row that cannot be kept is a call
      nobody is billed for.
    """

    def __init__(self, *, outbox_path: str | Path, min_free_bytes: int, limit_s: float | None,
                 clock: Callable[[], float] = time.monotonic):
        self._outbox_path = Path(outbox_path)
        self._min_free_bytes = min_free_bytes
        self._limit_s = limit_s
        self._clock = clock
        self._answered_at: float | None = None

    def postgres_answered(self) -> None:
        self._answered_at = self._clock()

    async def holds(self) -> bool:
        if self._answered_at is None:
            return False
        if self._limit_s is not None and self._clock() - self._answered_at >= self._limit_s:
            return False
        return await asyncio.to_thread(takes_rows, self._outbox_path, self._min_free_bytes)


class Readiness:
    """Runs the checks, at most once per REUSE_S, and keeps inferroute_dependency_up current."""

    def __init__(self, checks: list[ReadyCheck], *, timeout_s: float, reuse_s: float = REUSE_S,
                 ride_out: PostgresRideOut | None = None, clock: Callable[[], float] = time.monotonic):
        self.checks = list(checks)
        self._ride_out = ride_out
        self._timeout_s = timeout_s
        self._reuse_s = reuse_s
        self._clock = clock
        self._lock = asyncio.Lock()
        self._verdict: Verdict | None = None
        self._worked_out_at = 0.0

    async def verdict(self) -> Verdict:
        async with self._lock:  # one probe run at a time; the callers behind it reuse what it found
            if self._verdict is None or self._clock() - self._worked_out_at >= self._reuse_s:
                self._verdict = await self._run_checks()
                self._worked_out_at = self._clock()
            return self._verdict

    async def watch(self, every_s: float = WATCH_EVERY_S) -> None:
        """Run the checks for as long as the process does, so that inferroute_dependency_up never waits for a prober."""
        while True:
            try:
                await self.verdict()
            except Exception:  # a bug in one round must not leave the gauge at its last value for good
                logger.exception("Readiness checks failed")
            await asyncio.sleep(every_s)

    async def _run_checks(self) -> Verdict:
        outcomes = await asyncio.gather(*(self._outcome(check) for check in self.checks))
        checks = dict(zip((check.name for check in self.checks), outcomes, strict=True))
        ridden_out = await self._ridden_out(checks)
        if ridden_out and not (self._verdict and self._verdict.ridden_out):
            logger.warning("Postgres is away: this instance stays ready, serves the keys it knows, and keeps usage "
                           "rows in its outbox")
        return Verdict(checks, ridden_out)

    async def _ridden_out(self, checks: dict[str, str]) -> frozenset[str]:
        """The checks that are down only because Postgres is, while this instance can do without it."""
        on_postgres = [check.name for check in self.checks if check.on_postgres]
        if self._ride_out is None or not on_postgres:
            return frozenset()
        down = frozenset(name for name in on_postgres if checks[name] != OK)
        if not down:
            self._ride_out.postgres_answered()
            return frozenset()
        # Postgres itself must be what is away. One that answers with a table missing or a schema behind is
        # a fault that waiting does not mend.
        if checks.get("postgres", OK) == OK or not await self._ride_out.holds():
            return frozenset()
        return down

    async def _outcome(self, check: ReadyCheck) -> str:
        previous = self._verdict.checks.get(check.name) if self._verdict else None
        try:
            await asyncio.wait_for(check.probe(), self._timeout_s)
        except Exception as e:  # any failure, a timeout included, means "cannot serve"
            outcome = f"down: {type(e).__name__}"
            if previous != outcome:
                # Logged when it changes, not on every probe: a load balancer asks every few seconds.
                logger.warning("Dependency down: %s (%s: %s)", check.name, type(e).__name__, e)
        else:
            outcome = OK
            if previous not in (None, OK):
                logger.info("Dependency back: %s answers", check.name)
        dependency_up.labels(dependency=check.name).set(1 if outcome == OK else 0)
        return outcome


def standard_checks(config, *, db, limits_redis, key_registry) -> list[ReadyCheck]:
    """The dependencies a request needs, as these settings use them.

    - postgres: usage_log is the bill of record. While Postgres is away every
      row waits in this instance's local outbox, and the instance takes
      traffic for as long as postgres_ride_out() says.
    - schema: every migration this build needs is applied. Until then its
      queries name columns Postgres lacks: usage rows fail and wait.
    - redis: the ledger Redis, which holds USD budgets, token quotas and rate
      buckets, when any of them is on. Without it a capped tenant's call is
      refused, a token quota refuses too (quota_on_store_outage), and a rate
      limit is counted in this process.
    - key_store: in keys mode, where every call's key is looked up. The
      Postgres store is asked as the postgres check is (its own query, so a
      missing api_keys table is down), not through the store's own path,
      which waits for a pooled connection for as long as the pool is busy.
    - usage_rows: the next call's usage row has somewhere to go
      (UsageRowsCheck). A Postgres with a full disk answers every query above.
    """
    # Half the timeout for a pooled connection, the rest for a connection of the probe's own.
    acquire_s = config.ready_check_timeout_s / 2
    dsn = config.postgres_dsn
    checks = [ReadyCheck("postgres", PostgresCheck(db, dsn, acquire_s=acquire_s), on_postgres=True),
              ReadyCheck("schema", PostgresCheck(db, dsn, acquire_s=acquire_s, ask=refuse_schema_behind),
                         on_postgres=True),
              ReadyCheck("usage_rows", UsageRowsCheck(config.usage_outbox_path, config.usage_outbox_min_free_bytes))]
    if config.budget_enabled or config.quota_enabled or config.rate_limit_enabled:
        checks.append(ReadyCheck("redis", lambda: limits_redis.ping()))
    if config.auth_mode == "keys":
        if isinstance(key_registry.store, PostgresKeyStore):
            checks.append(ReadyCheck("key_store", PostgresCheck(
                db, dsn, acquire_s=acquire_s, query=("SELECT 1 FROM api_keys WHERE key_hash = $1", _NO_SUCH_KEY_HASH)),
                on_postgres=True))
        else:
            checks.append(ReadyCheck("key_store", lambda: key_registry.store.find_by_hash(_NO_SUCH_KEY_HASH)))
    return checks


def postgres_ride_out(config, key_registry) -> PostgresRideOut:
    """How long, and on what terms, these settings let an instance serve without Postgres."""
    limit_s = None
    if config.auth_mode == "keys" and isinstance(key_registry.store, PostgresKeyStore):
        # A key in use was asked about at most key_cache_ttl_s before Postgres went: ready no longer than it works.
        limit_s = max(0.0, config.key_cache_stale_s - config.key_cache_ttl_s)
    return PostgresRideOut(outbox_path=config.usage_outbox_path, min_free_bytes=config.usage_outbox_min_free_bytes,
                           limit_s=limit_s)


class NoRoomForUsageRows(Exception):
    """Postgres takes no usage rows, and the outbox's volume has no room for more."""


class UsageRowsCheck:
    """Whether a usage row that Postgres does not take can wait on disk (RUN-R5).

    Down only when both ways are shut: rows are stuck (usage_rows_stuck) and
    the outbox's volume is under its minimum or cannot be written. With the
    stores on one host they shut together, when its disk fills: Postgres
    still answers SELECT 1, and each call served from then on is one nobody
    is billed for.
    """

    def __init__(self, outbox_path: str | Path, min_free_bytes: int):
        self._outbox_path = Path(outbox_path)
        self._min_free_bytes = min_free_bytes

    async def __call__(self) -> None:
        if await asyncio.to_thread(self._nowhere_to_go):
            raise NoRoomForUsageRows(f"usage rows do not reach Postgres, and the volume of {self._outbox_path} has "
                                     f"under {self._min_free_bytes} bytes free or cannot be written")

    def _nowhere_to_go(self) -> bool:
        return not takes_rows(self._outbox_path, self._min_free_bytes) and usage_rows_stuck(ROWS_STUCK_AFTER_S)


class PostgresCheck:
    """Whether Postgres answers a query, asked so that neither a busy pool nor a slow connect misleads it.

    - A busy pool is not a Postgres that is down. Slow queries on a healthy
      server (GET /v1/usage over a long range, the nightly reconcile, a RAG
      search) can hold every pooled connection for seconds, and a probe that
      queued behind them timed out and took this instance out of the load
      balancer, and every instance under the same load with it: a wider
      outage than the slow queries cause. So the probe waits for a pooled
      connection only `acquire_s`; when none is free by then it asks
      Postgres on a connection of its own, opened and closed for the probe.
    - The pool is opened outside the probe's timeout. A connect cancelled
      part way starts the pool's reconnect backoff (app/core/database.py),
      and an unready instance gets no request that would open the pool, so a
      connect slower than the timeout (a recovering primary, TLS across
      regions) was cut off at every probe and the pool never opened. The
      connect runs as a task of its own: a probe that times out stops
      waiting for it, and the next probe finds it done.
    """

    def __init__(self, db, dsn: str, *, acquire_s: float, query: tuple[str, ...] = ("SELECT 1",),
                 ask: Callable[[asyncpg.Connection], Awaitable[object]] | None = None,
                 connect: Callable[[str], Awaitable[asyncpg.Connection]] = asyncpg.connect):
        self._db = db
        self._dsn = dsn
        self._acquire_s = acquire_s
        sql, *args = query
        self._ask = ask or (lambda conn: conn.fetchval(sql, *args))
        self._connect = connect
        self._opening: asyncio.Future | None = None

    async def __call__(self) -> None:
        pool = await self._pool()
        try:
            conn = await pool.acquire(timeout=self._acquire_s)
        except TimeoutError:  # every pooled connection is in use: busy, which says nothing of Postgres
            await self._ask_on_own_connection()
            return
        try:
            await self._ask(conn)
        finally:
            await pool.release(conn)

    async def _pool(self):
        """The gateway's pool, opened if it is not (raises at once while a failed connect's backoff runs)."""
        if self._opening is None or self._opening.done():
            self._opening = asyncio.ensure_future(self._db.get_pool())
            # A connect that fails after its probe stopped waiting is reported by the next probe's own.
            self._opening.add_done_callback(lambda task: task.cancelled() or task.exception())
        return await asyncio.shield(self._opening)

    async def _ask_on_own_connection(self) -> None:
        conn = await self._connect(self._dsn)
        try:
            await self._ask(conn)
        except BaseException:  # a timeout's cancellation included: close at once, without a goodbye
            conn.terminate()
            raise
        await conn.close()
