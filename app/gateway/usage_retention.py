"""usage_log retention: rows older than usage_retention_days are purged (SEC-G11, OP-11).

usage_log is the billing record, so it outlives the tenant: deleting a tenant
leaves its rows here, and they go once they are older than the window, like
every other tenant's. Without this the table grew forever.

The purge runs in the background, every PURGE_INTERVAL_S, in one instance at
a time (a session advisory lock), and deletes in batches by id, so no
statement holds row locks on a large range for long or blocks the inserts
that keep arriving. A failure (Postgres away) is logged and retried at the
next interval.
"""
import asyncio
import logging
from datetime import datetime, timedelta
from typing import Callable

from app.auth.keys import utc_now
from app.auth.tenant_data import row_count

logger = logging.getLogger("inferroute")

PURGE_INTERVAL_S = 3600.0
FIRST_PURGE_DELAY_S = 60.0  # after startup, which has its own work to do
_BATCH_ROWS = 10_000
_PURGE_LOCK = 7349003  # beside the migration's 7349001 and the index build's 7349002

_PURGE_BATCH_SQL = """DELETE FROM usage_log WHERE id IN (
    SELECT id FROM usage_log WHERE created_at < $1 ORDER BY created_at LIMIT $2)"""


async def purge_expired_usage(database, retention_days: int, now: datetime) -> int:
    """Delete usage rows created more than `retention_days` before `now`: how many went.

    0 when another instance holds the purge lock (it is purging now).
    """
    cutoff = now - timedelta(days=retention_days)
    pool = await database.get_pool()
    async with pool.acquire() as conn:
        if not await conn.fetchval("SELECT pg_try_advisory_lock($1)", _PURGE_LOCK):
            return 0
        try:
            purged = 0
            while True:
                deleted = row_count(await conn.execute(_PURGE_BATCH_SQL, cutoff, _BATCH_ROWS))
                purged += deleted
                if deleted < _BATCH_ROWS:
                    return purged
        finally:
            await conn.execute("SELECT pg_advisory_unlock($1)", _PURGE_LOCK)


class UsageRetention:
    """The background purge. retention_days 0 keeps every row: start() then does nothing."""

    def __init__(self, database, retention_days: int, *, interval_s: float = PURGE_INTERVAL_S,
                 first_delay_s: float = FIRST_PURGE_DELAY_S, clock: Callable[[], datetime] = utc_now):
        self._database = database
        self._retention_days = retention_days
        self._interval_s = interval_s
        self._first_delay_s = first_delay_s
        self._clock = clock
        self._task: asyncio.Task | None = None

    @property
    def running(self) -> bool:
        return self._task is not None and not self._task.done()

    def start(self) -> None:
        if self._retention_days > 0 and self._task is None:
            self._task = asyncio.get_running_loop().create_task(self._run())

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None

    async def run_once(self) -> int:
        """One purge. Never raises: a failure is logged, and the next interval tries again."""
        try:
            purged = await purge_expired_usage(self._database, self._retention_days, self._clock())
        except Exception as e:
            logger.warning("usage_log retention purge failed, retried in %.0f s: %s: %s", self._interval_s,
                           type(e).__name__, e)
            return 0
        if purged:
            logger.info("Purged %d usage rows older than %d days", purged, self._retention_days)
        return purged

    async def _run(self) -> None:
        await asyncio.sleep(self._first_delay_s)
        while True:
            await self.run_once()
            await asyncio.sleep(self._interval_s)
