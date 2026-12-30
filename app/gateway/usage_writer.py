"""The rows of usage_log: kept on disk when a call is billed, written to Postgres in batches (PERF-03).

_log_usage() makes a row and keeps it in the outbox; UsageWriter moves the
outbox to Postgres off every request's path; a pass (_replay_pass) also bills
the calls that a dead process left open. The routes only call _log_usage() and
_kept_in_one_write(); app/main.py starts and stops the replay.
"""
import asyncio
import errno
import json
import logging
import os
import time
from collections.abc import AsyncIterator
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import asyncpg
from contextlib import asynccontextmanager
from app.budget.ledger import BudgetScope
from app.budget.rebuild import REBUILD_QUERY_TIMEOUT_S, WaitingRows, spent_in_log
from app.gateway.group_commit import on_disk
from app.gateway.models import InferRouteUsage
from app.gateway.attempt_journal import OrphanJournal
from app.gateway.usage_outbox import BatchCutShort, ReplayResult, UsageOutbox, Waiting
from app.gateway.usage_row import OUTBOX_LINE_VERSION, LineFromNewerBuild, UsageRow, outbox_file
from app.observability.log_words import told
from app.observability.log_writer import ONLY_RECORD
from app.observability.logs import start_outside_request
from app.observability.metrics import (
    usage_attempts_interrupted_total,
    usage_outbox_rows,
    usage_rows_dropped_total,
    usage_rows_replayed_total,
    usage_rows_sanitized_total,
    usage_rows_spooled_total,
    usage_rows_written_total,
)
from app.observability.usage_metrics import record_billed_usage
from app.core.database import USAGE_ROW_ID_INDEX, db
from app.core.config import settings
from app.routing.pricing import PRICE_VERSION, PricedPart

logger = logging.getLogger("inferroute")
# The extra of a line that holds a row nothing else holds any more: it never makes way for another line.
_ONLY_RECORD = {ONLY_RECORD: True}


# A plain INSERT, which runs before idx_usage_log_row_id is built as after.
# A row whose row_id usage_log already has went in before (an outbox replay
# cut off after its INSERT): the index refuses it, and _insert_usage reads
# that refusal, and only that one, as "written before". ON CONFLICT DO
# NOTHING named no index, so it also skipped a row that clashed on anything
# else: a billed row whose id the sequence handed out again (a restore that
# left the sequence behind) vanished as "already written", unlogged.
_USAGE_INSERT = """INSERT INTO usage_log
    (tenant_id, provider, model, input_tokens, output_tokens, total_tokens, cost_usd, cache_hit,
     routing_decision, trace_id, request_id, key_id, requested_model, cache_read_tokens,
     cache_write_tokens, finish_reason, metadata, cost_usd_exact, sanitized, row_id, cost_status,
     purpose, part, cache_write_1h_tokens, unit_prices, price_version, region, charged_usd, created_at)
    VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16, $17::jsonb, $18, $19,
            $20::uuid, $21, $22, $23, $24, $25::jsonb, $26, $27, $28, COALESCE($29::timestamptz, NOW()))"""

# Failures that say this row cannot go in as it is (a value out of range, a
# broken constraint). Every other failure (Postgres down, unreachable, timing
# out, its schema not in place yet, or one we did not foresee) keeps the row
# in the outbox: a billing row dropped on a surprise error is worse than a
# file that grows, which the spooled metric shows. ValueError covers
# asyncpg's client-side DataError.
_ROW_REJECTED = (asyncpg.DataError, asyncpg.IntegrityConstraintViolationError, ValueError, TypeError, KeyError)

# The longest one write to usage_log waits for Postgres (the pool, then the
# INSERT of a batch, or of one row the disk could not keep): past it the
# rows wait in the outbox for the next pass. A stalled Postgres must not hold
# the writer, or a stream's close (streaming.CLOSE_TIMEOUT_S), for ever (MON-03).
USAGE_INSERT_TIMEOUT_S = 5.0

# The outbox file is named for its line format (app/gateway/usage_row.py
# OUTBOX_LINE_FIELDS). A build up to 720cead keeps rows in
# INFERROUTE_USAGE_OUTBOX_PATH itself, and its replay drops a line with
# fields it does not know (the bill-of-record ones: TypeError). During a
# rolling deploy old and new workers share that directory, so each later
# format has a file of its own, `<path>.v<format>`, which no older build
# claims. A build writes its newest and drains every older one as well: an
# older build's lines are rows this one can read.
USAGE_OUTBOX_FORMAT_SUFFIX = outbox_file("", OUTBOX_LINE_VERSION)


def usage_outbox_at(path: str) -> UsageOutbox:
    """The outbox for INFERROUTE_USAGE_OUTBOX_PATH `path`: this build's file, draining those older builds keep (oldest first)."""
    return UsageOutbox(outbox_file(path, OUTBOX_LINE_VERSION),
                       earlier=[outbox_file(path, version) for version in range(1, OUTBOX_LINE_VERSION)])


_outbox = usage_outbox_at(settings.usage_outbox_path)
# Rows a write to usage_log failed for, so far (their row ids): written later,
# they count as replayed (inferroute_usage_rows_replayed_total).
_spooled: set[str] = set()
# time.monotonic() when a row last found no place at all (_insert_now); None once a later one was kept.
_lost_at: float | None = None
# How long a lost row says that the next one would be lost too. Then calls may come and try again: with nothing
# waiting on disk, only a new row can show that Postgres takes them.
LOST_COUNTS_FOR_S = 60.0


async def _insert_usage(row: UsageRow, created_at: datetime | None = None) -> bool:
    """INSERT one row. False when usage_log already had it (its row_id): it went in before.

    Any other refusal is raised, so that the row is logged and counted
    (_insert_storable), not taken for one already written.
    """
    pool = await db.get_pool()
    async with pool.acquire() as conn:
        try:
            await conn.execute(_USAGE_INSERT, *row.insert_args(), created_at)
        except asyncpg.UniqueViolationError as e:
            if e.constraint_name != USAGE_ROW_ID_INDEX:
                raise
            return False
    return True


async def _insert_storable(row: UsageRow, created_at: datetime | None = None) -> int:
    """Insert `row`; one Postgres refuses as written goes in once more as its storable copy.

    Returns the rows added: 1, or 0 when usage_log had the row already or
    refused even its storable copy (then it is dropped, logged and
    counted). Raises what the insert raises for any other failure: Postgres
    is away, and the row is for the outbox.
    """
    try:
        return int(await _insert_usage(row, created_at))
    except _ROW_REJECTED as refused:
        storable, changed = row.storable()
        if not changed:
            _drop(row, created_at, refused)
            return 0
        logger.error("Postgres refused the usage row for request %s (%s): it goes in with %s made storable "
                     "(sanitized = true)", row.request_id, refused, ", ".join(changed))
    try:
        added = await _insert_usage(storable, created_at)
    except _ROW_REJECTED as refused:
        _drop(row, created_at, refused)
        return 0
    usage_rows_sanitized_total.inc()
    return int(added)


def _given_row_id(row_id: str | None) -> dict[str, Any]:
    """UsageRow's row_id keyword, when the call has one (an attempt line's); else UsageRow makes a new id."""
    return {"row_id": row_id} if row_id else {}


class _RowsCutShort(Exception):
    """Postgres stopped answering after the first `done` rows of a batch went in (`added` of them new)."""

    def __init__(self, done: int, added: int, error: Exception):
        super().__init__(told(error))
        self.done, self.added, self.error = done, added, error


async def _insert_batch(rows: list[tuple[UsageRow, datetime | None]]) -> int:
    """INSERT `rows` in one round trip; the rows added. Raises when Postgres is away (the rows wait).

    executemany is atomic: one row it refuses (a row_id usage_log has, from
    a replay cut off after its INSERT; a value Postgres cannot keep) undoes
    the batch, which then goes in one row at a time, each as _insert_storable
    decides.
    """
    if not rows:
        return 0
    try:
        async with asyncio.timeout(USAGE_INSERT_TIMEOUT_S):
            pool = await db.get_pool()
            async with pool.acquire() as conn:
                await conn.executemany(_USAGE_INSERT, [[*row.insert_args(), at] for row, at in rows])
        return len(rows)
    except _ROW_REJECTED:
        return await _insert_one_by_one(rows)


async def _insert_one_by_one(rows: list[tuple[UsageRow, datetime | None]]) -> int:
    """A refused batch, row by row; the rows added. Each row gets USAGE_INSERT_TIMEOUT_S of its own.

    One deadline for the whole batch cut each pass off at about the same
    row on a slow Postgres (200 round trips of 30 ms are 6 s), and the next
    pass started again at the top, re-paying for every row it had written:
    the outbox never drained. Raises _RowsCutShort when Postgres stops
    answering partway, so the next pass starts after the rows written.
    """
    added = 0
    for done, (row, at) in enumerate(rows):
        try:
            async with asyncio.timeout(USAGE_INSERT_TIMEOUT_S):
                added += await _insert_storable(row, at)
        except Exception as e:
            if not done:
                raise
            raise _RowsCutShort(done, added, e) from e
    return added


async def _log_usage(tenant_id: str, provider: str, model: str,
                     input_tokens: int, output_tokens: int,
                     cache_hit: bool = False, routing_decision: str = "",
                     trace_id: str = "", cost_usd: float | None = 0.0, *,
                     request_id: str | None = None, key_id: str | None = None,
                     requested_model: str | None = None, cache_read_tokens: int = 0,
                     cache_write_tokens: int = 0, finish_reason: str | None = None,
                     metadata: dict[str, str] | None = None, cost_status: str | None = None,
                     row_id: str | None = None, purpose: str = "tenant", part: int = 0,
                     cache_write_1h_tokens: int = 0, unit_prices: dict | None = None,
                     price_version: str | None = None, region: str | None = None,
                     charged_usd: float | None = None):
    """One usage_log row per billed call (a served request, an attempt that got no answer, a model's part).

    The billing and attribution record. `model` is the model that served the
    call, `requested_model` the one the caller named. cost_usd None = cost
    unknown (NULL); cost_status says how it was arrived at. row_id: the id
    the call's attempt line carries (app/gateway/attempt_journal.py), or a
    new one. Never raises, and never waits for Postgres: the row is fsynced
    to the outbox and written in a batch (UsageWriter), with the time it was
    made.
    """
    row = UsageRow(
        tenant_id=tenant_id, provider=provider, model=model, input_tokens=input_tokens,
        output_tokens=output_tokens, cost_usd=cost_usd, cache_hit=cache_hit, routing_decision=routing_decision,
        trace_id=trace_id, request_id=request_id, key_id=key_id, requested_model=requested_model,
        cache_read_tokens=cache_read_tokens, cache_write_tokens=cache_write_tokens, finish_reason=finish_reason,
        metadata=metadata or {}, cost_status=cost_status, purpose=purpose, part=part,
        cache_write_1h_tokens=cache_write_1h_tokens, unit_prices=unit_prices, price_version=price_version,
        region=region, charged_usd=charged_usd, **_given_row_id(row_id),
    )
    together = _kept_together.get()
    if together is not None:
        together.append(row)  # kept with the call's other rows, when _kept_in_one_write ends
        return
    await _record(row)


# The rows of one call, while _kept_in_one_write collects them.
_kept_together: ContextVar[list[UsageRow] | None] = ContextVar("usage_rows_kept_together", default=None)


@asynccontextmanager
async def _kept_in_one_write() -> AsyncIterator[None]:
    """The rows _log_usage makes in here are kept at the end, in one outbox write (_record)."""
    rows: list[UsageRow] = []
    token = _kept_together.set(rows)
    try:
        yield
    finally:
        _kept_together.reset(token)
        if rows:
            await _record(*rows)


# The rows being kept now (_record): a call cancelled meanwhile leaves its own to be kept without it.
_being_kept: set[asyncio.Task] = set()


async def _record(*rows: UsageRow) -> None:
    """Keep one call's `rows` (_keep), and return once they are safe.

    In a task of its own, so that a cancel landing while the disk syncs (a
    shutdown past its grace) loses neither the rows nor their way to
    Postgres when the disk refuses them. stop_usage_replay waits for it.
    """
    keeping = asyncio.get_running_loop().create_task(_keep(*rows))
    _being_kept.add(keeping)
    keeping.add_done_callback(_being_kept.discard)
    await asyncio.shield(keeping)


async def _rows_kept() -> None:
    """Until every row a cancelled call left to be kept is."""
    here = [task for task in _being_kept if task.get_loop() is asyncio.get_running_loop()]
    if here:
        await asyncio.wait(here)


async def _keep(*rows: UsageRow) -> None:
    """Keep one call's `rows` for the writer, on disk, in one write; rows the disk refuses go straight to Postgres.

    One write, so a crash keeps every row of the call or none, and the
    call's attempt, ended only after it, bills the call at its bound when
    none was kept. Ending the attempt with the first of several rows left a
    moment in which a crash lost the others.
    """
    global _lost_at
    made = datetime.now(timezone.utc).isoformat()
    try:
        await on_disk(_outbox.append_soon(
            [{"v": OUTBOX_LINE_VERSION, "row": row.to_outbox(), "created_at": made} for row in rows]))
    except OSError as disk_error:
        for row in rows:
            await _insert_now(row, disk_error)
    else:
        _lost_at = None
        _writer.notify(len(rows))
    # Only now: a crash from here on finds the rows, not an open attempt.
    for row in rows:
        _outbox.attempts.end(row.row_id)


async def _insert_now(row: UsageRow, disk_error: OSError) -> None:
    """The outbox could not keep `row`: write it at once, on the request's path, as before the outbox came first."""
    global _lost_at
    logger.error("The usage outbox %s could not keep the row for request %s (%s): writing it to Postgres "
                 "directly", _outbox.path, row.request_id, disk_error)
    try:
        async with asyncio.timeout(USAGE_INSERT_TIMEOUT_S):
            added = await _insert_storable(row)
    except BaseException as error:
        usage_rows_dropped_total.inc()
        _lost_at = time.monotonic()
        logger.error("Usage row for request %s LOST: the outbox %s could not keep it (%s) and Postgres did not "
                     "take it (%s). The row: %s", row.request_id, _outbox.path, disk_error, error, _values_of(row),
                     extra=_ONLY_RECORD)
        if not isinstance(error, Exception):
            raise
        return
    _lost_at = None
    usage_rows_written_total.inc(added)


def _drop(row: UsageRow, created_at: datetime | None, error: Exception) -> None:
    usage_rows_dropped_total.inc()
    logger.error("Usage row for request %s rejected by Postgres and dropped: %s. The row: %s", row.request_id, error,
                 _values_of(row, created_at), extra=_ONLY_RECORD)


# What a lost row's log line leaves out: what the caller worded, and what the bill does not need.
_NOT_LOGGED = {"metadata", "requested_model", "routing_decision", "trace_id", "finish_reason", "sanitized"}


def _values_of(row: UsageRow, created_at: datetime | None = None) -> str:
    """A lost row as its log line gives it, JSON by column: the only copy left, to insert it again from (RUN-R4-6)."""
    made = (created_at or datetime.now(timezone.utc)).isoformat()
    return json.dumps({"created_at": made, **{name: value for name, value in row.to_outbox().items()
                                              if name not in _NOT_LOGGED}})


def _kept_row(kept: dict) -> tuple[UsageRow, datetime]:
    """The row an outbox line holds, by field name or as an earlier build's INSERT values, and when it was made.

    Raises KeyError, TypeError or ValueError for a line that is not a row.
    """
    created_at = datetime.fromisoformat(kept["created_at"])
    if "args" in kept:
        return UsageRow.from_earlier_outbox(kept["args"], kept["created_at"]), created_at
    return UsageRow.from_outbox(kept["row"], kept.get("v")), created_at


async def _keep_for_newer_build(kept: dict, version: int) -> None:
    """A line of a format this build does not know: moved to that format's file, which the build that writes it drains.

    Dropped (with an error) only when the disk refuses it there too. A
    newer build writes its own file, so a line like this means a file was
    moved or joined by hand, or a build broke the one-file-per-format rule.
    """
    base = str(_outbox.path).removesuffix(USAGE_OUTBOX_FORMAT_SUFFIX)
    target = outbox_file(base, version)
    try:
        await on_disk(UsageOutbox(target).append_soon([kept]))
    except OSError as e:
        _drop_unreadable(kept, e)
        return
    logger.warning("An outbox line of format %d, newer than this build's %d, was moved to %s for the build that "
                   "reads it", version, OUTBOX_LINE_VERSION, target)


class UsageOutboxNotWritable(RuntimeError):
    """The usage outbox cannot keep a row, and auth_mode "keys" bills by those rows."""


def check_usage_outbox(auth_mode: str) -> None:
    """At the start: keys mode refuses to serve with an outbox this process cannot write; open mode warns (RUN5-1).

    With one, nothing showed until rows were lost: a call its process died
    during left no row, and with Postgres away no call did. Refused, not
    "not ready": on one host nobody asks for readiness, so calls would be
    served and not billed all the same, while a start that fails stops a
    roll-out with the old instances still up. A full disk is not refused:
    it passes by itself, Postgres takes the rows meanwhile, and its alert is
    OutboxDiskLow. Nor is a file an earlier process left that this one cannot
    read: no new row waits for it, and a restart must not turn one bad file
    into an outage. It is logged, and OutboxNotWritable pages. Blocking file
    writes: call it off the event loop.
    """
    try:
        _outbox.check_writable()
    except OSError as e:
        why = f"{type(e).__name__}: {e.strerror}"
        if e.errno in (errno.ENOSPC, errno.EDQUOT):
            logger.warning("The disk of the usage outbox %s is full (%s): until it has room, a call this process dies "
                           "during is not billed, and with Postgres away none is", _outbox.path, why)
            return
        message = (f"The usage outbox {_outbox.path} cannot be written or read ({e.filename or _outbox.path.parent}: {why}): "
                   "billed calls would be lost whenever Postgres is away or this process is killed. This process "
                   f"runs as user {os.getuid()}, group {os.getgid()}: give it the folder of "
                   "INFERROUTE_USAGE_OUTBOX_PATH and the files in it (OPERATIONS.md, \"Volumes\")")
        if auth_mode == "keys":
            raise UsageOutboxNotWritable(message) from e
        logger.warning(message)
        return
    for file, error in _outbox.unread().items():
        logger.error("%s, which an earlier process left, cannot be read (%s: %s): what is in it is not billed until this "
                     "process (user %d, group %d) can read it. New rows do not wait for it (OPERATIONS.md, "
                     "\"OutboxNotWritable\")", file, type(error).__name__, error.strerror, os.getuid(), os.getgid())


def usage_outbox_waiting() -> tuple[Path, Waiting]:
    """Where this build keeps usage rows, and how many wait there. Blocking file reads: call it off the event loop."""
    return _outbox.path, _outbox.waiting()


def usage_rows_stuck(waited_s: float) -> bool:
    """Whether Postgres is not taking usage rows: one has waited `waited_s`, or one was lost just now.

    Every row waits a moment for its batch, so that one waits says nothing.
    Blocking file reads: call it off the event loop.
    """
    if _lost_at is not None and time.monotonic() - _lost_at < LOST_COUNTS_FOR_S:
        return True
    oldest = _outbox.oldest_row_at()
    return oldest is not None and (datetime.now(timezone.utc) - oldest).total_seconds() >= waited_s


def _drop_unreadable(kept, error: Exception) -> None:
    """An outbox line that is not a usage row: kept, it would hold back every row after it.

    Logged whole (cut to 2,000 characters), so its row can still be put in by hand.
    """
    usage_rows_dropped_total.inc()
    try:
        line = json.dumps(kept)[:2000]
    except RecursionError:  # brackets the parser had stack for and the writer has not: no row was in there
        line = "(nested too deep to write out)"
    logger.error("An outbox line is not a usage row and was dropped (%s: %s): %s", type(error).__name__, error, line,
                 extra=_ONLY_RECORD)


class UsageWriter:
    """Moves rows from the outbox to usage_log in batches, off every request's path (PERF-03).

    Each pass starts once usage_batch_max_rows rows have come in, or
    usage_batch_max_wait_ms after the first, whichever comes first, and
    writes everything the outbox holds (every worker's rows: the replay lock
    lets one pass run at a time, across processes). While Postgres is away a
    pass leaves the rows where they are, and the writer tries again every
    usage_writer_retry_s, or sooner when a new row comes in (then after the
    batch window, so an outage costs at most a pass per window, and a pass
    that finds Postgres away reads one batch). A pass that finds another
    worker's pass holding the replay lock tries again after the batch
    window: that pass claimed the outbox before this worker's rows came in
    and will not write them, and nothing is down.
    """

    def __init__(self) -> None:
        self._task: asyncio.Task | None = None
        self._wake: asyncio.Event | None = None
        self._arrived = 0  # rows appended since the current pass began
        self._retrying = False  # waiting out usage_writer_retry_s: the last pass left rows

    def notify(self, rows: int = 1) -> None:
        """`rows` were appended."""
        self._arrived += rows
        if not self._running():
            self._start()
        elif self._wake is not None and (self._retrying or self._arrived >= settings.usage_batch_max_rows):
            self._wake.set()

    def kick(self) -> None:
        """Write what the outbox holds now (startup: what an earlier process left), unless a pass is under way.

        Then again until all of it is written: Postgres may be away now, and
        this instance may get no call that would start a pass (RUN-P6).
        """
        if not self._running() and (_outbox.pending() or _outbox_has_orphans()):
            self._start()

    async def stop(self) -> None:
        """For shutdown and tests: a pass cut off here keeps the rows it did not write for the next one."""
        task, self._task = self._task, None
        if task is not None and not task.done() and task.get_loop() is asyncio.get_running_loop():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    def _running(self) -> bool:
        task = self._task
        return task is not None and not task.done() and task.get_loop() is asyncio.get_running_loop()

    def _start(self) -> None:
        # Outside the request that started it, which it outlives: its lines carry no request's ids.
        self._task = start_outside_request(self._run())

    async def _run(self) -> None:
        self._wake = wake = asyncio.Event()
        wait_s = settings.usage_batch_max_wait_ms / 1000
        while True:
            if self._arrived < settings.usage_batch_max_rows:
                await _wait(wake, wait_s)
            wake.clear()
            self._arrived = 0
            result = await _replay_pass()
            if self._arrived:
                continue  # rows came in during the pass
            if not (_outbox.pending() or _outbox.has_dead_journals()):
                return
            if result.busy:
                continue  # another worker's pass is under way: look again after the batch window
            # Postgres is away, or another process's pass holds the outbox:
            # later, or once a row comes in (Postgres may be back), after
            # the batch window that follows.
            self._retrying = True
            try:
                await _wait(wake, settings.usage_writer_retry_s)
            finally:
                self._retrying = False
            wake.clear()


async def _wait(event: asyncio.Event, seconds: float) -> None:
    try:
        async with asyncio.timeout(seconds):
            await event.wait()
    except TimeoutError:
        pass


def _outbox_has_orphans() -> bool:
    """Whether an attempt journal lies beside this build's outbox or an older format's (a dead process's, maybe)."""
    return _outbox.has_journals()


_writer = UsageWriter()


def start_usage_replay() -> None:
    """Write the rows the outbox holds (an earlier process's, at startup) in the background: nobody waits on it."""
    _writer.kick()


async def stop_usage_replay() -> None:
    """For shutdown: one last bounded pass, so the rows of the last few hundred milliseconds reach usage_log.

    Whatever it does not write stays in the outbox for the next start.
    """
    await _writer.stop()
    try:
        async with asyncio.timeout(settings.usage_flush_timeout_s):
            await _rows_kept()
            await replay_usage_outbox()
    except TimeoutError:
        logger.warning("Usage rows still in the outbox %s at shutdown: written at the next start", _outbox.path)


async def flush_usage() -> int:
    """Write everything the outbox holds now, and wait for it (tests, and an operator's drain). Rows written."""
    await _writer.stop()
    return await replay_usage_outbox()


# One for the process: every ledger that is rebuilt waits for the same rows.
_waiting_rows = WaitingRows(lambda: _outbox.pending(), lambda: _replay_pass())


async def spent_on_record(scope: BudgetScope) -> int:
    """A scope's spend in usage_log, once the rows this instance's outbox holds are in it: what a lost ledger is rebuilt from.

    Every row waits in the outbox for a batch (UsageWriter), so just after a
    call was billed, or while Postgres refuses writes, usage_log alone is
    short of it, and a ledger Redis lost would be rebuilt below the tenant's
    cap. Raises when the rows cannot be written: the caller refuses the call,
    as it does when usage_log cannot be read. Another instance's rows of the
    last batch window are not seen here; the nightly reconcile adds them.
    """
    async with asyncio.timeout(REBUILD_QUERY_TIMEOUT_S):
        await _waiting_rows.written()
    return await spent_in_log(scope)


async def replay_usage_outbox() -> int:
    """One pass: every row the outbox holds, then the open attempts of dead processes. Rows written. Never raises."""
    return (await _replay_pass()).written


async def _replay_pass() -> ReplayResult:
    """replay_usage_outbox(), saying also whether the pass finished, or found another pass under way."""
    written = 0

    async def write_batch(lines: list[dict]) -> None:
        nonlocal written
        rows: list[tuple[UsageRow, datetime | None]] = []
        line_of: list[int] = []  # the index in `lines` of each row
        for index, kept in enumerate(lines):
            try:
                rows.append(_kept_row(kept))
                line_of.append(index)
            except LineFromNewerBuild as newer:
                await _keep_for_newer_build(kept, newer.version)
            except (KeyError, TypeError, ValueError) as e:
                _drop_unreadable(kept, e)
        try:
            added = await _insert_batch(rows)
        except _RowsCutShort as cut:
            written += cut.added
            _note_written(rows[:cut.done], cut.added)
            _note_spooled(rows[cut.done:], cut.error)
            raise BatchCutShort(line_of[cut.done]) from cut.error
        except Exception as e:
            _note_spooled(rows, e)
            raise
        written += added
        _note_written(rows, added)

    async def bill_interrupted(orphans: list[OrphanJournal]) -> int:
        nonlocal written
        added = await _bill_interrupted(orphans)
        written += added
        return added

    result = ReplayResult(0, False)
    try:
        result = await _outbox.replay_batches(write_batch, settings.usage_batch_max_rows,
                                              settle_orphans=bill_interrupted)
    except OSError as e:
        logger.warning("Usage outbox pass failed, retried later: %s", e)
    except Exception:  # a fault of ours: the rows are kept, and the writer must live to try again
        logger.exception("Usage outbox pass failed, retried later")
    await _publish_outbox_depth()
    return ReplayResult(written, result.finished, busy=result.busy)


def _note_spooled(rows: list[tuple[UsageRow, datetime | None]], error: Exception) -> None:
    new = [row for row, _ in rows if row.row_id not in _spooled]
    if not new:
        return
    _spooled.update(row.row_id for row in new)
    usage_rows_spooled_total.inc(len(new))
    logger.warning("Postgres did not take %d usage rows (%s): they wait in %s (requests %s) and are written when it "
                   "does", len(new), error, _outbox.path, ", ".join(str(row.request_id) for row in new[:5]))


def _note_written(rows: list[tuple[UsageRow, datetime | None]], added: int) -> None:
    usage_rows_written_total.inc(added)
    waited = [row for row, _ in rows if row.row_id in _spooled]
    if waited:
        _spooled.difference_update(row.row_id for row in waited)
        usage_rows_replayed_total.inc(len(waited))
        logger.info("Wrote %d usage rows kept while Postgres was away", len(waited))


async def _publish_outbox_depth() -> None:
    try:
        waiting = await asyncio.to_thread(_outbox.waiting)  # file reads: off the event loop
    except OSError:
        return
    usage_outbox_rows.set(waiting.rows)


def interrupted_row(attempt: dict) -> tuple[UsageRow, datetime]:
    """The usage row for a call whose process died while the provider had it: billed at its bound, unconfirmed.

    The provider may have run it and billed it, and no process lived to say
    what for: never free. Its row id is the one the call's own row would
    have had, so a call whose row did reach usage_log is not billed twice.
    """
    row = UsageRow(
        tenant_id=attempt["tenant_id"], provider=attempt["provider"],
        model=attempt.get("model") or attempt.get("requested_model") or "", input_tokens=0, output_tokens=0,
        cost_usd=attempt.get("bound_usd"), routing_decision="attempt:interrupted",
        trace_id=attempt.get("trace_id") or "", request_id=attempt.get("request_id"), key_id=attempt.get("key_id"),
        requested_model=attempt.get("requested_model"), metadata=attempt.get("metadata") or {},
        cost_status="unconfirmed", row_id=attempt["row_id"], price_version=PRICE_VERSION,
        charged_usd=attempt.get("held_usd"),  # a hold nobody settled is charged in full when it expires
    )
    return row, datetime.fromisoformat(attempt["created_at"])


async def _bill_interrupted(orphans: list[OrphanJournal]) -> int:
    """Bill every attempt the dead processes left open; each journal goes once its rows are in. Rows added.

    Postgres going away stops it: the journals stay, for the next pass, and
    an attempt billed already is refused then by its row id. A journal the
    disk cannot read, or that cannot be removed, stays too, and holds up none
    of the others.
    """
    added = 0
    for orphan in orphans:
        try:
            attempts = orphan.open_attempts()
        except OSError as e:
            logger.error("The attempt journal %s of a process that died cannot be read, tried again later: %s",
                         orphan.path, e)
            continue
        try:
            for attempt in attempts:
                added += await _bill_one_interrupted(attempt)
        except Exception as e:
            logger.warning("Billing the calls of a process that died (%s) stopped, retried later: %s",
                           orphan.path.name, e)
            break
        try:
            orphan.remove()
        except OSError as e:
            logger.error("The attempt journal %s is billed and cannot be removed: %s", orphan.path, e)
    return added


async def _bill_one_interrupted(attempt: dict) -> int:
    try:
        row, created_at = interrupted_row(attempt)
    except (KeyError, TypeError, ValueError) as e:
        logger.error("An attempt line is not an attempt and was dropped (%s: %s): %s",
                     type(e).__name__, e, json.dumps(attempt)[:2000])
        return 0
    async with asyncio.timeout(USAGE_INSERT_TIMEOUT_S):
        inserted = await _insert_storable(row, created_at)
    if inserted:  # 0: its own row was written before its process died (a lost end line)
        usage_rows_written_total.inc(inserted)
        usage_attempts_interrupted_total.inc()
        record_billed_usage(row.tenant_id, [PricedPart(row.model, InferRouteUsage(input_tokens=0, output_tokens=0),
                                                       row.cost_usd)])
        logger.warning("Billed request %s's call to %s at its bound ($%s, unconfirmed): its process died while "
                       "the provider had it", row.request_id, row.provider, row.cost_usd)
    return inserted
