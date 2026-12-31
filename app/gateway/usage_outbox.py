"""Usage rows on their way to usage_log, kept on local disk until Postgres has them.

usage_log is the billing and attribution record, so a row is never dropped
because the database is slow or down: every row is appended to a
JSON-lines file, fsynced, with the time it was made, before the reply goes
out (a thread writes the rows, one sync for all the calls that wait for one:
app/gateway/group_commit.py), and a writer moves the rows to usage_log in batches (replay_batches(),
app/gateway/routes.py UsageWriter). While Postgres is away they wait here.

Beside the outbox, each process keeps its attempt journal
(app/gateway/attempt_journal.py): a line for each provider call in flight.
A replay takes the journals of dead processes before it claims the outbox,
and once every row it claimed is written, hands their open attempts on to be
billed (settle_orphans), so a crash mid-call still leaves a row.

Several worker processes may share the file:

- An append holds an exclusive flock on the outbox while it writes, and
  fsyncs before it returns.
- One replay runs at a time across processes: it holds the replay lock (a
  file beside the outbox, flock with LOCK_NB, so nobody waits on it) for as
  long as it runs. It renames the outbox to a claim, so new appends start a
  fresh file, and writes the claims oldest first. An append that opened the
  outbox just before the rename sees that (the path no longer names its
  inode) and opens it again.
- A replay reads a claim a batch at a time, as far as it writes. One that
  stops (Postgres went away again, or shutdown) rewrites its claim to hold
  only the rows from the first one it did not write, and the next replay
  starts there; one that wrote nothing leaves the claim as it is. So while
  Postgres is away a pass costs one batch's read, however many rows wait.
  A process that dies mid-replay leaves its claim behind and its lock goes
  with it, so the next replay picks the claim up.
- The outbox is claimed only once no claim waits: while Postgres is away the
  rows gather in the one outbox file, not in a new claim each pass.
- A claim this process cannot read (another user's, a bad block) does not hold
  up the others: a pass goes past it, says so, and tries it again next time.
  unread() has it, for the alert. The calls dead processes left open wait for
  it, since it may hold the true row of one of them.
- `earlier`: outbox files an older build keeps, in a line format it can read
  and this build can too. Each replay drains them first, under their own
  replay locks, which the older build's replays take as well. A build whose
  lines an older one cannot read writes a file of its own (app/gateway/
  routes.py `_outbox`), so a rolling deploy that shares the directory never
  hands an old worker a line it would drop.

The outbox delivers at least once: a row whose INSERT was cut off (a crash,
or a shutdown while it was in flight) is handed to `write` again. Each row
carries its own row_id, fixed before its first INSERT, and usage_log skips
a row_id it has (app/gateway/usage_row.py), so the row is stored once. No
row is lost.
"""
import asyncio
import fcntl
import glob
import json
import logging
import os
import shutil
import tempfile
import threading
import time
from collections.abc import Awaitable, Callable, Iterable
from concurrent.futures import Future
from dataclasses import dataclass
from datetime import datetime
from io import FileIO
from pathlib import Path
from typing import IO, TypeVar

from app.core.open_files import out_of_files
from app.gateway.attempt_journal import (
    AttemptJournal,
    OrphanJournal,
    dead_journals,
    journal_glob,
    open_attempts,
    take_orphans,
)
from app.gateway.group_commit import GroupCommit, write_lines

logger = logging.getLogger("inferroute")

T = TypeVar("T")

# How long an append asks for the one file it needs when the process has none left, on the thread that writes the rows.
ONE_FILE_WAIT_S = 2.0
ONE_FILE_EVERY_S = 0.02


@dataclass(frozen=True)
class ReplayResult:
    written: int  # rows handed to the writer and taken by it
    finished: bool  # every claim this replay took is written (False: another replay runs, or Postgres stopped it)
    # Another replay held a replay lock, so this one skipped that file: not an outage, the rows wait only
    # for that pass to end. False when a write failed too: that outage decides when to try again.
    busy: bool = False


@dataclass(frozen=True)
class Waiting:
    rows: int
    oldest: datetime | None  # when the oldest of them was made


class BatchCutShort(Exception):
    """Raised by a `write_batch` that wrote the first `done` rows of its batch, then had to stop.

    The replay keeps only the rows from the first one not written, so the
    next pass starts there instead of at the top of the batch: a pass cut
    off at the same row each time would otherwise never get past it.
    """

    def __init__(self, done: int):
        super().__init__(f"the first {done} rows of the batch are written")
        self.done = done


def free_bytes(outbox_path: Path) -> int:
    """What may still be written to the volume of the outbox at `outbox_path`. Raises OSError when it cannot be asked."""
    return shutil.disk_usage(_folder_of(outbox_path)).free


def takes_rows(outbox_path: Path, min_free_bytes: int) -> bool:
    """Whether the volume has `min_free_bytes` left and lets this process write (a disk with errors turns read-only)."""
    try:
        return free_bytes(outbox_path) >= min_free_bytes and os.access(_folder_of(outbox_path), os.W_OK)
    except OSError:
        return False


def _folder_of(outbox_path: Path) -> Path:
    """The outbox's folder; it is made with the first row, so until then the nearest one above it."""
    return next(parent for parent in outbox_path.absolute().parents if parent.exists())


class UsageOutbox:

    def __init__(self, path: str | Path, *, earlier: Iterable[str | Path] = ()):
        self._path = Path(path)
        self.attempts = AttemptJournal(self._path)  # this process's write-ahead lines, beside the outbox
        # Older builds' outbox files (their lines readable here), drained before this one's.
        self._earlier = [UsageOutbox(older) for older in earlier]
        self._lines = _LineCounter()
        self._commits: GroupCommit[list[str]] = GroupCommit(self._append_groups, "usage-outbox")
        self._refused = False  # the disk refused the last append
        # The file of the last append, still open: for a row that comes when no other file can be opened (RUN6-1).
        self._kept: FileIO | None = None
        self._appending = threading.Lock()  # over it: a scrape appends too (check_writable)
        self._passed_over: dict[Path, OSError] = {}  # what a pass could not work through, and why

    @property
    def path(self) -> Path:
        return self._path

    def paths(self) -> list[Path]:
        """This outbox's file and every earlier build's, oldest format first."""
        return [path for older in self._earlier for path in older.paths()] + [self._path]

    def check_writable(self) -> None:
        """Raises OSError unless a row can be kept here and a pass can find it.

        Writes and syncs a small file in the folder, then removes it (a full
        disk still makes an empty one), and appends no rows to the outbox,
        which may be another user's, or a link to nowhere. What else an
        earlier process left stops no new row: unread(). Blocking: call it
        off the event loop.
        """
        folder = self._path.parent
        folder.mkdir(parents=True, exist_ok=True)
        # Its leading dot keeps it out of what a replay looks for.
        with tempfile.NamedTemporaryFile(dir=folder, prefix=f".{self._path.name}.check.") as file:
            file.write(b"written at the start, to see that it can be\n")
            file.flush()
            os.fsync(file.fileno())
        self._append_lines([])
        self._open_what_is_there()

    def writable(self) -> bool:
        """Whether a row can be kept here now and every one left here can be read, for a scrape. It writes nothing.

        Unless the disk refused the last append, which the rights may not
        show (a quota, a bad block): then check_writable() says whether it
        still does, so that this turns true again without a call.
        """
        try:
            self._follow()  # another process's pass
            if self._refused:
                self.check_writable()
            self._open_what_is_there()
            return os.access(_folder_of(self._path), os.W_OK) and not self.unread()
        except OSError as e:
            return not self._refused and out_of_files(e)  # rows are kept all the same: _to_append()

    def _open_what_is_there(self) -> None:
        """Open the outbox file and its replay lock, and list their folder, as a pass does. Raises OSError if one refuses."""
        for ask in (lambda: os.close(os.open(self._path, os.O_RDWR | os.O_APPEND)),
                    lambda: os.close(os.open(_lock_of(self._path), os.O_WRONLY)),
                    lambda: os.listdir(self._path.parent)):
            try:
                ask()
            except FileNotFoundError:  # not made yet, or moved by a replay just now
                pass

    def unread(self) -> dict[Path, OSError]:
        """The files earlier processes left that this one cannot read, each with why: what is in them is not billed.

        Claims, attempt journals, and an earlier build's outbox when rows
        wait in it. Of a claim it reads one byte; a bad block further on
        shows once a pass has met it. Blocking file reads: call it off the
        event loop.
        """
        claims = self._claims()
        met = self._passed_over.copy()  # a pass may be under way
        found = {claim: met[claim] for claim in claims if claim in met}
        journals = self._path.parent.glob(journal_glob(self._path))
        for path, size in (*((claim, 1) for claim in claims), *((journal, -1) for journal in journals)):
            try:
                with open(path, "rb") as f:
                    f.read(size)
            except OSError as e:
                if os.path.lexists(path) and not out_of_files(e):  # else a pass wrote and removed it since it was listed
                    found[path] = e
        for older in self._earlier:
            if older.pending() or older.has_journals():
                try:
                    older._open_what_is_there()
                except OSError as e:
                    found[older.path] = e
                found |= older.unread()
        return found

    def has_journals(self) -> bool:
        """Whether an attempt journal lies beside this file or an earlier one (a living process's, or a dead one's)."""
        return any(any(path.parent.glob(journal_glob(path))) for path in self.paths() if path.parent.exists())

    def has_dead_journals(self) -> bool:
        """Whether a process that is gone left a journal here, or beside an earlier build's file, not billed yet."""
        return any(dead_journals(path) for path in self.paths() if path.parent.exists())

    def pending(self) -> bool:
        """Whether any row waits: in the outbox, in a claim no replay has finished, or in an earlier build's file."""
        return _has_rows(self._path) or bool(self._claims()) or any(older.pending() for older in self._earlier)

    def waiting(self) -> Waiting:
        """How many rows wait, and when the oldest was made: what the depth metrics show.

        A call that a dead process left open is one: its row is made, and
        written, only once Postgres answers (RUN-P6).

        Reads only what was appended since the last call (a file it has
        counted is counted again only when it was replaced), so it stays
        cheap while an outage's rows pile up. Blocking file reads: call it off
        the event loop.
        """
        files = [*self._claims(), self._path]
        interrupted = self._interrupted()
        made = [when for when in (*map(_first_made_at, files), *map(_made_at, interrupted)) if when is not None]
        rows = self._lines.count(files) + len(interrupted)
        for older in self._earlier:
            theirs = older.waiting()
            rows += theirs.rows
            made += [theirs.oldest] if theirs.oldest is not None else []
        return Waiting(rows, min(made, default=None))

    def oldest_row_at(self) -> datetime | None:
        """When the oldest row that waits was made (None: none waits).

        Reads one line of each file, and the journals of dead processes.
        """
        made = [_first_made_at(path) for path in (*self._claims(), self._path)]
        made += map(_made_at, self._interrupted())
        made += [older.oldest_row_at() for older in self._earlier]
        return min((when for when in made if when is not None), default=None)

    def pending_bytes(self) -> int:
        """The size on disk of every row that waits: 0 when none does.

        The outbox, unfinished claims, the journals dead processes left calls
        open in, and earlier builds' files.
        """
        total = sum(older.pending_bytes() for older in self._earlier)
        for path in (self._path, *self._claims(), *(path for path, _ in self._interrupted_in())):
            try:
                total += path.stat().st_size
            except FileNotFoundError:  # written and removed by a replay since it was listed
                pass
        return total

    def _interrupted_in(self) -> list[tuple[Path, list[dict]]]:
        """The journals of dead processes beside this file, each with the attempts left open in it (never none).

        One that cannot be read is left out: a bad file must not fail the
        whole /metrics scrape, or a pass. The replay, which tries it again
        until it goes, logs it each time.
        """
        found = []
        for path in dead_journals(self._path) if self._path.parent.exists() else ():
            try:
                attempts = open_attempts(path)
            except OSError:  # billed and removed by a replay since it was listed, or the disk cannot read it
                continue
            if attempts:
                found.append((path, attempts))
        return found

    def _interrupted(self) -> list[dict]:
        return [attempt for _, attempts in self._interrupted_in() for attempt in attempts]

    def append_soon(self, rows: list[dict]) -> "Future[None]":
        """Keep `rows` (JSON-serialisable) until a replay writes them: the future is done once they are on disk.

        Await it with group_commit.on_disk(); it raises OSError when the disk
        refuses. They go in one write: a crash keeps all of them or none (a
        torn last line is dropped).
        """
        return self._commits.submit([json.dumps(row, separators=(",", ":")) for row in rows])

    def append(self, row: dict) -> None:
        """append_soon() of one row, waited for here: for a caller with no event loop to hold up."""
        self.append_soon([row]).result()

    async def replay(self, write: Callable[[dict], Awaitable[None]]) -> int:
        """Hand every kept row to `write`, one at a time, oldest first; returns how many it took.

        As replay_batches(), one row to a batch.
        """
        async def write_one(rows: list[dict]) -> None:
            for row in rows:
                await write(row)

        return (await self.replay_batches(write_one, 1)).written

    async def replay_batches(self, write_batch: Callable[[list[dict]], Awaitable[None]], batch_rows: int, *,
                             settle_orphans: Callable[[list[OrphanJournal]], Awaitable[int]] | None = None,
                             ) -> ReplayResult:
        """Hand every kept row to `write_batch`, oldest first, up to `batch_rows` at a time.

        `write_batch` raising means "not now" (Postgres is away): that batch
        and every row after it stay for the next replay. A row Postgres
        rejects for good is for `write_batch` to drop, not raise, or it would
        hold the rest back; one that wrote part of its batch before it had to
        stop raises BatchCutShort, and only the rest is kept. A line that is
        not JSON (torn by a crash mid-append) is dropped with an error. The
        earlier builds' files go first (their rows are older). Returns at
        once, with nothing written from this file, while another replay runs.

        settle_orphans: given the attempt journals of dead processes, taken
        (locked) before the outbox is claimed, once every claim is written:
        so each dead process's rows are in usage_log before its open
        attempts are billed. It returns the rows it wrote.
        """
        written, finished, busy, stopped = 0, True, False, False  # stopped: a write failed (Postgres is away)
        # Most passes: nothing there, not even a lock taken.
        for older in (o for o in self._earlier if o.pending() or (settle_orphans is not None and o.has_journals())):
            # Their dead processes' open attempts too: a build of an older
            # format may have died mid-call, and none of its kind may be left.
            try:
                theirs = await older.replay_batches(write_batch, batch_rows, settle_orphans=settle_orphans)
            except OSError as e:
                self._pass_over(older.path, e)
                theirs = ReplayResult(0, False)
            else:
                self._passed_over.pop(older.path, None)
            written, finished, busy = written + theirs.written, finished and theirs.finished, busy or theirs.busy
            stopped = stopped or not (theirs.finished or theirs.busy)
        lock = self._replay_lock()
        if lock is None:
            return ReplayResult(written, False, busy=not stopped)
        orphans: list[OrphanJournal] = []
        try:
            os.listdir(self._path.parent)  # raises where _claims() finds nothing: a claim made there would never be written
            if settle_orphans is not None:
                orphans = take_orphans(self._path, self.attempts.path)
            taken, mine_finished = await self._write_claims(write_batch, batch_rows)
            written += taken
            # Only once this file's rows are all in: a dead process's rows are here, not in an earlier build's file.
            if mine_finished and orphans and settle_orphans is not None:
                written += await settle_orphans(orphans)
            return ReplayResult(written, finished and mine_finished, busy=busy and mine_finished and not stopped)
        finally:
            for orphan in orphans:
                orphan.release()  # a removed one is released already; closing twice is harmless
            lock.close()  # closing the file releases its flock

    async def _write_claims(self, write_batch: Callable[[list[dict]], Awaitable[None]],
                            batch_rows: int) -> tuple[int, bool]:
        """The claims an earlier pass left, oldest first, then the outbox, claimed once none waits.

        The outbox is claimed once a pass at most: rows appended while it is
        written are the next pass's. A claim this process cannot read is
        passed over: it would hold up every tenant's rows for as long as
        nobody mends it. Returns (rows written, whether every claim is done).
        """
        written, claimed = 0, False
        passed_over: set[Path] = set()  # in this pass
        while True:
            claims = [claim for claim in self._claims() if claim not in passed_over]
            if not claims:
                if claimed or not await _in_thread(self._claim):  # it waits for the lock an append syncs under
                    break
                claimed = True
            for claim in claims:
                try:
                    taken, finished = await self._replay_claim(claim, write_batch, batch_rows)
                except OSError as e:
                    self._pass_over(claim, e)
                    passed_over.add(claim)
                    continue
                self._passed_over.pop(claim, None)
                written += taken
                if not finished:
                    return written, False
        return written, not passed_over

    def _pass_over(self, file: Path, error: OSError) -> None:
        """Note, and log the first time, that a pass goes on without `file`."""
        if out_of_files(error):  # nothing is wrong with this one: the next pass reads it
            return
        if file not in self._passed_over:
            logger.error("The usage outbox file %s was passed over: its rows are not billed until this process (user "
                         "%d, group %d) can read and remove it. The others are written, and each pass tries it "
                         "again: %s", file, os.getuid(), os.getgid(), error)
        self._passed_over[file] = error

    async def _replay_claim(self, claim: Path, write_batch: Callable[[list[dict]], Awaitable[None]],
                            batch_rows: int) -> tuple[int, bool]:
        """Write one claim's rows, reading a batch at a time. Returns (rows written, whether the claim is done)."""
        written = 0
        # A batch at a time, on the event loop: a pass reads only as far as it writes.
        with open(claim, "rb") as f:  # noqa: ASYNC230 - a batch's lines, from a local file
            while True:
                batch_at = f.tell()
                batch, starts, lines_read = _next_batch(f, claim, batch_rows)
                if not lines_read:
                    break
                try:
                    await write_batch(batch)
                except BatchCutShort as cut:
                    # The rows before the one it stopped at are in: keep the rest.
                    await _in_thread(_keep_from, claim, starts[cut.done] if cut.done < len(starts) else f.tell())
                    logger.warning("Usage outbox replay stopped after %d rows of a batch, the rest kept for "
                                   "later: %s", cut.done, cut.__cause__)
                    return written + cut.done, False
                except BaseException as e:
                    # This batch was not written, or its INSERT was cut off:
                    # keep it (at least once) with every row after it.
                    await _in_thread(_keep_from, claim, batch_at)
                    if not isinstance(e, Exception):
                        raise  # cancelled (shutdown): the rest waits in the claim
                    logger.warning("Usage outbox replay stopped, the rows of %s from this batch on kept for "
                                   "later: %s", claim.name, e)
                    return written, False
                written += len(batch)
        claim.unlink(missing_ok=True)
        return written, True

    def _append_groups(self, groups: list[list[str]]) -> None:
        try:
            self._append_lines([line for lines in groups for line in lines])
        except OSError:
            self._refused = True
            raise
        self._refused = False

    def _append_lines(self, lines: list[str]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._appending:
            while True:
                f = self._to_append()
                fcntl.flock(f, fcntl.LOCK_EX)
                try:
                    if not self._names(f):
                        continue  # renamed by a replay while we waited: open the new file
                    write_lines(f, lines, sync=True)
                    return
                finally:
                    fcntl.flock(f, fcntl.LOCK_UN)

    def _to_append(self) -> FileIO:
        """The outbox, opened to append to. With no file left to open, the one of the last append.

        A pass may have renamed that one since. Then it is closed, which
        frees its place for the new outbox, though a connection may take the
        place first: so this asks for ONE_FILE_WAIT_S. The row's other way
        out, Postgres, may need a connection, which is a file as well.
        """
        until = time.monotonic() + ONE_FILE_WAIT_S
        while True:
            try:
                f = open(self._path, "ab", buffering=0)
            except OSError as e:
                if not out_of_files(e):
                    raise
                if self._kept is not None and self._names(self._kept):
                    return self._kept
                self._keep(None)
                if time.monotonic() > until:
                    raise
                time.sleep(ONE_FILE_EVERY_S)
            else:
                self._keep(f)
                return f

    def _keep(self, file: FileIO | None) -> None:
        before, self._kept = self._kept, file
        if before is not None:
            before.close()

    def _follow(self) -> None:
        """Once a pass has renamed the kept file: open the new outbox in its place, before a call needs it.

        And let go of the old one: the pass removes it, but an open file
        keeps its room on the disk.
        """
        if not self._appending.acquire(blocking=False):
            return  # an append is under way, on a slow disk perhaps, and opens the new one itself
        try:
            if self._kept is not None and not self._names(self._kept):
                self._to_append()
        finally:
            self._appending.release()

    def close(self) -> None:
        """Let go of the outbox and the journal (tests; a process that exits does so anyway)."""
        with self._appending:
            self._keep(None)
        self.attempts.close()

    def _replay_lock(self) -> IO | None:
        """The replay lock, held; None while another replay, in this process or another, holds it."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        lock = open(_lock_of(self._path), "a")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock.close()
            return None
        return lock

    def _claim(self) -> bool:
        """Move the outbox aside, under its lock, to a claim: appends from here on start a new file. Whether it did."""
        if not _has_rows(self._path):
            return False
        claim = self._path.with_name(f"{self._path.name}.replaying.{time.time_ns():020d}")
        with open(self._path, "a", encoding="utf-8") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                if not self._names(f):
                    return False  # another process's replay moved it first
                os.rename(self._path, claim)
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)
        try:
            self._follow()  # not under the flock: an append takes the two in the other order
        except OSError:
            pass  # the next row's append says so
        return True

    def _claims(self) -> list[Path]:
        """Claims not yet written, oldest first: their names sort by the time they were made."""
        return sorted(self._path.parent.glob(f"{glob.escape(self._path.name)}.replaying.*"))

    def _names(self, f) -> bool:
        """Whether the path still names the file `f` has open."""
        try:
            return os.stat(self._path).st_ino == os.fstat(f.fileno()).st_ino
        except FileNotFoundError:
            return False


def _lock_of(outbox_path: Path) -> Path:
    return outbox_path.with_name(f"{outbox_path.name}.replay.lock")


async def _in_thread(work: Callable[..., T], *args) -> T:
    """`work(*args)` on a thread, off the event loop, and over when this returns, even when this is cancelled.

    A pass holds the replay lock while it works on the claims: a cancelled
    one must not let go of it with a thread still at work on them.
    """
    running = asyncio.ensure_future(asyncio.to_thread(work, *args))
    cancelled: asyncio.CancelledError | None = None
    while not running.done():
        try:
            await asyncio.shield(running)
        except asyncio.CancelledError as e:
            cancelled = e
    if cancelled is not None:
        raise cancelled
    return running.result()


class _LineCounter:
    """Counts the lines of files that only grow, or are replaced whole, reading each byte once.

    The outbox only grows until it is claimed; a claim only shrinks by being
    replaced (_keep_from). So a file counted before, if it is still the same
    file (inode, and the same first bytes, since an inode can be reused), is
    read on from where the last count stopped. A pass during a long outage
    reads the rows that came in since the last one, not the hour that waits.
    """

    # Enough for the first row's request id, which no other file starts with, after a tenant, a model and a routing
    # decision as long as they may be.
    _HEAD_BYTES = 1024

    def __init__(self) -> None:
        self._seen: dict[Path, tuple[int, bytes, int, int]] = {}  # path -> (inode, head, bytes counted, lines)

    def count(self, paths: list[Path]) -> int:
        seen: dict[Path, tuple[int, bytes, int, int]] = {}
        for path in paths:
            try:
                seen[path] = self._count_one(path)
            except OSError:  # gone since, or not readable (UsageOutbox.unread)
                continue
        self._seen = seen  # files gone since are forgotten
        return sum(lines for *_, lines in seen.values())

    def _count_one(self, path: Path) -> tuple[int, bytes, int, int]:
        with open(path, "rb") as f:
            inode, head = os.fstat(f.fileno()).st_ino, f.read(self._HEAD_BYTES)
            known_inode, known_head, counted, lines = self._seen.get(path, (-1, b"", 0, 0))
            if (inode, head[:len(known_head)]) != (known_inode, known_head) or len(head) < len(known_head):
                counted, lines = 0, 0  # a different file under this name
            if os.fstat(f.fileno()).st_size < counted:
                counted, lines = 0, 0  # a write the disk refused was cut back (group_commit.write_lines)
            f.seek(counted)
            for chunk in iter(lambda: f.read(1 << 20), b""):
                lines += chunk.count(b"\n")
                counted += len(chunk)
        return inode, head, counted, lines


def _next_batch(f: IO[bytes], claim: Path, size: int) -> tuple[list[dict], list[int], int]:
    """The next `size` rows of `f`: (rows, the offset each starts at, lines read). 0 lines read: the end.

    A line that is not JSON (torn by a crash mid-append) is dropped with an error.
    """
    rows: list[dict] = []
    starts: list[int] = []
    lines_read = 0
    while lines_read < size:
        start = f.tell()
        line = f.readline()
        if not line:
            break
        if not line.strip():
            continue
        lines_read += 1
        try:
            rows.append(json.loads(line))
        except (ValueError, RecursionError):  # not JSON, not UTF-8, or brackets past the parser's stack
            logger.error("Dropped an unreadable line from the usage outbox %s", claim)
            continue
        starts.append(start)
    return rows, starts, lines_read


def _first_made_at(path: Path) -> datetime | None:
    """When the first row in `path` was made (its "created_at"), or None: no file, no rows, or not readable."""
    try:
        with open(path, encoding="utf-8") as f:
            first = f.readline()
        return _made_at(json.loads(first)) if first.strip() else None
    except (OSError, ValueError, RecursionError):
        return None


def _made_at(kept: dict) -> datetime | None:
    """When a kept row, or an attempt, was made (its "created_at"); None when it does not say, time zone and all."""
    try:
        made = datetime.fromisoformat(kept["created_at"])
    except (ValueError, KeyError, TypeError):
        return None
    return made if made.tzinfo is not None else None  # one without a zone cannot be compared with the others


def _has_rows(path: Path) -> bool:
    try:
        return path.stat().st_size > 0
    except FileNotFoundError:
        return False
    except OSError:
        return True  # nobody can tell: the writer looks again, as with Postgres away


def _keep_from(claim: Path, offset: int) -> None:
    """Rewrite `claim` to hold only its bytes from `offset` on, atomically; nothing to do at 0.

    If the disk refuses, the claim stays whole, so the rows already written
    go in again next time: duplicated, never lost.
    """
    if offset <= 0:
        return  # nothing written: rewriting it would cost a copy of every row that waits, each pass
    staged = claim.with_name(f".{claim.name}.tmp")  # a leading dot keeps it out of _claims()
    try:
        with open(claim, "rb") as source, open(staged, "wb") as f:
            source.seek(offset)
            shutil.copyfileobj(source, f, 1 << 20)
            f.flush()
            os.fsync(f.fileno())
        os.replace(staged, claim)
    except OSError as e:
        logger.error("Could not trim the usage outbox claim %s, its written rows will be written again: %s",
                     claim, e)
