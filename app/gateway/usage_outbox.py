"""Usage rows Postgres could not take, kept on local disk until it can.

usage_log is the billing and attribution record, so a row is never dropped
because the database is down: it is appended to a JSON-lines file, with the
time it was made, and written later by replay(), which runs after the next
row that does reach Postgres, and at startup.

Several worker processes may share the file:

- An append holds an exclusive flock on the outbox while it writes, and
  fsyncs before it returns.
- One replay runs at a time across processes: it holds the replay lock (a
  file beside the outbox, flock with LOCK_NB, so nobody waits on it) for as
  long as it runs. It renames the outbox to a claim, so new appends start a
  fresh file, and writes the claims oldest first. An append that opened the
  outbox just before the rename sees that (the path no longer names its
  inode) and opens it again.
- A replay that stops (Postgres went away again, or shutdown) rewrites its
  claim to hold only the rows it did not write, and the next replay starts
  there. A process that dies mid-replay leaves its claim behind and its lock
  goes with it, so the next replay picks the claim up.

The outbox delivers at least once: a row whose INSERT was cut off (a crash,
or a shutdown while it was in flight) is handed to `write` again. Each row
carries its own row_id, fixed before its first INSERT, and usage_log skips
a row_id it has (app/gateway/usage_row.py), so the row is stored once. No
row is lost.
"""
import fcntl
import glob
import json
import logging
import os
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import IO

logger = logging.getLogger("inferroute")


class UsageOutbox:

    def __init__(self, path: str | Path):
        self._path = Path(path)

    @property
    def path(self) -> Path:
        return self._path

    def pending(self) -> bool:
        """Whether any row waits: in the outbox, or in a claim no replay has finished."""
        return _has_rows(self._path) or bool(self._claims())

    def pending_bytes(self) -> int:
        """The size on disk of every row that waits (the outbox and unfinished claims): 0 when none does."""
        total = 0
        for path in (self._path, *self._claims()):
            try:
                total += path.stat().st_size
            except FileNotFoundError:  # written and removed by a replay since it was listed
                pass
        return total

    def append(self, row: dict) -> None:
        """Keep `row` (JSON-serialisable) until replay() writes it. Raises OSError when the disk refuses."""
        self._append_lines([json.dumps(row, separators=(",", ":"))])

    async def replay(self, write: Callable[[dict], Awaitable[None]]) -> int:
        """Hand every kept row to `write`, oldest first; returns how many it took.

        `write` raising means "not now" (Postgres is away): that row and every
        one after it stay for the next replay. A row Postgres rejects for good
        is for `write` to drop, not raise, or it would hold the rest back. A
        line that is not JSON (torn by a crash mid-append) is dropped with an
        error. Returns 0 at once while another replay runs.
        """
        lock = self._replay_lock()
        if lock is None:
            return 0
        try:
            self._claim()
            written = 0
            for claim in self._claims():
                taken, finished = await self._replay_claim(claim, write)
                written += taken
                if not finished:
                    break
            return written
        finally:
            lock.close()  # closing the file releases its flock

    async def _replay_claim(self, claim: Path, write: Callable[[dict], Awaitable[None]]) -> tuple[int, bool]:
        """Write one claim's rows. Returns (rows written, whether the claim is done)."""
        lines = [line for line in claim.read_text(encoding="utf-8").splitlines() if line.strip()]
        written = 0
        for index, line in enumerate(lines):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                logger.error("Dropped an unreadable line from the usage outbox %s", claim)
                continue
            try:
                await write(row)
            except BaseException as e:
                # This row was not written, or its INSERT was cut off: keep it
                # (at least once) with every row after it.
                _keep_only(claim, lines[index:])
                if not isinstance(e, Exception):
                    raise  # cancelled (shutdown): the rest waits in the claim
                logger.warning("Usage outbox replay stopped, %d rows kept for later: %s", len(lines) - index, e)
                return written, False
            written += 1
        claim.unlink(missing_ok=True)
        return written, True

    def _append_lines(self, lines: list[str]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        while True:
            with open(self._path, "a", encoding="utf-8") as f:
                fcntl.flock(f, fcntl.LOCK_EX)
                try:
                    if not self._names(f):
                        continue  # renamed by a replay while we waited: open the new file
                    f.write("".join(line + "\n" for line in lines))
                    f.flush()
                    os.fsync(f.fileno())
                    return
                finally:
                    fcntl.flock(f, fcntl.LOCK_UN)

    def _replay_lock(self) -> IO | None:
        """The replay lock, held; None while another replay, in this process or another, holds it."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        lock = open(self._path.with_name(f"{self._path.name}.replay.lock"), "a")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock.close()
            return None
        return lock

    def _claim(self) -> None:
        """Move the outbox aside, under its lock, to a claim: appends from here on start a new file."""
        if not _has_rows(self._path):
            return
        claim = self._path.with_name(f"{self._path.name}.replaying.{time.time_ns():020d}")
        with open(self._path, "a", encoding="utf-8") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                if self._names(f):
                    os.rename(self._path, claim)
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)

    def _claims(self) -> list[Path]:
        """Claims not yet written, oldest first: their names sort by the time they were made."""
        return sorted(self._path.parent.glob(f"{glob.escape(self._path.name)}.replaying.*"))

    def _names(self, f) -> bool:
        """Whether the path still names the file `f` has open."""
        try:
            return os.stat(self._path).st_ino == os.fstat(f.fileno()).st_ino
        except FileNotFoundError:
            return False


def _has_rows(path: Path) -> bool:
    try:
        return path.stat().st_size > 0
    except FileNotFoundError:
        return False


def _keep_only(claim: Path, lines: list[str]) -> None:
    """Rewrite `claim` to hold only `lines`, atomically.

    If the disk refuses, the claim stays whole, so the rows already written
    go in again next time: duplicated, never lost.
    """
    staged = claim.with_name(f".{claim.name}.tmp")  # a leading dot keeps it out of _claims()
    try:
        with open(staged, "w", encoding="utf-8") as f:
            f.write("".join(line + "\n" for line in lines))
            f.flush()
            os.fsync(f.fileno())
        os.replace(staged, claim)
    except OSError as e:
        logger.error("Could not trim the usage outbox claim %s, its written rows will be written again: %s",
                     claim, e)
