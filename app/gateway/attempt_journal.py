"""Write-ahead lines for provider calls in flight, so that a process that dies mid-call still leaves a row (OP-06).

A usage row is made when a call ends. A process killed while the provider
has the call (SIGKILL at the end of a deployment's grace period, the OOM
killer, a crash) used to leave nothing: the provider billed it, the budget
hold expired and was charged, and usage_log, the bill, never heard of it.

So before each provider call the gateway appends an attempt line, fsynced,
to a journal of its own process: the row id the call's usage row will
carry, who pays, the model and the attempt's cost bound. When the call's
row is safe (in the outbox, or in usage_log), an end line follows; it needs
no fsync, because a lost end line costs nothing (below).

One journal per process, beside the outbox (`<outbox>.attempts.<pid>.<ns>`).
Its owner holds an flock on it for its whole life, and the kernel drops that
lock the moment the process dies, however it dies. So a journal whose lock
another process can take belongs to a dead process. The outbox replay
(app/gateway/routes.py) takes such a journal first, then writes every row
the outbox holds, and only then turns each attempt still open in it into an
`attempt:interrupted` row, billed at the attempt's bound and marked
`unconfirmed`. The dead process appended every row it made before it died,
so its rows are all written by then, and an attempt whose row is already
in usage_log is refused by its row id (idx_usage_log_row_id): a lost end
line, or a crash between a row and its end line, never bills twice.

A journal only ever appears under its name already locked: it is made
under a name the replay does not look at, locked, then renamed into place.
Once it passes COMPACT_AT_BYTES it is replaced the same way by one that
holds only the attempts still open, so a busy process's journal stays
small however long it lives, with calls always in flight. The next
compaction waits until the file has doubled again: with more open attempts
than COMPACT_AT_BYTES holds, a fixed threshold would rewrite the whole open
set at every call's end.
"""
import fcntl
import glob
import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import IO

logger = logging.getLogger("inferroute")

# A journal is rewritten to its open attempts once it is this big (and twice
# its size after the last rewrite): it would otherwise grow by two lines a
# call for as long as the process lives.
COMPACT_AT_BYTES = 256 * 1024


def journal_glob(outbox_path: Path) -> str:
    return f"{glob.escape(outbox_path.name)}.attempts.*"


class AttemptJournal:
    """This process's journal. Opened on the first attempt, locked for the life of the process."""

    def __init__(self, outbox_path: Path):
        self._outbox_path = outbox_path
        self._file: IO | None = None
        self._path: Path | None = None  # its name (the handle's own name is the staged one it was made under)
        self._pid: int | None = None
        self._open: dict[str, dict] = {}  # row_id -> its begin line's attempt, for compaction
        self._compact_at = COMPACT_AT_BYTES  # the size at which end() next rewrites the journal

    @property
    def path(self) -> Path | None:
        return self._path if self._file is not None else None

    def begin(self, attempt: dict) -> None:
        """Record `attempt` (JSON, with its "row_id") before its provider call. Raises OSError when the disk refuses."""
        handle = self._handle()
        handle.write(json.dumps({"begin": attempt}, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
        self._open[attempt["row_id"]] = attempt

    def end(self, row_id: str) -> None:
        """The attempt's row is safe, or it billed nothing. Not fsynced: losing this line bills nothing twice."""
        if row_id not in self._open:
            return
        del self._open[row_id]
        try:
            handle = self._handle()
            handle.write(json.dumps({"end": row_id}) + "\n")
            handle.flush()
            if handle.tell() >= self._compact_at:
                self._compact()
        except OSError as e:
            logger.warning("Could not close attempt %s in the attempt journal (harmless: its row is kept): %s",
                           row_id, e)

    def is_open(self, row_id: str) -> bool:
        return row_id in self._open

    def _handle(self) -> IO:
        if self._file is None or self._pid != os.getpid():  # a forked child starts its own journal
            self._outbox_path.parent.mkdir(parents=True, exist_ok=True)
            name = f"{self._outbox_path.name}.attempts.{os.getpid()}.{time.time_ns()}"
            self._path = self._outbox_path.with_name(name)
            self._file = _locked_in_place(self._path, [])  # held until this process exits
            self._pid, self._open, self._compact_at = os.getpid(), {}, COMPACT_AT_BYTES
        return self._file

    def _compact(self) -> None:
        """Replace the journal by one holding only the open attempts' begin lines, fsynced, still locked.

        The old file goes when its handle closes; a replay that opened it a
        moment before finds the name no longer names it (take_orphans).
        """
        assert self._file is not None and self._path is not None
        lines = [json.dumps({"begin": attempt}, separators=(",", ":")) for attempt in self._open.values()]
        old, self._file = self._file, _locked_in_place(self._path, lines)
        old.close()
        # Hysteresis: a rewrite costs the open set's size, so wait for at
        # least as many new bytes before the next one (amortised O(1) per
        # call), and the file stays within twice the open set.
        self._compact_at = max(COMPACT_AT_BYTES, 2 * self._file.tell())

    def close(self) -> None:
        """Release the journal (tests; a process that exits releases it anyway). Open attempts stay in it."""
        if self._file is not None:
            self._file.close()
            self._file = None


def _locked_in_place(path: Path, lines: list[str]) -> IO:
    """A file at `path` holding `lines`, fsynced, whose flock the caller holds from before the name exists.

    Made under a leading-dot name, which journal_glob does not match, then
    renamed into place: a replay can never find it unlocked and take a
    living process's journal for a dead one's.
    """
    staged = path.with_name(f".{path.name}.tmp")
    handle = open(staged, "w", encoding="utf-8")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)  # nobody else knows this name: never blocks
        handle.write("".join(line + "\n" for line in lines))
        handle.flush()
        os.fsync(handle.fileno())
        os.replace(staged, path)
    except BaseException:
        handle.close()
        staged.unlink(missing_ok=True)
        raise
    return handle


@dataclass
class OrphanJournal:
    """The journal of a process that died: locked by this one while its attempts are billed."""

    path: Path
    _lock: IO

    def open_attempts(self) -> list[dict]:
        """Every attempt it began and never ended, oldest first. A torn last line (the crash) is skipped."""
        attempts: dict[str, dict] = {}
        for line in self.path.read_text(encoding="utf-8").splitlines():
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(entry, dict) and isinstance(entry.get("begin"), dict) and "row_id" in entry["begin"]:
                attempts[entry["begin"]["row_id"]] = entry["begin"]
            elif isinstance(entry, dict) and "end" in entry:
                attempts.pop(entry["end"], None)
        return list(attempts.values())

    def remove(self) -> None:
        """Every open attempt has its row: the journal goes."""
        self.path.unlink(missing_ok=True)
        self.release()

    def release(self) -> None:
        """Not billed yet (Postgres went away): the next replay takes it again."""
        self._lock.close()


def take_orphans(outbox_path: Path, own: Path | None) -> list[OrphanJournal]:
    """The journals beside `outbox_path` whose process is gone, each locked by this process now."""
    orphans = []
    for path in sorted(outbox_path.parent.glob(journal_glob(outbox_path))):
        if own is not None and path == own:
            continue
        try:
            handle = open(path, "a", encoding="utf-8")
        except OSError:
            continue
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close()  # its process is alive (or another replay has it)
            continue
        if not _names(path, handle):
            handle.close()  # a living process compacted it under us: the file we locked is its old one
            continue
        orphans.append(OrphanJournal(path, handle))
    return orphans


def _names(path: Path, handle: IO) -> bool:
    """Whether `path` still names the file `handle` has open."""
    try:
        return os.stat(path).st_ino == os.fstat(handle.fileno()).st_ino
    except FileNotFoundError:
        return False
