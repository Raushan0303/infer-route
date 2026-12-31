"""Write-ahead lines for provider calls in flight, so that a process that dies mid-call still leaves a row (OP-06).

A usage row is made when a call ends. A process killed while the provider
has the call (SIGKILL at the end of a deployment's grace period, the OOM
killer, a crash) used to leave nothing: the provider billed it, the budget
hold expired and was charged, and usage_log, the bill, never heard of it.

So before each provider call the gateway appends an attempt line, fsynced,
to a journal of its own process: the row id the call's usage row will
carry, who pays, the model and the attempt's cost bound. When the call's
row is safe (in the outbox, or in usage_log), an end line follows; it needs
no fsync, because a lost end line costs nothing (below). A thread of the
journal's own writes the lines, one sync for all the calls that wait for one
(app/gateway/group_commit.py), so the disk never holds the event loop.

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
from concurrent.futures import Future
from dataclasses import dataclass
from io import FileIO
from pathlib import Path
from typing import IO

from app.gateway.group_commit import GroupCommit, write_lines

logger = logging.getLogger("inferroute")

# A journal is rewritten to its open attempts once it is this big (and twice
# its size after the last rewrite): it would otherwise grow by two lines a
# call for as long as the process lives.
COMPACT_AT_BYTES = 256 * 1024


def journal_glob(outbox_path: Path) -> str:
    return f"{glob.escape(outbox_path.name)}.attempts.*"


@dataclass(frozen=True)
class _Begin:
    attempt: dict

    @property
    def line(self) -> str:
        return json.dumps({"begin": self.attempt}, separators=(",", ":"))


@dataclass(frozen=True)
class _End:
    row_id: str

    @property
    def line(self) -> str:
        return json.dumps({"end": self.row_id})


class AttemptJournal:
    """This process's journal. Opened on the first attempt, locked for the life of the process.

    begin_soon(), end() and is_open() are for the event loop and never wait
    for the disk. Everything under "the writer thread" runs there alone
    (GroupCommit), so the file and what it holds need no lock.
    """

    def __init__(self, outbox_path: Path):
        self._outbox_path = outbox_path
        self._commits: GroupCommit[_Begin | _End] = GroupCommit(self._write, "attempt-journal")
        self._open: set[str] = set()  # begun and not ended, as the callers see it
        self._open_pid = os.getpid()
        self._file: FileIO | None = None
        self._path: Path | None = None  # its name (the handle's own name is the staged one it was made under)
        self._pid: int | None = None
        self._in_file: dict[str, dict] = {}  # row_id -> the attempt of each begin line with no end line yet
        self._compact_at = COMPACT_AT_BYTES  # the size at which an end line next rewrites the journal

    @property
    def path(self) -> Path | None:
        return self._path if self._file is not None else None

    def begin_soon(self, attempt: dict) -> "Future[None]":
        """Record `attempt` (JSON, with its "row_id"); its provider call waits for the future (group_commit.on_disk).

        The future raises OSError when the disk refuses. A caller that gives
        up waiting makes no call, and ends the attempt.
        """
        if self._open_pid != os.getpid():  # a forked child has none of its parent's calls
            self._open, self._open_pid = set(), os.getpid()
        self._open.add(attempt["row_id"])
        return self._commits.submit(_Begin(attempt))

    def begin(self, attempt: dict) -> None:
        """begin_soon(), waited for here: for a caller with no event loop to hold up."""
        self.begin_soon(attempt).result()

    def end(self, row_id: str) -> None:
        """The attempt's row is safe, or it billed nothing. Not waited for: losing this line bills nothing twice."""
        if row_id not in self._open:
            return
        self._open.discard(row_id)
        self._commits.submit(_End(row_id))

    def is_open(self, row_id: str) -> bool:
        return row_id in self._open

    def flush(self) -> None:
        """Block until every line handed over is in the file (tests)."""
        self._commits.flush()

    def close(self) -> None:
        """Release the journal (tests; a process that exits releases it anyway). Open attempts stay in it."""
        self.flush()
        if self._file is not None:
            self._file.close()
            self._file = None

    # -- the writer thread -------------------------------------------------------

    def _write(self, entries: list[_Begin | _End]) -> None:
        """One group of lines, synced once when an attempt begins in it. Raises OSError when the disk refuses."""
        begun = {entry.attempt["row_id"]: entry.attempt for entry in entries if isinstance(entry, _Begin)}
        # An attempt whose own line was refused has nothing in the file to end.
        ended = [e.row_id for e in entries if isinstance(e, _End) and (e.row_id in begun or e.row_id in self._in_file)]
        lines = [e.line for e in entries if isinstance(e, _Begin) or e.row_id in ended]
        if not lines:
            return
        try:
            file = self._handle()
            write_lines(file, lines, sync=bool(begun))
            self._in_file.update(begun)
        except OSError as error:
            if ended:
                logger.warning("Could not close attempts %s in the attempt journal (harmless: their rows are kept): %s",
                               ", ".join(ended[:5]), error)
            raise
        finally:
            for row_id in ended:  # also when their lines were refused: the next rewrite leaves them out
                self._in_file.pop(row_id, None)
        if ended and file.tell() >= self._compact_at:
            self._compact_if_possible()

    def _compact_if_possible(self) -> None:
        try:
            self._compact()
        except OSError as error:  # the group's lines are in: the calls that wait for them go on
            logger.warning("Could not rewrite the attempt journal %s, tried again at the next end line: %s",
                           self._path, error)

    def _handle(self) -> FileIO:
        if self._file is None or self._pid != os.getpid():  # a forked child starts its own journal
            self._outbox_path.parent.mkdir(parents=True, exist_ok=True)
            name = f"{self._outbox_path.name}.attempts.{os.getpid()}.{time.time_ns()}"
            path = self._outbox_path.with_name(name)
            file = _locked_in_place(path, [])  # held until this process exits
            self._path, self._file = path, file
            self._pid, self._in_file, self._compact_at = os.getpid(), {}, COMPACT_AT_BYTES
        return self._file

    def _compact(self) -> None:
        """Replace the journal by one holding only the open attempts' begin lines, fsynced, still locked.

        The old file goes when its handle closes; a replay that opened it a
        moment before finds the name no longer names it (take_orphans).
        """
        assert self._file is not None and self._path is not None
        old, self._file = self._file, _locked_in_place(self._path, [_Begin(a).line for a in self._in_file.values()])
        old.close()
        # Hysteresis: a rewrite costs the open set's size, so wait for at
        # least as many new bytes before the next one (amortised O(1) per
        # call), and the file stays within twice the open set.
        self._compact_at = max(COMPACT_AT_BYTES, 2 * self._file.tell())


def _locked_in_place(path: Path, lines: list[str]) -> FileIO:
    """A file at `path` holding `lines`, fsynced, whose flock the caller holds from before the name exists.

    Made under a leading-dot name, which journal_glob does not match, then
    renamed into place: a replay can never find it unlocked and take a
    living process's journal for a dead one's.
    """
    staged = path.with_name(f".{path.name}.tmp")
    file = open(staged, "wb", buffering=0)
    try:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)  # nobody else knows this name: never blocks
        write_lines(file, lines, sync=True)
        os.replace(staged, path)
    except BaseException:
        file.close()
        staged.unlink(missing_ok=True)
        raise
    return file


@dataclass
class OrphanJournal:
    """The journal of a process that died: locked by this one while its attempts are billed."""

    path: Path
    _lock: IO

    def open_attempts(self) -> list[dict]:
        """The attempts to bill. A line the disk damaged is dropped with an error: nothing says whose call it was.

        Raises OSError when the disk cannot read the journal at all.
        """
        entries, damaged = _entries(self.path)
        if damaged:
            logger.error("Dropped %d unreadable lines of the attempt journal %s (disk damage): a call one of them "
                         "began has no usage row", damaged, self.path)
        return _still_open(entries)

    def remove(self) -> None:
        """Every open attempt has its row: the journal goes."""
        self.path.unlink(missing_ok=True)
        self.release()

    def release(self) -> None:
        """Not billed yet (Postgres went away): the next replay takes it again."""
        self._lock.close()


def open_attempts(journal: Path) -> list[dict]:
    """Every attempt begun in `journal` and never ended, oldest first; a line that cannot be read is skipped."""
    return _still_open(_entries(journal)[0])


def _entries(journal: Path) -> tuple[list[_Begin | _End], int]:
    """The journal's lines, and how many the disk damaged.

    Each line is decoded on its own: bytes that are not UTF-8 (a bad block
    after a power cut) cost the line they are in, never the journal. A last
    line with no newline is the crash's torn one, not damage: its call was
    never made.
    """
    entries: list[_Begin | _End] = []
    damaged = 0
    for line in journal.read_bytes().splitlines(keepends=True):
        entry = _entry(line)
        if entry is not None:
            entries.append(entry)
        elif line.endswith(b"\n") and line.strip():
            damaged += 1
    return entries, damaged


def _entry(line: bytes) -> _Begin | _End | None:
    try:
        entry = json.loads(line)
    except (ValueError, RecursionError):  # not JSON, not UTF-8, or brackets past the parser's stack
        return None
    if not isinstance(entry, dict):
        return None
    begin, end = entry.get("begin"), entry.get("end")
    if isinstance(begin, dict) and isinstance(begin.get("row_id"), str):
        return _Begin(begin)
    return _End(end) if isinstance(end, str) else None


def _still_open(entries: list[_Begin | _End]) -> list[dict]:
    attempts: dict[str, dict] = {}
    for entry in entries:
        if isinstance(entry, _Begin):
            attempts[entry.attempt["row_id"]] = entry.attempt
        else:
            attempts.pop(entry.row_id, None)
    return list(attempts.values())


def dead_journals(outbox_path: Path) -> list[Path]:
    """The journals beside `outbox_path` that no living process holds: their open attempts are still to be billed.

    Only asks: the lock is let go of at once. A pass that meets one in that
    instant takes it for a living process's, and the writer, which looks
    here before it stops, passes again.
    """
    dead = []
    for path in sorted(outbox_path.parent.glob(journal_glob(outbox_path))):
        try:
            with _opened(path) as handle:
                fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
                if _names(path, handle):  # else a living process compacted it since it was listed
                    dead.append(path)
        # Its process lives (BlockingIOError), a pass billed it meanwhile, or
        # this process may not open it, which take_orphans reports.
        except OSError:
            continue
    return dead


def take_orphans(outbox_path: Path, own: Path | None) -> list[OrphanJournal]:
    """The journals beside `outbox_path` whose process is gone, each locked by this process now.

    One this process may not read (another user's, say) is reported each
    time: its calls are neither billed nor in the gauges until it can be.
    """
    orphans = []
    for path in sorted(outbox_path.parent.glob(journal_glob(outbox_path))):
        if own is not None and path == own:
            continue
        try:
            handle = _opened(path)
        except FileNotFoundError:
            continue  # a pass billed it since it was listed
        except OSError as e:
            _report_unread(path, e)
            continue
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as e:
            handle.close()
            if not isinstance(e, BlockingIOError):  # that one says its process is alive (or another replay has it)
                _report_unread(path, e)
            continue
        if not _names(path, handle):
            handle.close()  # a living process compacted it under us: the file we locked is its old one
            continue
        orphans.append(OrphanJournal(path, handle))
    return orphans


def _report_unread(path: Path, error: OSError) -> None:
    logger.error("The attempt journal %s cannot be read, tried again at the next pass. If its process died, "
                 "the calls it left open are not billed until it can be: %s", path, error)


def _opened(path: Path) -> IO[bytes]:
    """`path`, to lock and read. Writable, which an exclusive flock needs on NFS, but never made: "a" would put an
    empty journal back in place of one that a pass has just removed. One this process may only read (a run as root
    left it, and its folder alone was given away) is locked and billed all the same, except on NFS."""
    try:
        return open(path, "r+b")
    except PermissionError:
        return open(path, "rb")


def _names(path: Path, handle: IO) -> bool:
    """Whether `path` still names the file `handle` has open."""
    try:
        return os.stat(path).st_ino == os.fstat(handle.fileno()).st_ino
    except FileNotFoundError:
        return False
