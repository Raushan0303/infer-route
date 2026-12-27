"""Lines for a file on disk, written and fsynced by one thread, one sync for every call waiting (PERF-NEW-FSYNC).

A provider call waits for two syncs: its attempt line, before the provider is
called (app/gateway/attempt_journal.py), and its usage row, before the reply
goes out (app/gateway/usage_outbox.py). Both used to run on the event loop, so
while the disk worked, every other request and stream of the process stood
still, and the process served no more calls a second than the disk made syncs.

Now a call hands its lines over and waits for them alone. One thread per file
takes everything handed over so far, writes it at once and syncs it once;
what comes in meanwhile is the next group. A slow disk makes the groups
larger, not the queue longer, and a call that needs no disk is not held up.

The promise is the one it was: a call goes on only once its own lines are on
disk. Lines reach the file in the order they were handed over.
"""
import asyncio
import os
import threading
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from io import FileIO
from typing import Generic, TypeVar

T = TypeVar("T")


class GroupCommit(Generic[T]):
    """Hands every item to `write` on one thread, as many at a time as have come in.

    `write` returns once its items are on disk; what it raises is raised to
    every call that waits for one of them.
    """

    def __init__(self, write: Callable[[list[T]], None], name: str):
        self._write = write
        self._name = name
        self._start_afresh()

    def _start_afresh(self) -> None:
        self._pid = os.getpid()
        self._lock = threading.Lock()  # over the two below, which the event loop and the thread both change
        self._handed_over: list[tuple[T, Future[None]]] = []
        self._writing = False  # the thread is under way, and will look for more before it stops
        self._thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix=self._name)

    def submit(self, item: T) -> "Future[None]":
        """Hand `item` over; the future is done once it is on disk (await it with on_disk()). Never blocks."""
        if self._pid != os.getpid():  # a forked child has no writer thread: the parent's did not come along
            self._start_afresh()
        written: Future[None] = Future()
        written.set_running_or_notify_cancel()  # a caller that gives up waiting does not take its lines back
        with self._lock:
            self._handed_over.append((item, written))
            if self._writing:
                return written
            self._writing = True
        self._thread.submit(self._write_groups)
        return written

    def flush(self) -> None:
        """Block until everything handed over so far has been written, or refused (tests, and closing the file)."""
        with self._lock:
            waiting = self._handed_over[-1][1] if self._handed_over else None
        if waiting is not None:
            waiting.exception()
        self._thread.submit(lambda: None).result()  # behind the group under way

    def _write_groups(self) -> None:
        while True:
            with self._lock:
                group, self._handed_over = self._handed_over, []
                if not group:
                    self._writing = False
                    return
            error: BaseException | None = None
            try:
                self._write([item for item, _ in group])
            except BaseException as e:  # whatever it is, the calls that wait must hear of it, or wait for ever
                error = e
            for _, written in group:
                if error is None:
                    written.set_result(None)
                else:
                    written.set_exception(error)


async def on_disk(written: "Future[None]") -> None:
    """Wait for lines handed over (GroupCommit.submit), without holding the event loop. Raises what the write raised."""
    await asyncio.wrap_future(written)


def write_lines(file: FileIO, lines: list[str], *, sync: bool) -> None:
    """Add `lines` to the end of `file` (unbuffered), fsynced when `sync`; all of them, or, when the disk refuses, none.

    A write that failed part way leaves a torn line, and the next group's
    first line would be joined to it and lost with it, so the file is cut back
    to what it held.
    """
    held = os.fstat(file.fileno()).st_size
    left = memoryview("".join(line + "\n" for line in lines).encode())
    try:
        while left:
            left = left[file.write(left):]
        if sync:
            os.fsync(file.fileno())
    except OSError:
        _cut_back(file, held)
        raise


def _cut_back(file: FileIO, size: int) -> None:
    try:
        os.ftruncate(file.fileno(), size)
        file.seek(size)
    except OSError:
        pass  # the write's own error is the one to report; a torn line is dropped when it is read
