"""Log lines leave on a thread of their own, so a reader that stops reading stops nothing else (RUN6-4).

stdout is a pipe with room for about 64 KB, and a write to a full pipe waits
for its reader. The lines were written on the event loop: with the reader
stopped (a log driver behind a slow remote sink, a full disk under a log
collector), the gateway answered 94 more calls and then nobody, no tenant, no
health check and no scrape, until the reader was back.

put() keeps a line in memory and returns. A daemon thread writes the lines, in
the order they came, many at a time. What a stuck or broken stdout does then:

  * Lines wait here, the newest ROOM_BYTES of them. The oldest go first: the
    line that says what is wrong now is worth more than one of ten minutes ago.
  * A line that is the only record of money (ONLY_RECORD: a usage row that
    neither the disk nor Postgres took) has room of its own, ROOM_BYTES again,
    and never makes way for an ordinary line. It waits in memory, for it has no
    better place: the disk is what refused the row. So it is gone if the
    process dies before the reader is back, and inferroute_usage_rows_dropped_total
    is then all that is left of it.
  * Where lines are missing, the next line written says how many and from when
    to when. inferroute_log_lines_lost_total counts them, and
    inferroute_log_write_stuck_seconds is how long the write that runs has waited.

A stop waits for the lines still here, FLUSH_S in all when nobody reads. A
kill waits for nothing: SIGKILL takes what the last GATHER_S brought, and with
a stuck reader everything that waits.
"""
from __future__ import annotations

import logging
import os
import select
import sys
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator
from datetime import datetime, timezone
from typing import NamedTuple

from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily
from prometheus_client.registry import REGISTRY, Collector, CollectorRegistry

# In a record's extra: this line is the only record of a usage row.
ONLY_RECORD = "inferroute_only_record"

ROOM_BYTES = 8 * 1024 * 1024  # of each kind: 5,000 calls' lines, or 10,000 lost rows
BATCH_BYTES = 64 * 1024  # what one write takes, about a pipe's room
GATHER_S = 0.01  # a busy gateway writes its lines a hundred times a second, not once for each
RETRY_S = 0.1  # after a write that failed: a closed pipe, a file on a full disk
FLUSH_S = 2.0  # what a stop gives a reader that does not read, once for the whole stop

LINES_LOST = "inferroute_log_lines_lost"
WRITE_STUCK = "inferroute_log_write_stuck_seconds"
_LOST_HELP = ("Log lines dropped because stdout did not take them and the room for lines that wait was full, or there is "
              "no stdout. "
              "usage_row: the only record of a usage row; other: any other line")
_STUCK_HELP = "How long the write of log lines that runs now has waited for stdout, 0 when none does"


class _Line(NamedTuple):
    number: int  # in the order they came
    made_at: float
    size: int
    kind: str  # "usage_row": the only record of one; "other"
    text: str


class _Gap(NamedTuple):
    """Lines lost since the last line written."""
    since: float
    until: float
    lines: int
    usage_rows: int

    def and_also(self, gap: _Gap | None) -> _Gap:
        if gap is None:
            return self
        return _Gap(min(self.since, gap.since), max(self.until, gap.until), self.lines + gap.lines,
                    self.usage_rows + gap.usage_rows)


def _to_stdout(data: memoryview) -> int:
    """os.write, not sys.stdout.write: its buffer has a lock, which a write that waits would hold into the exit."""
    assert sys.__stdout__ is not None  # put() keeps no line without one
    return os.write(sys.__stdout__.fileno(), data)


def _as_far_as_it_goes(data: bytes, until: float = 0.0) -> bool:
    """Write to stdout what it takes before `until` (time.monotonic()) or without waiting, and say whether that was all.
    select promises room for PIPE_BUF bytes, and no more."""
    if sys.__stdout__ is None:
        return False
    left = memoryview(data)
    try:
        stdout = sys.__stdout__.fileno()
        while left and select.select([], [stdout], [], max(0.0, until - time.monotonic()))[1]:
            left = left[os.write(stdout, left[:select.PIPE_BUF]):]
    except (OSError, ValueError):  # nobody reads any more
        pass
    return not left


def _utc(at: float) -> str:
    return datetime.fromtimestamp(at, timezone.utc).isoformat(timespec="seconds")


class LogWriter:
    """One for the process. Any thread may put a line."""

    def __init__(self, write: Callable[[memoryview], int] = _to_stdout, clock: Callable[[], float] = time.monotonic):
        self._write = write
        self._clock = clock
        self._format: Callable[[logging.LogRecord], str] = logging.Formatter().format
        self.lost = {"usage_row": 0, "other": 0}
        self._start_over()

    def _start_over(self) -> None:
        """Nothing waits and no thread runs: a new writer, or a forked child, whose lines its parent writes."""
        # Its lock is an RLock: the collector may close something in here, whose warning is a line too.
        self._changed = threading.Condition()
        self._ordinary: deque[_Line] = deque()
        self._only_records: deque[_Line] = deque()
        self._ordinary_bytes = self._only_records_bytes = 0
        self._count = 0
        self._gap: _Gap | None = None
        self._in_hand: list[_Line] = []  # the batch that is being written
        self._telling: _Gap | None = None  # and the gap its first line tells of
        self._torn = False  # a batch was cut short: stdout may stand in the middle of a line
        self._thread: threading.Thread | None = None
        self._in_vain = False  # nothing was written since the last thread began
        self._idle = False  # the thread waits for a line
        self._writing_since: float | None = None
        self._failed = False  # the last write did
        self._ending = False
        self._patience = FLUSH_S

    def serve(self, line_of: Callable[[logging.LogRecord], str]) -> None:
        """The process begins, or its log is set up again. `line_of`: formats what this writes itself."""
        self._format, self._ending, self._patience = line_of, False, FLUSH_S

    def put(self, text: str, made_at: float, only_record: bool = False) -> None:
        if sys.is_finalizing():  # the thread is stopped for good, perhaps with the lock in its hand
            if self._writing_since is None:
                self._torn = not _as_far_as_it_goes(("\n" * self._torn + text).encode("utf-8", "backslashreplace"))
            return
        size, kind = sys.getsizeof(text), "usage_row" if only_record else "other"
        with self._changed:
            if sys.__stdout__ is None:  # started without one, and number 1 may be any file by now
                self.lost[kind] += 1
                return
            self._count += 1
            line = _Line(self._count, made_at, size, kind, text)
            if size > ROOM_BYTES:  # else all that waits would go to make room for it, and then it too
                self._lose(line)
            elif only_record:
                self._only_records.append(line)
                self._only_records_bytes += size
                while self._only_records_bytes > ROOM_BYTES:
                    self._lose(self._next_of(self._only_records))
            else:
                self._ordinary.append(line)
                self._ordinary_bytes += size
                while self._ordinary_bytes > ROOM_BYTES:
                    self._lose(self._next_of(self._ordinary))
            if self._thread is None:
                self._start()
            elif self._idle:
                self._idle = False  # one wake for a batch, not one for each line
                self._changed.notify_all()
        if self._ending:
            self.flush()

    def flush(self) -> None:
        """Wait until nothing is left to write: FLUSH_S at most, all the waits of the process together."""
        if threading.current_thread() is self._thread:
            return
        began = self._clock()
        with self._changed:
            self._changed.notify_all()  # no more gathering
            self._changed.wait_for(lambda: self._thread is None or self._failed or not self._unwritten(), self._patience)
            if self._thread is None:
                self._write_here(self._patience - (self._clock() - began))
        self._patience = max(0.0, self._patience - (self._clock() - began))

    def _write_here(self, for_s: float) -> None:
        """No thread is to be had, for want of memory or so late in the exit: write what stdout takes in the time left."""
        until = time.monotonic() + for_s
        try:
            while self._unwritten() and _as_far_as_it_goes(self._next_batch(), until):
                self._writing_since, self._in_hand, self._telling = None, [], None
        finally:  # stdout took no more, or Ctrl-C or a lack of memory came between; else there is none to lose
            self._lose_the_batch()

    def end(self) -> None:
        """The process ends soon, and not always by a way that flushes: from here on every line is waited for."""
        self._ending = True
        self.flush()

    def stuck_s(self) -> float:
        since = self._writing_since
        return 0.0 if since is None else self._clock() - since

    def _unwritten(self) -> bool:
        return bool(self._ordinary or self._only_records or self._gap or self._writing_since is not None)

    def _next_of(self, lines: deque[_Line]) -> _Line:
        line = lines.popleft()
        if lines is self._only_records:
            self._only_records_bytes -= line.size
        else:
            self._ordinary_bytes -= line.size
        return line

    def _lose(self, line: _Line) -> None:
        self.lost[line.kind] += 1
        self._gap = _Gap(line.made_at, line.made_at, 1, line.kind == "usage_row").and_also(self._gap)

    def _lose_the_batch(self) -> None:
        """It did not go out, or not to its end: which of its lines did is not known, so all count as lost."""
        self._writing_since = None
        self._torn = self._torn or bool(self._in_hand or self._telling)
        for line in self._in_hand:
            self._lose(line)
        if self._telling is not None:
            self._gap = self._telling.and_also(self._gap)
        self._in_hand, self._telling = [], None

    def _start(self) -> None:
        """Call it with the lock. Only the thread it puts down writes: one that began as Ctrl-C cut start() short leaves."""
        thread = threading.Thread(target=lambda: self._run(thread), name="inferroute-log", daemon=True)
        try:
            thread.start()
        except RuntimeError:  # no thread to be had: the next line tries again
            return
        self._thread = thread

    def _run(self, me: threading.Thread) -> None:
        try:
            with self._changed:
                if self._thread is not me:
                    return
                if self._in_vain and not self._ending:
                    self._changed.wait(RETRY_S)  # else thousands of threads begin and end in a second; a flush ends it
                self._in_vain = True
            while True:
                self._write_out(self._next_batch())
                self._in_vain = False
        finally:  # an error nobody foresaw (no memory): the next line starts another thread
            with self._changed:
                if self._thread is me:  # nothing in here asks for memory before the thread is out of its place
                    self._thread = None
                    self._lose_the_batch()
                    self._changed.notify_all()  # whoever waits in flush()

    def _next_batch(self) -> bytes:
        with self._changed:
            self._writing_since, self._in_hand, self._telling = None, [], None  # the last one is out
            if not self._unwritten():
                self._changed.notify_all()  # whoever waits in flush()
                self._idle = True  # until put() has a line for it
                self._changed.wait_for(self._unwritten)
                if not self._ending:
                    self._changed.wait(GATHER_S)
            self._writing_since = self._clock()
            self._telling, self._gap, size = self._gap, None, 0
            while size < BATCH_BYTES and (lines := self._first()):
                self._in_hand.append(lines[0])  # first: a line that is in neither place is in no count
                size += self._next_of(lines).size
            start, self._torn = "\n" * self._torn, False
        told = self._told(self._telling) if self._telling else ""
        return "".join([start, told, *(line.text for line in self._in_hand)]).encode("utf-8", "backslashreplace")

    def _first(self) -> deque[_Line]:
        """Where the oldest line is. A stop may not get to the end, so there the only records go first."""
        if not self._ordinary or self._only_records and (
                self._ending or self._only_records[0].number < self._ordinary[0].number):
            return self._only_records
        return self._ordinary

    def _told(self, gap: _Gap) -> str:
        return self._format(logging.LogRecord(
            "inferroute", logging.ERROR, __file__, 0,
            "%d log lines are missing here, written from %s to %s: stdout did not take them, and the room for lines "
            "that wait was full or there was no memory to write them. %d of them were the only record of a usage row "
            "(OPERATIONS.md, \"LogLinesLost\")",
            (gap.lines, _utc(gap.since), _utc(gap.until), gap.usage_rows), None)) + "\n"

    def _write_out(self, batch: bytes) -> None:
        left = memoryview(batch)
        while left:
            try:
                left = left[self._write(left):]
                self._failed = False
            except BlockingIOError:  # full, and whoever made the pipe chose that no write waits (O_NONBLOCK): wait here
                time.sleep(GATHER_S)
            except (OSError, ValueError):  # nobody reads any more, or the disk under it is full: as for a stuck reader
                with self._changed:
                    self._failed = True
                    self._changed.notify_all()
                time.sleep(RETRY_S)


writer = LogWriter()
os.register_at_fork(after_in_child=writer._start_over)


class LogGauge(Collector):
    def describe(self) -> Iterator[CounterMetricFamily | GaugeMetricFamily]:
        yield CounterMetricFamily(LINES_LOST, _LOST_HELP, labels=["line"])
        yield GaugeMetricFamily(WRITE_STUCK, _STUCK_HELP)

    def collect(self) -> Iterator[CounterMetricFamily | GaugeMetricFamily]:
        lost = CounterMetricFamily(LINES_LOST, _LOST_HELP, labels=["line"])
        for kind, lines in writer.lost.items():
            lost.add_metric([kind], lines)
        yield lost
        yield GaugeMetricFamily(WRITE_STUCK, _STUCK_HELP, value=writer.stuck_s())


def register_log_gauge(registry: CollectorRegistry = REGISTRY) -> None:
    registry.register(LogGauge())
