"""A log reader that stops reading stops nothing else (RUN6-4).

stdout was written on the event loop. With its pipe full, the gateway answered
94 more calls and then nobody: no tenant, no health check, no scrape.
"""
import contextlib
import json
import logging
import os
import re
import select
import signal
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest
from prometheus_client import REGISTRY

import app.main  # noqa: F401 - registers the gauge on the gateway's registry
from app.observability import log_writer
from app.observability.log_writer import LINES_LOST, ONLY_RECORD, WRITE_STUCK, LogWriter
from app.observability.logs import _StdoutHandler, configure_logging
from tests.dockerfile import REPO
from tests.test_entrypoint import EXIT_SLACK_S, _get, _wait_for_exit, start_gateway  # noqa: F401 - a fixture

LINE = 1000


class Stdout:
    """A pipe whose reader reads only while `reads` is set."""

    def __init__(self, reads: bool = True):
        self.reads = threading.Event()
        self.asked = threading.Event()  # somebody writes
        self.writes: list[bytes] = []
        self.threads: set[threading.Thread] = set()
        self.fails: list[Exception] = []
        if reads:
            self.reads.set()

    def __call__(self, data: memoryview) -> int:
        self.threads.add(threading.current_thread())
        self.asked.set()
        if self.fails:
            raise self.fails.pop()
        assert self.reads.wait(30)
        self.writes.append(bytes(data))
        return len(data)

    @property
    def lines(self) -> list[str]:
        return b"".join(self.writes).decode().splitlines()

    @property
    def numbers(self) -> list[int]:
        return [int(line.split()[0]) for line in self.lines if line and "missing" not in line]


def _line(number: int) -> str:
    return f"{number} ".ljust(LINE - 1, ".") + "\n"


def _put(writer: LogWriter, numbers, **kind) -> None:
    for number in numbers:
        writer.put(_line(number), float(number), **kind)


@pytest.fixture
def stuck(monkeypatch):
    """A writer whose reader has stopped, with line 0 in its hand and room for ten lines of each kind."""
    monkeypatch.setattr(log_writer, "ROOM_BYTES", 10 * sys.getsizeof(_line(1)))
    stdout = Stdout(reads=False)
    writer = LogWriter(stdout)
    writer.put(_line(0), 0.0)
    assert stdout.asked.wait(30)
    return writer, stdout


def _read_on(writer: LogWriter, stdout: Stdout) -> None:
    stdout.reads.set()
    writer._patience = 30
    writer.flush()


def test_the_thread_that_logs_writes_nothing_itself_and_many_lines_go_out_in_one_write():
    stdout = Stdout()
    writer = LogWriter(stdout)
    with writer._changed:  # the thread cannot run in between, however slow the machine is
        _put(writer, range(500))
    _read_on(writer, stdout)
    assert stdout.numbers == list(range(500))
    assert threading.current_thread() not in stdout.threads and len(stdout.threads) == 1
    assert len(stdout.writes) < 20  # one for each BATCH_BYTES: it was one for each line, and each on the event loop


def _until(writer: LogWriter, done) -> bool:
    with writer._changed:
        return writer._changed.wait_for(done, 30)


def test_a_line_goes_out_by_itself_and_wakes_the_thread_once_for_a_batch(monkeypatch):
    stdout = Stdout()
    writer = LogWriter(stdout)
    _put(writer, [0])
    assert _until(writer, lambda: writer._idle) and stdout.numbers == [0]  # nobody flushed
    woken = []
    notify_all = writer._changed.notify_all
    monkeypatch.setattr(writer._changed, "notify_all", lambda: woken.append(threading.current_thread()) or notify_all())
    with writer._changed:  # the thread cannot run in between
        _put(writer, range(1, 4))
        assert woken == [threading.current_thread()]
    assert _until(writer, lambda: writer._idle) and stdout.numbers == [0, 1, 2, 3]


@pytest.mark.parametrize("ending", [False, True])
def test_a_line_waits_a_moment_for_others_but_not_at_the_end(monkeypatch, ending):
    stdout = Stdout()
    writer = LogWriter(stdout)
    writer._ending = ending
    monkeypatch.setattr(writer, "flush", lambda: None)
    wait, waited = writer._changed.wait, []

    def gathers(timeout=None):
        if timeout != log_writer.GATHER_S:
            return wait(timeout)
        waited.append(timeout)
        _put(writer, [1])
        return True

    _put(writer, [])
    monkeypatch.setattr(writer._changed, "wait", gathers)
    with writer._changed:
        writer._start()  # with nothing to write yet
    assert _until(writer, lambda: writer._idle)
    _put(writer, [0])
    assert _until(writer, lambda: writer._idle and not writer._unwritten())
    assert (stdout.numbers, len(stdout.writes), len(waited)) == (([0], 1, 0) if ending else ([0, 1], 1, 1))


def test_what_waited_goes_out_in_pieces_a_pipe_can_take():
    stdout = Stdout(reads=False)
    writer = LogWriter(stdout)
    _put(writer, range(500))
    _read_on(writer, stdout)
    assert stdout.numbers == list(range(500)) and max(map(len, stdout.writes)) <= log_writer.BATCH_BYTES


def test_a_reader_that_stopped_holds_up_nobody_and_the_newest_lines_wait_for_it(stuck):
    writer, stdout = stuck
    _put(writer, range(1, 101))  # returns: the write of line 0 is still waiting
    assert stdout.writes == [] and writer._ordinary_bytes <= log_writer.ROOM_BYTES
    _read_on(writer, stdout)
    assert stdout.numbers == [0, *range(91, 101)]
    assert writer.lost == {"usage_row": 0, "other": 90}
    # Where the lines are missing, and before any line after them.
    assert "90 log lines are missing here, written from 1970-01-01T00:00:01+00:00 to 1970-01-01T00:01:30+00:00" \
        in stdout.lines[1]
    assert "0 of them were the only record" in stdout.lines[1]


def test_each_gap_is_told_once(stuck):
    writer, stdout = stuck
    _put(writer, range(1, 13))
    _read_on(writer, stdout)
    _put(writer, [13])
    writer.flush()
    assert [line.split()[0] for line in stdout.lines if "missing" in line] == ["2"]
    assert stdout.numbers == [0, *range(3, 14)]


def test_the_only_record_of_a_row_never_makes_way_for_an_ordinary_line(stuck):
    writer, stdout = stuck
    _put(writer, [1], only_record=True)
    _put(writer, range(2, 50))
    _put(writer, [50], only_record=True)
    _put(writer, range(51, 101))
    _read_on(writer, stdout)
    assert stdout.numbers == [0, 1, 50, *range(91, 101)]  # both there, and in the order they came
    assert writer.lost == {"usage_row": 0, "other": 88}


def test_only_records_past_their_own_room_are_lost_and_said_to_be(stuck):
    writer, stdout = stuck
    _put(writer, [1])
    _put(writer, range(2, 15), only_record=True)
    _read_on(writer, stdout)
    assert stdout.numbers == [0, 1, *range(5, 15)] and writer.lost == {"usage_row": 3, "other": 0}
    assert stdout.lines[1].startswith("3 log lines are missing") and ". 3 of them were the only record" in stdout.lines[1]


def test_a_stop_waits_for_a_stuck_reader_once_and_not_for_each_line(stuck, monkeypatch):
    writer, stdout = stuck
    waited = []
    now = [100.0]

    def wait_for(done, timeout=None):
        waited.append(timeout)
        now[0] += timeout  # nobody reads in that time

    monkeypatch.setattr(writer, "_clock", lambda: now[0])
    monkeypatch.setattr(writer._changed, "wait_for", wait_for)
    writer.end()
    _put(writer, [1, 2])
    writer.flush()
    assert waited == [log_writer.FLUSH_S, 0, 0, 0]
    monkeypatch.undo()
    stdout.reads.set()


def test_the_last_lines_of_a_process_are_out_before_it_goes_on():
    """uvicorn raises the signal again after its last line, and that ends the process with no exit handler."""
    stdout = Stdout()
    writer = LogWriter(stdout)
    writer.end()
    for number in range(5):
        _put(writer, [number])
        assert stdout.numbers == list(range(number + 1))


def test_a_gateway_that_begins_again_in_the_same_process_waits_for_no_line(stuck, monkeypatch):
    """Tests do that, and a server that reloads: with the end of the one before still on, each line is waited for."""
    writer, stdout = stuck
    writer._ending, writer._patience = True, 0.0
    writer.serve(str)
    monkeypatch.setattr(writer, "flush", lambda: pytest.fail("a line waited for its write"))
    _put(writer, [1])
    assert writer._patience == log_writer.FLUSH_S
    monkeypatch.undo()
    stdout.reads.set()


def test_a_stop_writes_the_only_records_first(stuck):
    writer, stdout = stuck
    _put(writer, [1, 2])
    _put(writer, [3], only_record=True)
    writer._ending = True
    _read_on(writer, stdout)
    assert stdout.numbers == [0, 3, 1, 2]


def test_lines_wait_for_a_pipe_nobody_reads_or_a_full_disk_and_a_stop_does_not(monkeypatch):
    stdout = Stdout()
    failures = [OSError(28, "No space left on device"), BrokenPipeError(32, "Broken pipe"), ValueError("closed file")]
    waits, read_again, slept = threading.Event(), threading.Event(), []

    def fails_first(data):
        assert waits.wait(30)
        if failures:
            raise failures.pop()
        return stdout(data)

    writer = LogWriter(fails_first, clock=lambda: 0.0)
    wait, asked = writer._changed.wait, []

    def flush_waits(timeout=None):
        if threading.current_thread() is threading.main_thread():
            asked.append(timeout)
            waits.set()  # and the write fails once this wait has let go of the lock
        return wait(timeout)

    monkeypatch.setattr(writer._changed, "wait", flush_waits)
    monkeypatch.setattr(log_writer, "time", SimpleNamespace(
        sleep=lambda seconds: slept.append(seconds) or read_again.wait(30), monotonic=time.monotonic))
    writer._patience = 600
    _put(writer, [0])
    writer.flush()  # over at the first failure, whatever its patience
    assert len(asked) == 1 and writer._unwritten() and stdout.numbers == []
    _put(writer, [1])
    read_again.set()
    assert _until(writer, lambda: not writer._unwritten())
    assert stdout.numbers == [0, 1] and writer.lost == {"usage_row": 0, "other": 0}
    assert slept == [log_writer.RETRY_S] * 3


def test_a_line_logged_while_the_interpreter_goes_is_written_at_once_unless_a_write_is_stuck(monkeypatch):
    """The thread is stopped for good by then, perhaps with the lock in its hand."""
    stdout = Stdout()
    writer = LogWriter(stdout)
    wrote, goes_out = [], [True, True, False, True]
    monkeypatch.setattr(log_writer, "sys", SimpleNamespace(is_finalizing=lambda: True))
    monkeypatch.setattr(log_writer, "_as_far_as_it_goes", lambda data: wrote.append(data.decode()) or goes_out.pop())
    _put(writer, range(4))
    assert wrote == [_line(0), _line(1), "\n" + _line(2), _line(3)]  # line 1 may have been cut in its middle
    assert writer._thread is None
    writer._writing_since = 1.0
    _put(writer, [4])
    assert len(wrote) == 4


def _pipe_with_room_for(free: int) -> tuple[int, int, int]:
    """A pipe nobody reads: its two ends, and how much is in it."""
    reads, writes = os.pipe()
    os.set_blocking(writes, False)
    inside = 0
    with contextlib.suppress(BlockingIOError):
        while True:
            inside += os.write(writes, b"x" * 4096)
    os.set_blocking(writes, True)
    while free > 0:
        got = len(os.read(reads, min(free, 65536)))
        free, inside = free - got, inside - got
    return reads, writes, inside


@pytest.mark.parametrize("free", [0, 32_768])
def test_what_is_written_at_the_very_end_does_not_wait_for_room(monkeypatch, free):
    reads, writes, inside = _pipe_with_room_for(free)
    monkeypatch.setattr(sys, "__stdout__", SimpleNamespace(fileno=lambda: writes))
    timeouts = set()

    def looks(reading, writing, others, timeout):
        timeouts.add(timeout)
        return select.select(reading, writing, others, timeout)

    monkeypatch.setattr(log_writer, "select", SimpleNamespace(select=looks, PIPE_BUF=select.PIPE_BUF))
    wrote = threading.Thread(target=log_writer._as_far_as_it_goes, args=(b"y" * 1_000_000,), daemon=True)
    wrote.start()
    wrote.join(30)
    assert not wrote.is_alive() and timeouts == {0}
    os.close(writes)
    with open(reads, "rb") as pipe:
        there = pipe.read()
    assert len(there) - inside >= free / 2 and set(there[inside:]) <= {ord("y")}


def test_a_short_write_goes_on_where_it_stopped():
    stdout = Stdout()
    writer = LogWriter(lambda data: stdout(data[:300]))
    _put(writer, range(3))
    _read_on(writer, stdout)
    assert stdout.numbers == [0, 1, 2] and max(map(len, stdout.writes)) == 300


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_a_writer_that_broke_is_followed_by_another_which_says_what_the_first_had_in_hand():
    """Those lines were gone, and no number said so."""
    stdout = Stdout()
    stdout.fails = [MemoryError()]
    writer = LogWriter(stdout)
    with writer._changed:  # so that all of it is one batch
        writer._gap = log_writer._Gap(5.0, 6.0, 7, 2)  # told of in the same batch
        _put(writer, [10, 11])
        _put(writer, [12], only_record=True)
        thread = writer._thread
    thread.join(30)
    assert writer.lost == {"usage_row": 1, "other": 2} and writer.stuck_s() == 0
    _put(writer, [13])
    _read_on(writer, stdout)
    nothing, told, _ = stdout.lines  # an empty line: how far the first one got is not known
    assert "10 log lines are missing here, written from 1970-01-01T00:00:05+00:00 to 1970-01-01T00:00:12+00:00" \
        in told and " 3 of them were the only record" in told and nothing == ""
    assert stdout.numbers == [13] and len(stdout.threads) == 2
    assert _until(writer, lambda: writer._idle) and writer._in_hand == []  # and what is out is never counted
    assert writer.lost == {"usage_row": 1, "other": 2}


@pytest.fixture
def pipe(monkeypatch):
    """The process's stdout is a pipe: what is in it so far, once it is closed."""
    reads, writes = os.pipe()
    monkeypatch.setattr(sys, "__stdout__", SimpleNamespace(fileno=lambda: writes))

    def read() -> list[str]:
        os.close(writes)
        with open(reads, "rb") as there:
            return there.read().decode().splitlines()
    return read


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_a_wait_for_a_writer_that_breaks_meanwhile_ends_with_what_it_did_not_say(pipe):
    stdout = Stdout()
    stdout.fails = [MemoryError()]
    writer = LogWriter(stdout)
    writer._patience = 30
    with writer._changed:  # let go of by the wait alone
        _put(writer, [0])
        writer.flush()
    assert writer.lost["other"] == 1 and not writer._unwritten()
    assert writer._patience > 0  # it was woken, and did not wait to the end
    [nothing, line] = pipe()
    assert "1 log lines are missing here" in line and nothing == ""


def _breaks_after(size: int, stdout: Stdout):
    """What writes `size` bytes to `stdout`, then has no memory once, and then works."""
    takes = [None, size]

    def write(data):
        if not takes:
            return stdout(data)
        if (most := takes.pop()) is None:
            raise MemoryError
        return stdout(data[:most])
    return write


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_what_follows_a_batch_that_was_cut_short_stands_on_a_line_of_its_own():
    """The word of what is missing came right behind half a line, and no log reader could read either."""
    stdout = Stdout()
    writer = LogWriter(_breaks_after(LINE + 300, stdout))
    with writer._changed:  # so that all of it is one batch
        _put(writer, range(3))
        thread = writer._thread
    thread.join(30)
    _put(writer, [3])
    _read_on(writer, stdout)
    _put(writer, [4])
    _read_on(writer, stdout)
    whole, half, told, *rest = [line + "\n" for line in stdout.lines]
    assert (whole, half) == (_line(0), _line(1)[:300] + "\n") and "3 log lines are missing here" in told
    assert rest == [_line(3), _line(4)]


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_so_does_what_follows_when_the_word_of_what_is_missing_was_cut_short_itself(monkeypatch):
    monkeypatch.setattr(log_writer, "ROOM_BYTES", 2 * LINE)
    stdout = Stdout()
    writer = LogWriter(_breaks_after(30, stdout))
    with writer._changed:
        _put(writer, [0])
        writer._lose(writer._next_of(writer._ordinary))  # so that nothing but the word of it is to be written
        thread = writer._thread
    thread.join(30)
    writer._lose_the_batch()  # as a thread does that breaks before it has one
    _put(writer, [1])
    _read_on(writer, stdout)
    half, told, last = stdout.lines
    assert len(half) == 30 and told.startswith(half) and "1 log lines are missing here" in told
    assert last + "\n" == _line(1) and writer.lost["other"] == 1


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_a_line_that_is_taken_out_as_the_memory_ends_is_counted():
    """It was in the queue no more, and not in the batch yet."""
    stdout = Stdout()
    writer = LogWriter(stdout)
    next_of, breaks = writer._next_of, [True]

    def takes_it_and_breaks(lines):
        line = next_of(lines)
        if breaks:
            raise MemoryError(breaks.pop())
        return line

    writer._next_of = takes_it_and_breaks
    with writer._changed:
        _put(writer, [0, 1])
        thread = writer._thread
    thread.join(30)
    assert writer.lost["other"] == 1
    _put(writer, [2])
    _read_on(writer, stdout)
    assert stdout.numbers == [1, 2] and "1 log lines are missing here" in "".join(stdout.lines)


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_a_thread_that_has_no_memory_even_to_ask_who_it_is_leaves_its_place_to_the_next(monkeypatch):
    """It stayed the writer for good, and no later line of the process came out."""
    stdout, broke, who = Stdout(), set(), threading.current_thread

    def write(data):
        if not broke:
            broke.add(threading.get_ident())
            raise MemoryError
        return stdout(data)

    def current_thread():
        if threading.get_ident() in broke:
            raise MemoryError
        return who()

    monkeypatch.setattr(threading, "current_thread", current_thread)
    writer = LogWriter(write)
    with writer._changed:
        _put(writer, [0])
        thread = writer._thread
    thread.join(30)
    broke.clear()
    broke.add(0)  # there is memory again, and no thread has this number
    _put(writer, [1])
    _read_on(writer, stdout)
    assert stdout.numbers == [1] and writer.lost["other"] == 1


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_when_the_thread_breaks_during_a_wait_the_exit_has_only_the_time_that_is_left(monkeypatch):
    """It had all of it once more: a stop took 3.5 s, not 2."""
    now, until = [100.0], []

    def write(data):
        now[0] += 20
        raise MemoryError

    monkeypatch.setattr(log_writer, "time", SimpleNamespace(monotonic=lambda: now[0], sleep=time.sleep))
    monkeypatch.setattr(log_writer, "_as_far_as_it_goes", lambda data, at: until.append(at) or True)
    writer = LogWriter(write, clock=lambda: now[0])
    writer._patience = 30
    with writer._changed:  # let go of by the wait alone
        _put(writer, [0])
        writer.flush()
    assert until == [130] and writer._patience == 10


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_writers_that_break_one_after_the_other_wait_a_moment_in_between(monkeypatch):
    """With no memory for any write, 3,800 threads began and ended in 2 s, on a whole CPU."""
    stdout = Stdout()
    writer = LogWriter(stdout)
    wait, waited = writer._changed.wait, []

    def at_once(timeout=None):
        if timeout != log_writer.RETRY_S:
            return wait(timeout)
        waited.append(threading.current_thread())

    monkeypatch.setattr(writer._changed, "wait", at_once)

    def breaks_with(number: int) -> threading.Thread:
        stdout.fails = [MemoryError()]
        with writer._changed:
            _put(writer, [number])
            thread = writer._thread
        thread.join(30)
        return thread

    _put(writer, [0])
    assert _until(writer, lambda: writer._idle)
    first, second, third = [breaks_with(number) for number in (1, 2, 3)]
    assert waited == [third]  # the first had written, so the one after it began at once
    _put(writer, [4])
    _read_on(writer, stdout)
    assert _until(writer, lambda: writer._idle) and stdout.numbers == [0, 4] and len(waited) == 2
    breaks_with(5)
    _put(writer, [6])
    _read_on(writer, stdout)
    assert stdout.numbers == [0, 4, 6] and len(waited) == 2


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_a_stop_does_not_wait_for_that_moment(pipe, monkeypatch):
    monkeypatch.setattr(log_writer, "RETRY_S", 1000)
    stdout = Stdout()
    stdout.fails = [MemoryError()]
    writer = LogWriter(stdout)
    wait, waited, waits = writer._changed.wait, [], threading.Event()

    def noted(timeout=None):
        if timeout == 1000:
            waited.append(timeout)
            waits.set()  # and lets go of the lock
        return wait(timeout)

    monkeypatch.setattr(writer._changed, "wait", noted)
    with writer._changed:
        _put(writer, [0])
        thread = writer._thread
    thread.join(30)
    _put(writer, [1])
    assert waits.wait(30)
    writer._patience = 30
    writer.end()
    assert stdout.numbers == [1]
    stdout.fails = [MemoryError(), MemoryError()]
    _put(writer, [2, 3, 4])  # each is waited for, and two threads break
    assert stdout.numbers == [1, 4] and len(waited) == 1 and writer._patience > 0


@pytest.fixture
def start_cut_short(monkeypatch):
    """Ctrl-C as the writer's first start() waits for its thread, which has begun by then: the threads that began."""
    start, begun = threading.Thread.start, []

    def cut_short(thread):
        start(thread)
        if thread.name == "inferroute-log":
            begun.append(thread)
            if len(begun) == 1:
                raise KeyboardInterrupt

    monkeypatch.setattr(threading.Thread, "start", cut_short)
    return begun


def test_after_a_start_that_was_cut_short_only_the_next_thread_writes(start_cut_short):
    """Whoever caught the Ctrl-C logged at once: two threads wrote, and lines came out twice or in pieces."""
    stdout = Stdout()
    writer = LogWriter(stdout)
    with writer._changed:  # the first thread finds the second in its place
        with pytest.raises(KeyboardInterrupt):
            _put(writer, [0])
        _put(writer, [1])
    first, second = start_cut_short
    first.join(30)
    assert not first.is_alive() and writer._thread is second
    _put(writer, [2])
    _read_on(writer, stdout)
    assert stdout.numbers == [0, 1, 2] and stdout.threads == {second}


def test_and_with_no_next_line_the_exit_writes_what_waits(start_cut_short, pipe):
    """It waited for ever, for a thread nobody knew of."""
    writer = LogWriter(Stdout())
    with pytest.raises(KeyboardInterrupt):
        _put(writer, [0])
    start_cut_short[0].join(30)
    assert writer._thread is None
    writer.end()
    assert not writer._unwritten() and pipe() == [_line(0).rstrip()]


def test_with_no_thread_to_be_had_the_wait_writes_the_lines_itself(pipe, monkeypatch):
    """The reason of a refused start was not in the log, and the exit waited 2 s for it."""
    start = threading.Thread.start

    def none_left(thread):
        if thread.name != "inferroute-log":  # a fixture's
            return start(thread)
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(threading.Thread, "start", none_left)
    monkeypatch.setattr(log_writer, "BATCH_BYTES", 5 * LINE)
    writer = LogWriter(Stdout(), clock=lambda: 0.0)
    waited = []
    monkeypatch.setattr(writer._changed, "wait", waited.append)
    _put(writer, range(12))  # three batches, for which a pipe has room
    _put(writer, [12], only_record=True)
    writer.end()
    _put(writer, [13])
    assert waited == [] and not writer._unwritten() and writer.lost == {"usage_row": 0, "other": 0}
    assert [int(line.split()[0]) for line in pipe()] == [12, *range(12), 13]


@pytest.mark.parametrize("broken", [KeyboardInterrupt, MemoryError])
def test_an_exit_that_is_cut_short_as_it_writes_leaves_nothing_to_wait_for(pipe, monkeypatch, broken):
    """The next wait was for a write nobody made any more, and had no limit: the process never left."""
    goes, breaks = log_writer._as_far_as_it_goes, [broken]

    def write(data, until):
        if breaks:
            goes(data[:LINE + 300])
            raise breaks.pop()
        return goes(data, until)

    def waits_for_ever(timeout=None):
        raise AssertionError(f"waits, {timeout}")

    monkeypatch.setattr(log_writer, "_as_far_as_it_goes", write)
    writer = LogWriter(Stdout())
    monkeypatch.setattr(writer, "_start", lambda: None)
    monkeypatch.setattr(writer._changed, "wait", waits_for_ever)
    _put(writer, range(2))
    with pytest.raises(broken):
        writer.end()
    assert writer.stuck_s() == 0 and writer.lost == {"usage_row": 0, "other": 2}
    writer.end()
    _put(writer, [2])
    assert not writer._unwritten() and writer.lost["other"] == 2
    whole, half, told, last = [line + "\n" for line in pipe()]
    assert (whole, half, last) == (_line(0), _line(1)[:300] + "\n", _line(2)) and "2 log lines are missing here" in told


def test_and_what_stdout_does_not_take_by_then_is_counted(monkeypatch):
    reads, writes, inside = _pipe_with_room_for(0)
    monkeypatch.setattr(sys, "__stdout__", SimpleNamespace(fileno=lambda: writes))
    writer = LogWriter(Stdout())
    monkeypatch.setattr(writer, "_start", lambda: None)
    writer._patience = 0
    _put(writer, range(100))
    writer.end()
    assert 0 < writer.lost["other"] < 100 and writer.stuck_s() == 0 and writer._gap.lines == writer.lost["other"]
    os.close(reads)
    os.close(writes)


def test_with_no_thread_a_slow_reader_gets_the_time_a_stop_has(monkeypatch):
    reads, writes, inside = _pipe_with_room_for(0)
    monkeypatch.setattr(sys, "__stdout__", SimpleNamespace(fileno=lambda: writes))
    read = bytearray()

    def reads_once_it_is_waited_for(reading, writing, others, timeout):
        ready = select.select(reading, writing, others, 0)
        if not ready[1] and timeout > 0:
            read.extend(os.read(reads, 65536))
            ready = select.select(reading, writing, others, 0)
        return ready

    monkeypatch.setattr(log_writer, "select", SimpleNamespace(select=reads_once_it_is_waited_for, PIPE_BUF=select.PIPE_BUF))
    writer = LogWriter(Stdout())
    monkeypatch.setattr(writer, "_start", lambda: None)
    writer._patience = 30
    _put(writer, range(10))
    writer.end()
    os.close(writes)
    with open(reads, "rb") as rest:
        lines = (read + rest.read())[inside:].decode().splitlines()
    assert [int(line.split()[0]) for line in lines] == list(range(10)) and writer.lost["other"] == 0


def test_a_full_pipe_that_makes_no_write_wait_is_waited_for(monkeypatch):
    """O_NONBLOCK. EAGAIN was taken for a reader that is gone, and a stop left without the last lines."""
    stdout = Stdout()
    stdout.fails = [BlockingIOError(35, "Resource temporarily unavailable") for _ in range(3)]
    slept = []
    monkeypatch.setattr(log_writer, "time", SimpleNamespace(sleep=slept.append, monotonic=time.monotonic))
    writer = LogWriter(stdout)
    writer._patience = 30
    with writer._changed:  # let go of by the wait alone
        _put(writer, [0])
        writer.flush()
    assert stdout.numbers == [0] and slept == [log_writer.GATHER_S] * 3


def test_a_line_as_large_as_the_room_takes_it_all():
    stdout = Stdout()
    writer = LogWriter(stdout)
    line = "y" * (log_writer.ROOM_BYTES - sys.getsizeof("") - 1) + "\n"
    assert sys.getsizeof(line) == log_writer.ROOM_BYTES
    writer.put(line, 0.0)
    assert writer.lost["other"] == 0
    _read_on(writer, stdout)
    assert len(stdout.lines[0]) == len(line) - 1


def test_a_line_larger_than_the_room_makes_no_other_go(stuck):
    writer, stdout = stuck
    _put(writer, range(1, 11))
    _put(writer, [11], only_record=True)
    for only_record in (False, True):
        writer.put("x" * log_writer.ROOM_BYTES, 12.0, only_record)
    assert writer.lost == {"usage_row": 1, "other": 1}
    _read_on(writer, stdout)
    assert stdout.numbers == list(range(12)) and "2 log lines are missing here" in stdout.lines[1]


def test_half_a_character_is_written_as_its_number():
    stdout = Stdout()
    writer = LogWriter(stdout)
    writer.put("\ud83d\n", 0.0)
    writer.put("whole\n", 0.0)
    _read_on(writer, stdout)
    assert stdout.lines == ["\\ud83d", "whole"]


def test_a_line_logged_while_a_line_is_being_kept_is_a_line_too(stuck):
    """The collector can run anywhere, and what it closes may warn, which is a log line: a plain lock would never open."""
    writer, stdout = stuck

    def warns(record):
        writer.put(_line(99), 99.0)
        return "missing"

    writer.serve(warns)
    _put(writer, range(1, 13))
    _read_on(writer, stdout)
    assert 99 in stdout.numbers


def test_the_metrics_say_what_was_lost_and_how_long_a_write_waits(stuck, monkeypatch):
    writer, stdout = stuck
    monkeypatch.setattr(log_writer, "writer", writer)
    _put(writer, range(1, 13))
    _put(writer, range(20, 31), only_record=True)
    began = writer._writing_since
    monkeypatch.setattr(writer, "_clock", lambda: began + 75)
    assert REGISTRY.get_sample_value(f"{LINES_LOST}_total", {"line": "other"}) == 2
    assert REGISTRY.get_sample_value(f"{LINES_LOST}_total", {"line": "usage_row"}) == 1
    assert REGISTRY.get_sample_value(WRITE_STUCK) == pytest.approx(75)
    _read_on(writer, stdout)
    assert REGISTRY.get_sample_value(WRITE_STUCK) == 0


def test_the_runbook_says_what_waits_and_for_how_long():
    text = " ".join((REPO / "OPERATIONS.md").read_text().split())
    section = text[text.index("### LogLinesLost"):text.index("### UsageOutboxNotDraining")]
    waits, own_room = re.search(r"the newest (\d+) MiB .* have (\d+) MiB of their own", section).groups()
    assert int(waits) * 2**20 == int(own_room) * 2**20 == log_writer.ROOM_BYTES
    assert f"a stop gives a stuck reader {log_writer.FLUSH_S:g} s" in section


def _handed_over(monkeypatch) -> list[tuple]:
    """What the handler hands the writer while sys.stdout is the process's own."""
    put = []
    monkeypatch.setattr(log_writer.writer, "put", lambda text, made_at, only_record=False: put.append((text, only_record)))
    monkeypatch.setattr(sys, "__stdout__", sys.stdout)
    return put


def test_the_process_s_own_stdout_gets_its_lines_from_the_writer(monkeypatch, capsys):
    handler = configure_logging("INFO", "json")
    put = _handed_over(monkeypatch)
    logging.getLogger("inferroute").info("one")
    logging.getLogger("inferroute").error("a row", extra={ONLY_RECORD: True})
    assert [(json.loads(text)["message"], only_record) for text, only_record in put] == [("one", False), ("a row", True)]
    assert capsys.readouterr().out == ""
    # Two locks could be taken in either order, by a line logged from inside the writer.
    with handler.lock:
        thread = threading.Thread(target=logging.getLogger("inferroute").info, args=("two",))
        thread.start()
        thread.join(30)
        assert not thread.is_alive() and len(put) == 3


def test_a_line_that_cannot_be_formatted_is_named(monkeypatch, capsys):
    handler = configure_logging("INFO", "json")  # not through the logger: pytest's own handler raises
    put = _handed_over(monkeypatch)
    handler.handle(logging.LogRecord("inferroute", logging.INFO, __file__, 1, "%d", ("no number",), None))
    [(text, _)] = put
    assert re.search(r"could not be written: .*test_log_writer.py:\d+ \(inferroute\): TypeError", json.loads(text)["message"])


def _run(code: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True, timeout=110)


SETUP = "import logging, os, sys; from app.observability.logs import configure_logging; configure_logging('INFO', 'json');" \
        "log = logging.getLogger('inferroute');"


def test_a_line_just_before_a_refused_start_s_exit_code_comes_out():
    done = _run(SETUP + "[log.info('line %d', n) for n in range(300)]; log.error('refused'); sys.exit(3)")
    assert done.returncode == 3 and done.stderr == ""
    assert [json.loads(line)["message"] for line in done.stdout.splitlines()] == \
        [*(f"line {n}" for n in range(300)), "refused"]


@pytest.mark.parametrize("before", ["", "writer.end();"], ids=["", "after the lifespan's end"])
def test_the_line_of_a_process_that_leaves_without_waiting_for_its_tasks_comes_out(before):
    """os._exit runs no exit handler."""
    done = _run(SETUP + "from app.observability.log_writer import writer; from app.serve import _leave_within;"
                        f"import time; {before} _leave_within(0); time.sleep(30)")
    assert done.returncode == 1 and "leaving without it" in done.stdout


def test_a_burst_into_a_pipe_that_makes_no_write_wait_comes_out_whole():
    done = _run(SETUP + "os.set_blocking(1, False); [log.info('%d' + 'x' * 300, n) for n in range(1000)]; log.error('last')")
    lines = [json.loads(line)["message"] for line in done.stdout.splitlines()]
    assert len(lines) == 1001 and lines[-1] == "last"


def test_a_process_without_stdout_counts_its_lines_as_lost_and_writes_them_nowhere(tmp_path):
    """Number 1 is then the first file it opens: an outbox, say."""
    code = SETUP + "from app.observability import log_writer; kept = open(sys.argv[1], 'w'); assert kept.fileno() == 1;" \
                   "log.error('a row', extra={log_writer.ONLY_RECORD: True}); log.info('a line'); log_writer.writer.end();" \
                   "print(log_writer.writer.lost, file=sys.stderr)"
    done = subprocess.run(["/bin/sh", "-c", 'exec "$0" -c "$1" "$2" >&-', sys.executable, code, str(tmp_path / "kept")],
                          cwd=REPO, stderr=subprocess.PIPE, text=True, timeout=60)
    assert done.stderr.strip() == "{'usage_row': 1, 'other': 1}" and (tmp_path / "kept").read_text() == ""


LAST_WORDS = {
    "a crash": ("raise ValueError('boom')", 1),
    "a refused start": ("log.error('refused'); sys.exit(3)", 3),
    "a thread that fails": ("t = threading.Thread(target=lambda: 1 / 0); t.start(); t.join()", 0),
    "an error in a destructor": ("Fails()", 0),
    "an error in a destructor once the interpreter goes": ("sys.kept = Fails()", 0),
    "a warning": ("warnings.warn('careful')", 0),
    "a stop": ("log_writer.writer.end(); log.error('stopped')", 0),
    "a stop that something holds up": ("log_writer.writer.end(); serve._leave_within(0); time.sleep(600)", 1),
}


@pytest.mark.parametrize("last_words", LAST_WORDS)
def test_no_last_words_wait_for_a_reader_that_is_gone_for_good(last_words):
    """Python writes a crash, and what it cannot raise, to stderr itself: in a container the same reader's pipe."""
    code, returncode = LAST_WORDS[last_words]
    reads, writes, _ = _pipe_with_room_for(0)
    process = subprocess.Popen([sys.executable, "-c", SETUP + "import threading, time, warnings; from app import serve;"
                                "from app.observability import log_writer; from app.observability.logs import log_crashes;"
                                "log_crashes()\nclass Fails:\n    def __del__(self): 1 / 0\n"
                                "log.error('a line'); " + code], cwd=REPO, stdout=writes, stderr=writes)
    os.close(writes)
    try:
        assert process.wait(60) == returncode
    finally:
        process.kill()
        process.wait()
        os.close(reads)


@pytest.mark.parametrize("last_words", ["a crash", "a thread that fails", "an error in a destructor"])
def test_an_error_nothing_catches_is_a_log_line(last_words):
    done = _run(SETUP + "import threading; from app.observability.logs import log_crashes; log_crashes()\n"
                        "class Fails:\n    def __del__(self): 1 / 0\n" + LAST_WORDS[last_words][0])
    [line] = map(json.loads, done.stdout.splitlines())
    assert done.stderr == "" and line["error_type"] == ("ValueError" if last_words == "a crash" else "ZeroDivisionError")
    assert "Traceback" in line["traceback"] and "nothing" in line["message"]


def test_an_end_that_somebody_asked_for_is_no_crash():
    """A second Ctrl-C, and a thread that leaves by sys.exit()."""
    done = _run(SETUP + "import threading; from app.observability.logs import log_crashes; log_crashes();"
                        "t = threading.Thread(target=sys.exit); t.start(); t.join(); raise KeyboardInterrupt")
    assert done.returncode != 0 and (done.stdout, done.stderr) == ("", "")


def test_the_gateway_s_own_process_logs_its_crash():
    done = _run("from app import serve; serve.GatewayServer.run = lambda self: 1 / 0; serve.main([])")
    crash = json.loads(done.stdout.splitlines()[-1])
    assert done.returncode == 1 and (crash["level"], crash["error_type"]) == ("CRITICAL", "ZeroDivisionError")
    assert "Traceback" not in done.stderr


def test_a_forked_child_writes_its_own_lines_and_none_of_its_parent_s():
    done = _run(SETUP + "log.info('before'); pid = os.fork();"
                "log.info('child' if pid == 0 else 'parent'); pid and os.waitpid(pid, 0)")
    messages = [json.loads(line)["message"] for line in done.stdout.splitlines()]
    ours = [message for message in messages if "Warning" not in message]  # Python's own, of a fork beside a thread
    assert sorted(ours) == ["before", "child", "parent"]


def test_a_gateway_whose_log_nobody_reads_serves_on_and_stops_in_time(start_gateway):  # noqa: F811
    """start_gateway reads the pipe only once the process is over."""
    gateway = start_gateway(INFERROUTE_SHUTDOWN_DRAIN_S="0", INFERROUTE_GRACEFUL_SHUTDOWN_TIMEOUT_S="1",
                            INFERROUTE_RATE_LIMIT_ENABLED="false")
    gateway.wait_until_healthy()
    path = "/v1/" + "x" * 1000
    assert {_get(gateway.url(path)) for _ in range(200)} == {404}  # 200 KB of lines, and a pipe holds 64
    assert _get(gateway.url("/v1/health/live")) == 200
    gateway.process.send_signal(signal.SIGTERM)
    assert _wait_for_exit(gateway.process, 1 + log_writer.FLUSH_S + EXIT_SLACK_S) is not None
    assert "Started server process" in gateway.output()


def test_uvicorn_s_last_line_is_out_before_the_signal_ends_the_process(start_gateway):  # noqa: F811
    gateway = start_gateway(INFERROUTE_SHUTDOWN_DRAIN_S="0", INFERROUTE_GRACEFUL_SHUTDOWN_TIMEOUT_S="1")
    gateway.wait_until_healthy()
    gateway.process.send_signal(signal.SIGTERM)
    assert _wait_for_exit(gateway.process, 1 + EXIT_SLACK_S) == pytest.approx(0, abs=30)
    assert gateway.process.returncode == -signal.SIGTERM
    lines = [json.loads(line)["message"] for line in gateway.output().splitlines()]  # uvicorn's first ones too
    assert any("Started server process" in line for line in lines) and "Finished server process" in lines[-1]


def test_a_stand_in_for_stdout_is_written_at_once(capsys):
    assert sys.stdout is not sys.__stdout__
    handler = configure_logging("INFO", "json")
    assert isinstance(handler, _StdoutHandler)
    logging.getLogger("inferroute").info("one")
    assert json.loads(capsys.readouterr().out)["message"] == "one"
    handler.flush()
