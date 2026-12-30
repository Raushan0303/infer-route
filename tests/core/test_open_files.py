"""The limit on open files: raised at the start, and told apart from a provider's failure once it is reached (RUN6-1, RUN6-3).

Nothing looked at it. With 1,024 the gateway shed callers below its own limit without a word, opened the breaker of a
healthy provider with connections it could not open itself, and with 256 it lost 7 usage rows of 116.
"""
import asyncio
import errno
import logging
import os
import resource
import socket
import subprocess
import sys

import pytest

from app.core import open_files
from app.core.config import Settings
from app.core.open_files import RESERVE, WANTED, begin, files_needed, out_of_files, raise_limit, room_for_a_call
from tests.dockerfile import REPO

KEPT = 32  # of 1,024
NEEDED = 2 * 512 + 3 * 100 + 10 + 100 + 64  # with the settings as they ship
SHIPPED = Settings(gateway_max_in_flight=512, redis_max_connections=100, postgres_pool_max_size=10)


class System:
    """An operating system that lets this process have so many files, and counts them."""

    O_RDONLY, devnull = os.O_RDONLY, os.devnull
    RLIMIT_NOFILE, RLIM_INFINITY = "files", -1  # Linux's; macOS has the largest number there is

    def __init__(self, soft: int, hard: int | None = None, most: float = float("inf")):
        self.soft, self.hard, self.most = soft, soft if hard is None else hard, most
        self.open_now: set[int] = set()
        self.calls = 0
        self.now = 1000.0

    def getrlimit(self, _):
        return self.soft, self.hard

    def setrlimit(self, _, limits):
        soft, hard = limits
        assert hard == self.hard  # a process that lowered it could never raise it again
        if soft > self.most or soft > self.hard != self.RLIM_INFINITY:
            raise ValueError("current limit exceeds maximum limit")
        self.soft = soft

    def open(self, _path, _flags):
        self.calls += 1
        if len(self.open_now) >= self.soft:
            raise OSError(errno.EMFILE, "Too many open files")
        number = next(n for n in range(self.soft) if n not in self.open_now)
        self.open_now.add(number)
        return number

    def close(self, number):
        self.open_now.remove(number)

    def others_open(self, files: int) -> set[int]:
        """Connections, say."""
        return {self.open("", 0) for _ in range(files)}

    def others_close(self, numbers) -> None:
        for number in list(numbers):
            self.close(number)

    def monotonic(self) -> float:
        return self.now


@pytest.fixture(autouse=True)
def files_as_they_were(monkeypatch):
    monkeypatch.setattr(open_files, "_kept_back", [])
    for name, value in {"_short": False, "_seen_at": float("-inf"), "_said_at": float("-inf"),
                        "_tried_at": float("-inf")}.items():
        monkeypatch.setattr(open_files, name, value)


@pytest.fixture
def system(monkeypatch):
    def with_limits(*limits, **more) -> System:
        system = System(*limits, **more)
        for name in ("os", "resource", "time"):
            monkeypatch.setattr(open_files, name, system)
        return system
    return with_limits


def _said(caplog) -> list[str]:
    return [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING]


@pytest.mark.parametrize("soft, hard, raised_to", [
    (1024, 524_288, 16_384),  # a systemd service
    (256, -1, WANTED),  # no hard limit
    (1024, 4096, 4096),
    (1_048_576, 1_048_576, 1_048_576),  # Docker: never lowered
    (-1, -1, -1),
], ids=str)
def test_the_soft_limit_is_raised_as_far_as_it_is_of_use(system, caplog, soft, hard, raised_to):
    machine = system(soft, hard)
    raise_limit(SHIPPED)
    assert (machine.soft, machine.hard) == (raised_to, hard) and _said(caplog) == []


def test_more_calls_in_flight_need_more_files(system, caplog):
    settings = SHIPPED.model_copy(update={"gateway_max_in_flight": 20_000})
    machine = system(1024, 1_048_576)
    raise_limit(settings)
    assert machine.soft == files_needed(settings) == NEEDED + 2 * (20_000 - 512) and _said(caplog) == []


def test_a_system_that_takes_less_than_the_hard_limit_says_gets_what_is_needed(system, caplog):
    """macOS: kern.maxfilesperproc counts, and the hard limit says there is none."""
    machine = system(256, -1, most=10_240)
    raise_limit(SHIPPED)
    assert machine.soft == NEEDED and _said(caplog) == []


@pytest.mark.parametrize("hard, most", [(1024, float("inf")), (-1, 1200)])
def test_a_limit_that_is_too_low_is_named_with_what_is_needed_and_why(system, caplog, hard, most):
    system(1024, hard, most=most)
    raise_limit(SHIPPED)
    [said] = _said(caplog)
    assert "may have 1024 files open" in said and f"it can need {NEEDED}: 2 for each of 512 calls" in said
    assert {"INFERROUTE_GATEWAY_MAX_IN_FLIGHT", "INFERROUTE_REDIS_MAX_CONNECTIONS", f"nofile={WANTED}"} <= \
        {word.strip("(),") for word in said.split()}


@pytest.mark.parametrize("limit", [NEEDED, WANTED])
def test_just_enough_is_enough(system, caplog, limit):
    caplog.set_level(logging.INFO, "inferroute")
    system(limit, limit)
    raise_limit(SHIPPED)
    assert caplog.records == []  # and nothing was raised


def test_a_real_process_raises_its_own_limit():
    code = "import resource; from app.core import open_files as o; from app.core.config import settings;" \
           "o.begin(settings); print(*resource.getrlimit(resource.RLIMIT_NOFILE))"
    done = subprocess.run(["/bin/sh", "-c", 'ulimit -Sn 256; exec "$0" -c "$1"', sys.executable, code], cwd=REPO,
                          capture_output=True, text=True, timeout=60)
    _, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    wanted = WANTED if hard == resource.RLIM_INFINITY else min(hard, WANTED)
    assert [int(number) for number in done.stdout.split()] == [wanted, hard]


def _raised(outer: BaseException, cause: BaseException | None = None, during: BaseException | None = None):
    outer.__cause__, outer.__context__ = cause, during
    return outer


EMFILE, ENFILE = OSError(errno.EMFILE, "Too many open files"), OSError(errno.ENFILE, "Too many open files in system")
REFUSED = ConnectionRefusedError(errno.ECONNREFUSED, "Connection refused")


@pytest.mark.parametrize("error, ours", [
    (EMFILE, True), (ENFILE, True), (REFUSED, False), (ValueError("24"), False),
    (_raised(ConnectionError("no"), cause=_raised(OSError("all failed"), during=EMFILE)), True),
    (_raised(ConnectionError("no"), cause=ExceptionGroup("both families", [REFUSED, EMFILE])), True),
    (_raised(ConnectionError("no"), cause=REFUSED), False),
])
def test_an_error_that_came_of_having_no_file_left_is_told_from_any_other(system, error, ours):
    system(1024)
    assert out_of_files(error) is ours


def test_errors_raised_for_each_other_end_somewhere(system):
    system(1024)
    first, second = ValueError("a"), ValueError("b")
    first.__context__, second.__context__ = second, first
    assert out_of_files(first) is False


def test_a_name_nobody_could_look_up_is_the_names_fault_unless_the_files_were_missing(system):
    """getaddrinfo opens files too, and with none left it says that it does not know the name: no number tells."""
    machine = system(1024)
    unknown = _raised(ConnectionError("no"), cause=socket.gaierror(8, "nodename nor servname provided, or not known"))
    connections = machine.others_open(1020)  # four are left, and a lookup needs no more
    assert not out_of_files(unknown)
    connections |= machine.others_open(1)
    assert out_of_files(unknown)
    machine.others_close(connections)  # free again by the time the error is looked at
    machine.now += 4.9
    assert out_of_files(unknown)
    machine.now += 0.2
    assert not out_of_files(unknown)
    assert len(machine.open_now) == 0  # it closed what it opened to see


def test_calls_are_refused_while_files_are_kept_for_saying_so(system, caplog):
    machine = system(1024)
    begin(SHIPPED)
    assert len(machine.open_now) == KEPT and room_for_a_call()
    caplog.clear()
    connections = machine.others_open(1024 - KEPT - 1)
    assert room_for_a_call()  # the last one is a call's too
    connections |= machine.others_open(1)
    assert not room_for_a_call()
    # Room to take a connection in and answer it, for a health check and for a scrape.
    assert 1024 - len(machine.open_now) == KEPT
    assert "No file left to open (EMFILE; this process may have 1024)" in _said(caplog)[0]
    answered = machine.others_open(KEPT // 2 + 1)
    assert not room_for_a_call()
    # Some are free, and half of the kept ones still are: one more call, and nobody says yet that it is over.
    machine.others_close(answered)
    machine.now += 1
    assert room_for_a_call() and len(_said(caplog)) == 1
    machine.others_close([connections.pop() for _ in range(KEPT)])
    machine.now += 1
    assert room_for_a_call() and 1024 - len(machine.open_now) == KEPT  # and as many kept back as before
    assert ["No file left" in line for line in _said(caplog)] == [True, False]


def test_a_shortage_right_after_another_is_the_log_s_last_word(system, caplog):
    """For up to a minute it was "There are files to open again", with every call refused."""
    machine = system(1024)
    begin(SHIPPED)
    caplog.clear()
    for _ in range(2):
        connections = machine.others_open(1024 - KEPT)
        assert not room_for_a_call()
        machine.others_close(connections)
        machine.now += 1
        assert room_for_a_call()
    machine.others_open(1024 - KEPT)
    assert not room_for_a_call()
    assert ["No file left" in line for line in _said(caplog)] == [True, False, True, False, True]


def test_an_end_that_another_thread_took_the_files_of_is_none(system, monkeypatch, caplog):
    machine = system(1024)
    begin(SHIPPED)
    caplog.clear()
    connections = machine.others_open(1024 - KEPT)
    assert not room_for_a_call()
    machine.others_close(connections)
    machine.now += 1

    def taken_at_once(files):
        machine.others_open(1024 - len(machine.open_now))
        return True

    monkeypatch.setattr(open_files, "_can_open", taken_at_once)
    room_for_a_call()
    assert open_files._short and ["No file left" in line for line in _said(caplog)] == [True]


def test_a_machine_without_dev_null_refuses_no_call(system, caplog):
    machine = system(1024)
    machine.open = lambda *_: os.open("/no/such/file", os.O_RDONLY)
    begin(SHIPPED)
    assert room_for_a_call() and not open_files._short and "No file left" not in " ".join(_said(caplog))


def test_a_shortage_that_lasts_costs_few_looks_for_its_end(system):
    """960 idle connections of 1,024: each call that finds a place is served, and looks once."""
    machine = system(1024)
    begin(SHIPPED)
    connections = machine.others_open(1024 - KEPT)
    assert not room_for_a_call()
    machine.others_close([connections.pop() for _ in range(8)])
    before = machine.calls
    assert all(room_for_a_call() for _ in range(100))
    assert machine.calls - before < 100 * (KEPT // 2) + 2 * KEPT


def test_a_shortage_is_logged_once_a_minute(system, caplog):
    machine = system(256)
    for _ in range(59):
        out_of_files(EMFILE)
        machine.now += 1
    assert len(_said(caplog)) == 1
    machine.now += 1
    out_of_files(EMFILE)
    assert len(_said(caplog)) == 2


@pytest.mark.parametrize("limit, kept", [(256, 8), (1024, KEPT), (16_384, RESERVE), (1_048_576, RESERVE)])
def test_what_is_kept_back_is_little_enough_for_the_page_at_95_percent(system, limit, kept):
    machine = system(limit)
    begin(SHIPPED)
    assert len(machine.open_now) == kept < 0.05 * limit


def test_what_is_kept_back_goes_by_what_the_process_has_and_not_by_what_it_was_promised(system):
    machine = system(1024, -1, most=1200)  # macOS, asked for more than it gives
    begin(SHIPPED)
    assert len(machine.open_now) == KEPT


def test_a_process_that_starts_with_no_file_left_lets_calls_in_once_there_are_some(system):
    machine = system(256)
    connections = machine.others_open(254)
    begin(SHIPPED)
    assert len(machine.open_now) == 254  # the two it got are given up at once
    assert not room_for_a_call()
    machine.others_close(connections)
    machine.now += 1
    assert room_for_a_call() and len(machine.open_now) == 8


@pytest.mark.asyncio
async def test_a_shortage_that_no_call_comes_in_to_find_is_found(system, monkeypatch, caplog):
    """The event loop closes a connection it has no file for, and tells nobody: callers saw resets, the log nothing."""
    machine = system(1024)
    begin(SHIPPED)
    machine.others_open(1024 - KEPT)
    caplog.clear()
    monkeypatch.setattr(open_files, "LOOK_EVERY_S", 0)
    watch = asyncio.create_task(open_files.watch())
    async with asyncio.timeout(30):
        while not open_files._short:  # noqa: ASYNC110 - no event to wait on
            await asyncio.sleep(0)
    watch.cancel()
    assert "No file left" in _said(caplog)[0]
