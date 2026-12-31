"""A slow disk holds up the calls that wait for it, and nothing else (PERF-NEW-FSYNC).

Each provider call syncs its attempt line before the provider is called and
its usage row before the reply goes out. Both syncs ran on the event loop:
with a 10 ms disk the whole process served 20 calls a second, and no other
request moved meanwhile. A thread now writes the lines, one sync for every
call that waits.

No test here measures time: the disk is held until the test lets go of it,
and what must happen meanwhile either does or never will.
"""
import asyncio
import errno
import json
import os
import signal
import subprocess
import sys
import textwrap
import threading
from pathlib import Path

import pytest

from app.gateway import routes, usage_writer
from app.gateway.attempt_journal import AttemptJournal, journal_glob, open_attempts
from app.gateway.billing_context import BillingContext
from app.gateway.group_commit import GroupCommit, on_disk, write_lines
from app.gateway.usage_outbox import UsageOutbox
from app.gateway.usage_row import UsageRow
from tests.gateway.app_harness import reply
from tests.gateway.test_attempt_journal import UniqueRowsDB, _attempt
from tests.gateway.test_call_deadline import CHAT, _call_and_leave

REAL_LOG_USAGE = routes._log_usage  # the harness captures rows instead; these tests need the real writer
GIVE_UP_S = 20  # only a sync that holds the event loop itself is ever waited for this long


class HeldDisk:
    """os.fsync, held for the writer thread called `name` until let_go()."""

    def __init__(self, monkeypatch, name: str):
        self.name = name
        self.syncs = 0
        self.syncing = threading.Event()
        self.held_the_loop = False
        self._released = threading.Event()
        self._sync = os.fsync
        monkeypatch.setattr(os, "fsync", self.fsync)

    def fsync(self, fd: int) -> None:
        on_the_loop = threading.current_thread() is threading.main_thread()
        if on_the_loop or threading.current_thread().name.startswith(self.name):
            self.syncs += 1
            self.syncing.set()
            if on_the_loop:
                self.held_the_loop = True
            elif not self._released.wait(GIVE_UP_S):
                raise AssertionError("the disk was never let go")
        self._sync(fd)

    def let_go(self) -> None:
        self._released.set()


async def _until(condition) -> None:
    for _ in range(1000):
        if condition():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("never happened")


@pytest.fixture
def disk_for(monkeypatch):
    disks = []

    def hold(name: str) -> HeldDisk:
        disks.append(HeldDisk(monkeypatch, name))
        return disks[-1]

    yield hold
    for disk in disks:
        disk.let_go()


@pytest.fixture
def real_rows(harness, monkeypatch):
    """The harness with the real usage writer, and a usage_log to look into."""
    monkeypatch.setattr(routes, "_log_usage", REAL_LOG_USAGE)
    monkeypatch.setattr(usage_writer, "db", UniqueRowsDB())
    harness.keys_mode()
    return harness


# -- the calls -------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_call_waits_for_its_attempt_line_and_no_other_request_does(real_rows, disk_for):
    provider = real_rows.sonnet(reply())
    key = await real_rows.issue("acme")
    disk = disk_for("attempt-journal")

    call = asyncio.create_task(real_rows.chat(key))
    await _until(disk.syncing.is_set)
    other = await real_rows.request("GET", "/v1/health/live")

    assert other.status_code == 200 and not disk.held_the_loop
    assert provider.requests == [] and not call.done()  # nothing is asked of the provider before the line is safe
    disk.let_go()
    assert (await call).status_code == 200 and len(provider.requests) == 1


@pytest.mark.asyncio
async def test_a_reply_waits_for_its_usage_row_while_other_calls_reach_their_provider(real_rows, disk_for):
    provider = real_rows.sonnet(reply(), reply())
    key = await real_rows.issue("acme")
    disk = disk_for("usage-outbox")

    first = asyncio.create_task(real_rows.chat(key))
    await _until(disk.syncing.is_set)
    second = asyncio.create_task(real_rows.chat(key))
    await _until(lambda: len(provider.requests) == 2)

    assert not disk.held_the_loop and not first.done() and not second.done()
    disk.let_go()
    assert [r.status_code for r in await asyncio.gather(first, second)] == [200, 200]


@pytest.mark.asyncio
async def test_the_calls_that_wait_share_one_sync(real_rows, disk_for):
    provider = real_rows.sonnet(*[reply() for _ in range(11)])
    key = await real_rows.issue("acme")
    journal = usage_writer._outbox.attempts
    await on_disk(journal.begin_soon(_attempt("warm")))  # the file's own creation syncs too: not counted here
    disk = disk_for("attempt-journal")

    first = asyncio.create_task(real_rows.chat(key))
    await _until(disk.syncing.is_set)
    rest = [asyncio.create_task(real_rows.chat(key)) for _ in range(10)]
    await _until(lambda: len(journal._open) == 12)
    disk.let_go()
    replies = await asyncio.gather(first, *rest)

    assert [r.status_code for r in replies] == [200] * 11 and len(provider.requests) == 11
    assert disk.syncs == 2  # the first call's, then one for the ten that came meanwhile


# -- giving up while the disk works ----------------------------------------------


def _billing(journal: AttemptJournal) -> BillingContext:
    return BillingContext("t1", None, "r1", "trace", "claude-sonnet-5-5", {}, journal=journal)


@pytest.mark.asyncio
async def test_a_call_cancelled_while_it_waits_for_the_disk_leaves_no_open_attempt(disk_for, tmp_path):
    journal = AttemptJournal(tmp_path / "outbox.jsonl")
    disk = disk_for("attempt-journal")
    waiting = asyncio.create_task(_billing(journal).begin("anthropic", "claude-sonnet-5-5", 0.1))
    await _until(disk.syncing.is_set)

    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting
    disk.let_go()
    journal.flush()

    begun, ended = [json.loads(line) for line in journal.path.read_text().splitlines()]
    assert begun["begin"]["row_id"] == ended["end"]  # a crash after this bills nothing: the provider was never called
    journal.close()


@pytest.mark.asyncio
async def test_a_client_that_leaves_while_the_attempt_line_is_synced_cancels_its_call_for_free(real_rows, disk_for):
    provider = real_rows.sonnet(reply())
    key = await real_rows.issue("acme")
    disk = disk_for("attempt-journal")
    leave = asyncio.Event()
    call = asyncio.create_task(_call_and_leave(key, CHAT, leave))
    await _until(disk.syncing.is_set)

    leave.set()
    sent = await call  # while the disk still works: nobody waits for it any more
    disk.let_go()
    journal = usage_writer._outbox.attempts
    journal.flush()
    await usage_writer.flush_usage()

    assert sent[0]["status"] == 499 and (b"x-inferroute-billed", b"no") in sent[0]["headers"]
    assert provider.requests == [] and usage_writer.db.rows == []
    assert open_attempts(journal.path) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("disk_refuses", [False, True])
async def test_a_row_whose_call_is_cancelled_during_the_sync_is_still_kept(monkeypatch, disk_for, disk_refuses):
    db = UniqueRowsDB()
    monkeypatch.setattr(usage_writer, "db", db)
    disk = disk_for("usage-outbox")
    if disk_refuses:
        def refuse(fd):
            disk.fsync(fd)
            raise OSError(errno.ENOSPC, "No space left on device")
        monkeypatch.setattr(os, "fsync", refuse)
    recording = asyncio.create_task(usage_writer._record(UsageRow("t1", "anthropic", "claude-sonnet-5-5", 100, 10, cost_usd=0.0003)))
    await _until(disk.syncing.is_set)

    recording.cancel()
    with pytest.raises(asyncio.CancelledError):
        await recording
    disk.let_go()
    await usage_writer._rows_kept()
    monkeypatch.setattr(os, "fsync", disk.fsync)
    await usage_writer.replay_usage_outbox()

    assert len(db.rows) == 1


@pytest.mark.asyncio
async def test_a_replay_cancelled_while_it_claims_keeps_its_lock_until_the_claim_is_made(monkeypatch, tmp_path):
    outbox = UsageOutbox(tmp_path / "outbox.jsonl")
    outbox.append({"n": 1})
    claiming, go_on, claim = threading.Event(), threading.Event(), outbox._claim

    def slow_claim():
        claiming.set()
        assert go_on.wait(GIVE_UP_S)
        return claim()

    async def insert(rows):
        raise AssertionError("cancelled before any row was written")

    monkeypatch.setattr(outbox, "_claim", slow_claim)
    replay = asyncio.create_task(outbox.replay(insert))
    await _until(claiming.is_set)
    replay.cancel()
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert not replay.done()
    go_on.set()
    with pytest.raises(asyncio.CancelledError):
        await replay
    assert outbox.pending()  # the claim waits for the next pass


# -- the writer itself -------------------------------------------------------------


def test_a_group_the_disk_refuses_is_refused_to_every_call_in_it_and_the_next_one_goes_on():
    written, refuse, started, go_on = [], [True], threading.Event(), threading.Event()

    def write(items):
        started.set()
        assert go_on.wait(GIVE_UP_S)
        if len(items) > 1 and refuse.pop():
            raise OSError(errno.ENOSPC, "No space left on device")
        written.append(items)

    commits = GroupCommit(write, "test")
    first = commits.submit("a")
    assert started.wait(GIVE_UP_S)
    group = [commits.submit("b"), commits.submit("c")]
    go_on.set()
    assert first.result(GIVE_UP_S) is None
    assert [type(f.exception(GIVE_UP_S)) for f in group] == [OSError, OSError]
    commits.submit("d").result(GIVE_UP_S)
    assert written == [["a"], ["d"]]


def test_lines_are_written_in_the_order_they_were_handed_over():
    written = []
    commits = GroupCommit(written.extend, "test")
    for n in range(500):
        commits.submit(n)
    commits.flush()
    assert written == list(range(500))


class _FillsUp:
    """An unbuffered file on a disk with room for `room` more bytes."""

    def __init__(self, file, room: int):
        self.file, self.room = file, room

    def write(self, data) -> int:
        if self.room == 0:
            raise OSError(errno.ENOSPC, "No space left on device")
        n = self.file.write(bytes(data)[:self.room])
        self.room -= n
        return n

    def __getattr__(self, name):
        return getattr(self.file, name)


def test_a_write_that_failed_part_way_leaves_no_torn_line_for_the_next_one_to_be_joined_to(tmp_path):
    path = tmp_path / "lines"
    with open(path, "ab", buffering=0) as f:
        write_lines(f, ["one"], sync=True)
        with pytest.raises(OSError):
            write_lines(_FillsUp(f, 5), ["two", "three"], sync=True)
        write_lines(f, ["four"], sync=True)
    assert path.read_text() == "one\nfour\n"


def test_an_attempt_the_disk_refused_is_ended_without_a_line(monkeypatch, tmp_path, caplog):
    journal = AttemptJournal(tmp_path / "outbox.jsonl")
    journal.begin(_attempt("kept"))
    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", lambda fd: (_ for _ in ()).throw(OSError(errno.ENOSPC, "No space left on device")))
        with pytest.raises(OSError):
            journal.begin(_attempt("refused"))
    journal.end("refused")
    journal.end("kept")
    journal.flush()
    lines = [json.loads(line) for line in journal.path.read_text().splitlines()]
    assert [list(line) for line in lines] == [["begin"], ["end"]] and lines[1]["end"] == "kept"
    assert caplog.records == []
    journal.close()


# -- kill -9 -------------------------------------------------------------------------


_BUSY_CHILD = textwrap.dedent('''
    """Serve 40 chat calls at once; the 15th to reach the provider kills this process (SIGKILL)."""
    import asyncio, os, signal, sys
    from pathlib import Path

    from app.gateway import usage_writer
    from app.gateway.usage_outbox import UsageOutbox
    from tests.gateway.app_harness import FakeAdapter, Harness

    class Plain:
        def setattr(self, obj, name, value):
            setattr(obj, name, value)

    seen = os.open(sys.argv[3], os.O_CREAT | os.O_APPEND | os.O_WRONLY)

    class DiesWhenBusy(FakeAdapter):
        calls = 0

        async def complete(self, request, extra_headers=None):
            os.write(seen, (request.messages[-1].content + "\\n").encode())
            DiesWhenBusy.calls += 1
            if DiesWhenBusy.calls == 15:
                os.kill(os.getpid(), signal.SIGKILL)
            await asyncio.Event().wait()

    async def main():
        harness = Harness(Plain(), Path(sys.argv[1]))
        usage_writer._outbox = UsageOutbox(sys.argv[2])
        harness.keys_mode()
        harness.providers(anthropic=("claude-sonnet-5-5", ("claude-*",), DiesWhenBusy()))
        key = await harness.issue("acme")
        await asyncio.gather(*(
            harness.chat(key, messages=[{"role": "user", "content": f"run-{n}"}], metadata={"run": f"run-{n}"})
            for n in range(40)))

    asyncio.run(main())
''')


def test_every_call_a_killed_busy_process_had_at_a_provider_left_its_attempt_line(tmp_path):
    outbox_path, seen = tmp_path / "usage_outbox.jsonl", tmp_path / "seen"
    script = tmp_path / "dies_when_busy.py"
    script.write_text(_BUSY_CHILD)
    root = Path(__file__).resolve().parents[2]
    env = {"PATH": os.environ.get("PATH", ""), "PYTHONPATH": str(root), "PYTHONDONTWRITEBYTECODE": "1",
           "INFERROUTE_REDIS_URL": "redis://127.0.0.1:1/0", "INFERROUTE_TRACING_ENABLED": "false",
           "INFERROUTE_USAGE_OUTBOX_PATH": str(outbox_path),
           "INFERROUTE_KEY_STORE_PATH": str(tmp_path / "child-keys.json")}
    child = subprocess.run([sys.executable, str(script), str(tmp_path), str(outbox_path), str(seen)], cwd=tmp_path,
                           env=env, capture_output=True, text=True, timeout=120)
    assert child.returncode == -signal.SIGKILL, child.stderr[-2000:]

    [journal] = tmp_path.glob(journal_glob(outbox_path))
    begun = {json.loads(line)["begin"]["metadata"]["run"] for line in journal.read_text().splitlines()}
    at_the_provider = seen.read_text().split()
    assert len(at_the_provider) == 15 and set(at_the_provider) <= begun
