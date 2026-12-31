"""A provider call leaves a usage row even when its process dies during it (OP-06).

Before each provider call an attempt line goes to the process's journal,
fsynced, with the row id the call's row will carry. A later pass of the
writer bills the open attempts of a process that is gone as
attempt:interrupted rows (at the attempt's bound, cost_status unconfirmed),
after every row that process left in the outbox, so a call whose row did
reach usage_log is never billed twice.
"""
import asyncio
import errno
import json
import os
import subprocess
import sys
import textwrap
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime
from pathlib import Path

import asyncpg
import pytest
from prometheus_client import CollectorRegistry, generate_latest

from app.core.config import settings
from app.core.database import USAGE_ROW_ID_INDEX
from app.gateway import attempt_journal, routes, usage_writer
from app.gateway.attempt_journal import COMPACT_AT_BYTES, AttemptJournal, dead_journals, journal_glob, take_orphans
from app.gateway.usage_outbox import UsageOutbox, Waiting
from app.observability.outbox_gauge import PENDING_BYTES, register_outbox_gauge
from tests.gateway.app_harness import FakeAdapter, reply

REAL_LOG_USAGE = routes._log_usage  # the harness captures rows instead; these tests need the real writer

ROW_ID = "6f1c2b9e-1d0a-4c55-9a3e-2b7d4e8f0a11"


class UniqueRowsDB:
    """A usage_log that refuses a row_id it has, as idx_usage_log_row_id does. Optionally refuses batches."""

    def __init__(self, batches_fail: bool = False):
        self.rows: list[tuple] = []
        self.batches_fail = batches_fail

    def _insert(self, args) -> None:
        if any(row[19] == args[19] for row in self.rows):
            error = asyncpg.UniqueViolationError("duplicate key value violates unique constraint")
            error.constraint_name = USAGE_ROW_ID_INDEX
            raise error
        self.rows.append(tuple(args))

    async def get_pool(self):
        db = self

        class Conn:
            async def execute(self, sql, *args):
                db._insert(args)

            async def executemany(self, sql, many):
                if db.batches_fail:
                    raise ConnectionResetError("the connection dropped")
                for args in many:
                    if any(row[19] == args[19] for row in db.rows):
                        db._insert(args)  # raises: the batch is undone
                db.rows.extend(tuple(args) for args in many)

        class Pool:
            @asynccontextmanager
            async def acquire(self):
                yield Conn()
        return Pool()


def _journals(outbox) -> list[Path]:
    return sorted(outbox.path.parent.glob(journal_glob(outbox.path)))


def _dead_journal(outbox, *attempts: dict, ended: tuple[str, ...] = ()) -> Path:
    """A journal as a process that died left it: nobody holds its lock."""
    path = outbox.path.with_name(f"{outbox.path.name}.attempts.99999.1")
    lines = [json.dumps({"begin": attempt}) for attempt in attempts] + [json.dumps({"end": e}) for e in ended]
    path.write_text("".join(line + "\n" for line in lines) + '{"begin": {"row_id": "torn')  # the crash's torn line
    return path


def _attempt(row_id: str = ROW_ID, **fields) -> dict:
    return {"row_id": row_id, "tenant_id": "t_1", "key_id": "key_1", "request_id": "req_dead", "trace_id": "tr_1",
            "requested_model": "claude-sonnet-5-5", "metadata": {"campaign": "q4"}, "provider": "anthropic",
            "model": "claude-sonnet-5-5", "bound_usd": 0.42, "created_at": "2026-12-26T08:00:00+00:00", **fields}


def _kept_row(outbox, row_id: str, routing_decision: str = "direct") -> None:
    """The row a process appended for its call before it died."""
    row = usage_writer.UsageRow(tenant_id="t_1", provider="anthropic", model="claude-sonnet-5-5", input_tokens=100,
                          output_tokens=10, cost_usd=0.0003, routing_decision=routing_decision, row_id=row_id)
    outbox.append({"row": row.to_outbox(), "created_at": "2026-12-26T08:00:01+00:00"})


@pytest.mark.asyncio
async def test_an_attempt_line_is_on_disk_while_the_provider_has_the_call(harness, monkeypatch):
    monkeypatch.setattr(routes, "_log_usage", REAL_LOG_USAGE)
    db = UniqueRowsDB()
    monkeypatch.setattr(usage_writer, "db", db)
    seen: list[dict] = []

    class Watching(FakeAdapter):
        async def complete(self, request, extra_headers=None):
            [journal] = _journals(usage_writer._outbox)
            seen.extend(json.loads(line) for line in journal.read_text().splitlines())
            return await super().complete(request, extra_headers)

    harness.providers(anthropic=("claude-sonnet-5-5", ("claude-*",), Watching(reply())))
    harness.keys_mode()
    key = await harness.issue()
    assert (await harness.chat(key, metadata={"campaign": "q4"})).status_code == 200

    [begun] = [entry["begin"] for entry in seen]
    assert (begun["provider"], begun["model"], begun["metadata"]) == ("anthropic", "claude-sonnet-5-5",
                                                                       {"campaign": "q4"})
    assert begun["bound_usd"] > 0 and begun["request_id"]
    await usage_writer.flush_usage()
    [row] = db.rows
    assert row[19] == begun["row_id"]  # the call's row carries the attempt's id
    # And the attempt is closed once its row is safe: a crash now bills nothing more.
    [journal] = _journals(usage_writer._outbox)
    assert json.loads(journal.read_text().splitlines()[-1]) == {"end": begun["row_id"]}
    assert not usage_writer._outbox.attempts.is_open(begun["row_id"])


@pytest.mark.asyncio
async def test_a_call_whose_process_died_is_billed_at_its_bound_and_marked_unconfirmed(monkeypatch, outbox):
    db = UniqueRowsDB()
    monkeypatch.setattr(usage_writer, "db", db)
    journal = _dead_journal(outbox, _attempt(), _attempt("0d4a3f6e-2b1c-4e8d-9f7a-5c6b7d8e9f00"),
                            ended=("0d4a3f6e-2b1c-4e8d-9f7a-5c6b7d8e9f00",))

    assert await usage_writer.replay_usage_outbox() == 1

    [row] = db.rows
    assert (row[0], row[1], row[2], row[3], row[4]) == ("t_1", "anthropic", "claude-sonnet-5-5", 0, 0)
    assert (row[6], row[8], row[20]) == (0.42, "attempt:interrupted", "unconfirmed")  # its bound, unconfirmed
    assert (row[10], row[11], row[12], json.loads(row[16]), row[19]) == (
        "req_dead", "key_1", "claude-sonnet-5-5", {"campaign": "q4"}, ROW_ID)
    assert row[-1].isoformat() == "2026-12-26T08:00:00+00:00"  # billed in the period the call was made in
    assert not journal.exists()


@contextmanager
def _locked(path: Path):
    import fcntl
    with open(path, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


@pytest.mark.asyncio
async def test_the_journal_of_a_living_process_is_left_alone(monkeypatch, outbox):
    db = UniqueRowsDB()
    monkeypatch.setattr(usage_writer, "db", db)
    journal = _dead_journal(outbox, _attempt())
    with _locked(journal):  # its process holds the lock: the call may still be running
        await usage_writer.replay_usage_outbox()
    assert db.rows == [] and journal.exists()


@pytest.mark.asyncio
async def test_a_call_whose_row_reached_the_outbox_is_billed_once_at_its_true_cost(monkeypatch, outbox):
    # The process appended the row, then died before its end line: the row wins, not the bound.
    db = UniqueRowsDB()
    monkeypatch.setattr(usage_writer, "db", db)
    _dead_journal(outbox, _attempt())
    _kept_row(outbox, ROW_ID)

    await usage_writer.replay_usage_outbox()

    [row] = db.rows
    assert (row[8], row[6], row[19]) == ("direct", 0.0003, ROW_ID)


@pytest.mark.asyncio
async def test_open_attempts_wait_until_every_row_their_process_left_is_written(monkeypatch, outbox):
    # Billed first, the bound would take the row id, and the call's own row would be refused.
    flaky = UniqueRowsDB(batches_fail=True)
    monkeypatch.setattr(usage_writer, "db", flaky)
    journal = _dead_journal(outbox, _attempt())
    _kept_row(outbox, ROW_ID)

    await usage_writer.replay_usage_outbox()
    assert flaky.rows == [] and journal.exists()  # the outbox's rows did not go in: nothing is billed yet

    flaky.batches_fail = False
    await usage_writer.replay_usage_outbox()
    [row] = flaky.rows
    assert row[8] == "direct" and not journal.exists()


_CHILD = textwrap.dedent('''
    """Serve one chat call whose provider kills this process (SIGKILL) while it has the call."""
    import asyncio, os, signal, sys
    from pathlib import Path

    from app.gateway import routes, usage_writer
    from app.gateway.usage_outbox import UsageOutbox
    from tests.gateway.app_harness import FakeAdapter, Harness

    class Plain:
        def setattr(self, obj, name, value):
            setattr(obj, name, value)

    class DiesMidCall(FakeAdapter):
        async def complete(self, request, extra_headers=None):
            os.kill(os.getpid(), signal.SIGKILL)

    async def main():
        real_log_usage = routes._log_usage
        harness = Harness(Plain(), Path(sys.argv[1]))
        routes._log_usage = real_log_usage
        usage_writer._outbox = UsageOutbox(sys.argv[2])
        harness.keys_mode()
        harness.providers(anthropic=("claude-sonnet-5-5", ("claude-*",), DiesMidCall()))
        key = await harness.issue("acme")
        await harness.chat(key, metadata={"run": "r1"})

    asyncio.run(main())
''')


def _run_dying_child(outbox_path: Path, tmp_path: Path) -> subprocess.CompletedProcess:
    script = tmp_path / "dies_mid_call.py"
    script.write_text(_CHILD)
    root = Path(__file__).resolve().parents[2]
    env = {"PATH": os.environ.get("PATH", ""), "PYTHONPATH": str(root), "PYTHONDONTWRITEBYTECODE": "1",
           "INFERROUTE_REDIS_URL": "redis://127.0.0.1:1/0", "INFERROUTE_TRACING_ENABLED": "false",
           "INFERROUTE_USAGE_OUTBOX_PATH": str(outbox_path),
           "INFERROUTE_KEY_STORE_PATH": str(tmp_path / "child-keys.json")}
    return subprocess.run([sys.executable, str(script), str(tmp_path), str(outbox_path)], cwd=tmp_path, env=env,
                          capture_output=True, text=True, timeout=60)


@pytest.mark.asyncio
async def test_a_process_killed_during_a_call_leaves_a_row_for_it(monkeypatch, outbox, tmp_path):
    child = _run_dying_child(outbox.path, tmp_path)
    assert child.returncode == -9, child.stderr[-2000:]

    db = UniqueRowsDB()
    monkeypatch.setattr(usage_writer, "db", db)
    await usage_writer.replay_usage_outbox()

    [row] = db.rows
    assert (row[8], row[20], row[12], json.loads(row[16])) == (
        "attempt:interrupted", "unconfirmed", "claude-sonnet-5-5", {"run": "r1"})
    assert row[6] > 0  # billed at the attempt's bound: never free
    assert _journals(outbox) == []


@pytest.mark.asyncio
async def test_an_attempt_that_failed_before_reaching_the_provider_is_closed(harness, monkeypatch):
    # A refusal, or a cancel while it waited for a pooled connection: nothing to bill after a crash either.
    from app.adapters.errors import ProviderError
    monkeypatch.setattr(usage_writer, "db", UniqueRowsDB())

    class NeverSent(FakeAdapter):
        async def complete(self, request, extra_headers=None):
            raise asyncio.CancelledError()

    harness.providers(anthropic=("claude-sonnet-5-5", ("claude-*",), FakeAdapter(
        ProviderError.unavailable("anthropic", "connection refused"))))
    harness.keys_mode()
    key = await harness.issue()
    await harness.chat(key)
    journal = usage_writer._outbox.attempts
    assert journal.path is not None and not journal._open

    harness.providers(anthropic=("claude-sonnet-5-5", ("claude-*",), NeverSent()))
    try:
        await harness.chat(key)
    except BaseException:  # the cancel, however the app's middleware hands it on
        pass
    assert not journal._open  # closed by the sweep after the request's billable attempts were booked


@pytest.fixture
def outbox(monkeypatch, tmp_path):
    return usage_writer._outbox  # tests/conftest.py gives each test its own


def _a_call(row_id: str) -> dict:
    return _attempt(row_id, request_id="req_" + "r" * 28, trace_id="t" * 32)


def test_a_busy_journal_stays_small_with_calls_always_in_flight(tmp_path):
    # Two calls in flight at every moment: the journal is never empty of open attempts.
    journal = AttemptJournal(tmp_path / "outbox.jsonl")
    previous = None
    for n in range(3000):  # about 1 MB of lines, uncompacted
        journal.begin(_a_call(f"00000000-0000-4000-8000-{n:012d}"))
        if previous is not None:
            journal.end(previous)
        previous = f"00000000-0000-4000-8000-{n:012d}"
    assert journal.path.stat().st_size < COMPACT_AT_BYTES + 4096

    # Compacted, it still holds the call in flight, and nobody else can take it.
    assert take_orphans(tmp_path / "outbox.jsonl", None) == []
    journal.close()
    [orphan] = take_orphans(tmp_path / "outbox.jsonl", None)
    assert [attempt["row_id"] for attempt in orphan.open_attempts()] == [previous]
    orphan.release()


def test_open_attempts_bigger_than_the_threshold_do_not_compact_at_every_call(monkeypatch, tmp_path):
    # The open set alone is past the threshold (many long streams, or big metadata): a fixed
    # threshold rewrote and fsynced every open attempt at each call's end, on the event loop.
    monkeypatch.setattr(attempt_journal, "COMPACT_AT_BYTES", 8 * 1024)
    journal = AttemptJournal(tmp_path / "outbox.jsonl")
    compactions = 0
    real_compact = journal._compact

    def counted_compact() -> None:
        nonlocal compactions
        compactions += 1
        real_compact()

    monkeypatch.setattr(journal, "_compact", counted_compact)
    in_flight = [f"00000000-0000-4000-8000-{n:012d}" for n in range(60)]  # about 12 KiB of begin lines
    for row_id in in_flight:
        journal.begin(_a_call(row_id))
    open_bytes = journal.path.stat().st_size
    assert open_bytes > attempt_journal.COMPACT_AT_BYTES
    calls, largest = 600, 0
    for n in range(60, 60 + calls):  # steady state: one call ends as the next begins
        journal.end(in_flight.pop(0))
        in_flight.append(f"00000000-0000-4000-8000-{n:012d}")
        journal.begin(_a_call(in_flight[-1]))
        largest = max(largest, journal.path.stat().st_size)
    assert compactions <= calls // 20  # amortised: about one rewrite per open set's worth of new lines
    assert largest <= 2 * open_bytes + 1024  # and the file stays within about twice the open set

    journal.close()
    [orphan] = take_orphans(tmp_path / "outbox.jsonl", None)
    assert [attempt["row_id"] for attempt in orphan.open_attempts()] == in_flight
    orphan.release()


def test_a_replay_that_opened_a_journal_just_before_it_was_compacted_does_not_take_it(monkeypatch, tmp_path):
    journal = AttemptJournal(tmp_path / "outbox.jsonl")
    journal.begin(_a_call(ROW_ID))
    real_open = open

    def compacted_right_after(path, *args, **kwargs):
        handle = real_open(path, *args, **kwargs)
        if Path(path) == journal.path:
            journal._compact()  # the living process rewrites it between the replay's open and its flock
        return handle

    monkeypatch.setattr(attempt_journal, "open", compacted_right_after, raising=False)
    assert take_orphans(tmp_path / "outbox.jsonl", None) == []
    monkeypatch.undo()
    assert journal.is_open(ROW_ID) and journal.path.exists()
    journal.close()


def test_a_journal_is_never_seen_before_it_is_locked(monkeypatch, tmp_path):
    taken: list = []
    real_open = open

    def a_replay_right_after(path, *args, **kwargs):
        handle = real_open(path, *args, **kwargs)
        if ".attempts." in str(path) and not taken:
            taken.append(take_orphans(tmp_path / "outbox.jsonl", None))  # another process's replay, here
        return handle

    monkeypatch.setattr(attempt_journal, "open", a_replay_right_after, raising=False)
    journal = AttemptJournal(tmp_path / "outbox.jsonl")
    journal.begin(_a_call(ROW_ID))  # raised BlockingIOError when the replay had locked it first
    monkeypatch.undo()
    assert taken == [[]]
    assert journal.path.exists() and journal.is_open(ROW_ID)
    journal.close()


class _Killed(BaseException):
    """The process dies here."""


@pytest.mark.asyncio
async def test_a_call_two_models_billed_for_is_kept_whole_or_its_attempt_stays_open(monkeypatch, outbox):
    # A server-side fallback is a row per model. Each row used to be its own outbox write, and the call's
    # attempt was closed by the first: a crash before the second write lost that model's part.
    from app.gateway.models import InferRouteUsage
    from app.routing.pricing import CallCost, PricedPart
    from app.core.database import DatabaseUnavailable
    monkeypatch.setattr(routes, "_log_usage", REAL_LOG_USAGE)

    class Away:
        async def get_pool(self):
            raise DatabaseUnavailable("backing off")  # the rows stay in the outbox, to be read

    monkeypatch.setattr(usage_writer, "db", Away())
    outbox.attempts.begin(_attempt(ROW_ID))
    real_append, writes = outbox._append_lines, []

    def killed_at_the_second_write(lines):
        writes.append(lines)
        if len(writes) == 2:
            raise _Killed()
        real_append(lines)

    monkeypatch.setattr(outbox, "_append_lines", killed_at_the_second_write)
    parts = [PricedPart("claude-sonnet-5-5", InferRouteUsage(input_tokens=100, output_tokens=0), 0.0003),
             PricedPart("claude-sonnet-5", InferRouteUsage(input_tokens=100, output_tokens=20), 0.0006)]
    try:
        await routes._log_call(parts, InferRouteUsage(input_tokens=200, output_tokens=20), CallCost(0.0009, "priced"),
                               tenant_id="t_1", provider="anthropic", model="claude-sonnet-5", row_id=ROW_ID,
                               charged_usd=0.0009, routing_decision="direct")
    except _Killed:
        pass
    await usage_writer._writer.stop()

    kept = [json.loads(line)["row"] for line in outbox.path.read_text().splitlines()]
    assert [row["part"] for row in kept] == [0, 1]  # both, in one write
    assert kept[0]["row_id"] == ROW_ID and kept[1]["row_id"] != ROW_ID
    assert not outbox.attempts.is_open(ROW_ID)


# -- Postgres away when the process that takes over starts (RUN-P6) ----------------


class PostgresAwayAtFirst(UniqueRowsDB):
    """Refuses connections until `up` is set."""

    def __init__(self):
        super().__init__()
        self.up = False
        self.refused = 0

    async def get_pool(self):
        if not self.up:
            self.refused += 1
            raise ConnectionRefusedError("Postgres is away")
        return await super().get_pool()


async def _until(condition) -> None:
    for _ in range(1000):
        if condition():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("never happened")


@pytest.mark.asyncio
async def test_an_idle_instance_bills_a_dead_processes_calls_once_postgres_answers(monkeypatch, outbox):
    """Its first pass, at startup, found Postgres away: no row waits in the outbox, and no call comes in to start another."""
    db = PostgresAwayAtFirst()
    monkeypatch.setattr(usage_writer, "db", db)
    monkeypatch.setattr(settings, "usage_writer_retry_s", 0.01)
    journal = _dead_journal(outbox, _attempt())

    usage_writer.start_usage_replay()
    await _until(lambda: db.refused >= 2)
    db.up = True
    await _until(lambda: not journal.exists())

    assert [(row[8], row[19]) for row in db.rows] == [("attempt:interrupted", ROW_ID)]
    await _until(lambda: not usage_writer._writer._running())  # nothing left to look for


@pytest.mark.asyncio
async def test_the_writer_does_not_keep_looking_for_a_living_processes_journal(monkeypatch, outbox):
    monkeypatch.setattr(usage_writer, "db", UniqueRowsDB())
    journal = _dead_journal(outbox, _attempt())
    with _locked(journal):
        usage_writer.start_usage_replay()
        await _until(lambda: not usage_writer._writer._running())
        assert outbox.has_journals() and not outbox.has_dead_journals()
    assert journal.exists()


def test_the_gauges_count_the_calls_a_dead_process_left_open(outbox):
    ended = _attempt("5c0e9a5e-0000-4000-8000-000000000001", created_at="2020-01-01T00:00:00+00:00")
    journal = _dead_journal(outbox, ended, _attempt(), ended=(ended["row_id"],))
    made = datetime.fromisoformat(_attempt()["created_at"])

    assert outbox.waiting() == Waiting(1, made)
    assert outbox.oldest_row_at() == made and outbox.pending_bytes() == journal.stat().st_size
    newer_format = UsageOutbox(outbox.path.with_name("newer.v9"), earlier=[outbox.path])
    assert newer_format.waiting() == Waiting(1, made) and newer_format.pending_bytes() == journal.stat().st_size


def test_the_gauges_leave_out_living_calls_and_journals_with_nothing_open(outbox):
    outbox.attempts.begin(_attempt())  # this process's own call, under way
    done = _attempt("5c0e9a5e-0000-4000-8000-000000000001")
    _dead_journal(outbox, done, ended=(done["row_id"],))

    assert outbox.waiting() == Waiting(0, None)
    assert outbox.oldest_row_at() is None and outbox.pending_bytes() == 0


# -- A dead process's journal on a disk that lost some of it ----------------------------

SECOND_ROW_ID = "7a2d3c0f-2e1b-4d66-8b4f-3c8e5f901b22"


def _damaged_journal(outbox) -> Path:
    """Two calls, and between them a line whose bytes are no longer text, as a bad block leaves it."""
    path = outbox.path.with_name(f"{outbox.path.name}.attempts.99999.1")
    first, second = (json.dumps({"begin": _attempt(row_id)}).encode() for row_id in (ROW_ID, SECOND_ROW_ID))
    path.write_bytes(first + b'\n{"begin":{"row_id":"\xff\xfe\x00"}}\n' + second + b"\n")
    return path


def _unreadable(monkeypatch, journal: Path) -> None:
    real_read = Path.read_bytes

    def read_bytes(path: Path) -> bytes:
        if path == journal:
            raise OSError(errno.EIO, "Input/output error")
        return real_read(path)

    monkeypatch.setattr(Path, "read_bytes", read_bytes)


def _scraped(outbox) -> str:
    registry = CollectorRegistry()
    register_outbox_gauge(lambda: outbox, registry)
    return generate_latest(registry).decode()


def test_a_damaged_line_in_a_dead_journal_does_not_break_the_gauges(outbox):
    """One byte that was not UTF-8 failed the whole /metrics scrape until somebody removed the file."""
    journal = _damaged_journal(outbox)
    assert outbox.waiting() == Waiting(2, datetime.fromisoformat(_attempt()["created_at"]))
    assert f"{PENDING_BYTES} {float(journal.stat().st_size)}" in _scraped(outbox)


@pytest.mark.asyncio
async def test_the_calls_around_a_damaged_line_are_billed_and_the_line_is_reported(monkeypatch, outbox, caplog):
    db = UniqueRowsDB()
    monkeypatch.setattr(usage_writer, "db", db)
    journal = _damaged_journal(outbox)
    assert await usage_writer.replay_usage_outbox() == 2
    assert [row[19] for row in db.rows] == [ROW_ID, SECOND_ROW_ID]
    assert not journal.exists()
    assert "Dropped 1 unreadable lines of the attempt journal" in caplog.text


DEEP = b"[" * 200_000 + b"\n"


@pytest.mark.asyncio
async def test_a_line_nested_past_the_parsers_stack_costs_only_itself(monkeypatch, outbox):
    """In a journal or in the outbox, it failed the scrape and every pass, and no row was written again."""
    db = UniqueRowsDB()
    monkeypatch.setattr(usage_writer, "db", db)
    journal = outbox.path.with_name(f"{outbox.path.name}.attempts.99999.1")
    journal.write_bytes(DEEP + json.dumps({"begin": _attempt()}).encode() + b"\n")
    outbox.path.write_bytes(DEEP)
    _kept_row(outbox, SECOND_ROW_ID)
    assert PENDING_BYTES in _scraped(outbox)
    assert await usage_writer.replay_usage_outbox() == 2
    assert [row[19] for row in db.rows] == [SECOND_ROW_ID, ROW_ID] and not journal.exists()


def test_a_time_without_a_zone_does_not_break_the_gauges(outbox):
    _dead_journal(outbox, _attempt(created_at="2026-12-26T08:00:00"), _attempt(SECOND_ROW_ID))
    assert outbox.waiting() == Waiting(2, datetime.fromisoformat(_attempt()["created_at"]))


@pytest.mark.asyncio
async def test_a_torn_last_line_is_not_reported_as_damage(monkeypatch, outbox, caplog):
    monkeypatch.setattr(usage_writer, "db", UniqueRowsDB())
    _dead_journal(outbox, _attempt())
    assert await usage_writer.replay_usage_outbox() == 1
    assert "unreadable" not in caplog.text


@pytest.mark.asyncio
async def test_a_lost_ledger_is_rebuilt_beside_a_damaged_journal(monkeypatch, outbox):
    """It raised, so every capped tenant whose ledger Redis had lost was refused."""
    async def spent_in_log(scope) -> int:
        return 7

    monkeypatch.setattr(usage_writer, "db", UniqueRowsDB())
    monkeypatch.setattr(usage_writer, "spent_in_log", spent_in_log)
    _damaged_journal(outbox)
    _kept_row(outbox, "0d4a3f6e-2b1c-4e8d-9f7a-5c6b7d8e9f00")
    assert await usage_writer.spent_on_record(None) == 7


@pytest.mark.asyncio
async def test_a_journal_the_disk_cannot_read_stays_and_holds_up_no_other(monkeypatch, outbox, caplog):
    db = UniqueRowsDB()
    monkeypatch.setattr(usage_writer, "db", db)
    unreadable = _damaged_journal(outbox)  # listed first: its name sorts before the other's
    readable = outbox.path.with_name(f"{outbox.path.name}.attempts.99999.2")
    readable.write_text(json.dumps({"begin": _attempt("0d4a3f6e-2b1c-4e8d-9f7a-5c6b7d8e9f00")}) + "\n")
    _unreadable(monkeypatch, unreadable)

    assert outbox.waiting().rows == 1
    assert f"{PENDING_BYTES} {float(readable.stat().st_size)}" in _scraped(outbox)
    assert await usage_writer.replay_usage_outbox() == 1
    assert [row[19] for row in db.rows] == ["0d4a3f6e-2b1c-4e8d-9f7a-5c6b7d8e9f00"]
    assert unreadable.exists() and not readable.exists()
    assert "cannot be read" in caplog.text


@pytest.mark.asyncio
@pytest.mark.skipif(os.geteuid() == 0, reason="root may open every file")
@pytest.mark.parametrize("mode", [0o000, 0o200])  # one it may only read is billed: test_outbox_not_writable.py
async def test_a_journal_this_process_may_not_read_is_reported_and_holds_up_no_other(monkeypatch, outbox, caplog, mode):
    """Left by a process of another user, say. It was passed over in silence: its calls were never billed or seen."""
    db = UniqueRowsDB()
    monkeypatch.setattr(usage_writer, "db", db)
    closed = _dead_journal(outbox, _attempt())  # listed first: its name sorts before the other's
    open_to_us = outbox.path.with_name(f"{outbox.path.name}.attempts.99999.2")
    open_to_us.write_text(json.dumps({"begin": _attempt(SECOND_ROW_ID)}) + "\n")
    closed.chmod(mode)

    assert outbox.waiting().rows == 1
    assert await usage_writer.replay_usage_outbox() == 1
    assert closed.exists() and not open_to_us.exists()
    [error] = [record for record in caplog.records if record.levelname == "ERROR"]
    assert closed.name in error.getMessage() and "cannot be read" in error.getMessage()

    closed.chmod(0o600)  # put right by the operator: the next pass bills it
    assert await usage_writer.replay_usage_outbox() == 1
    assert [row[19] for row in db.rows] == [SECOND_ROW_ID, ROW_ID]


def test_a_journal_another_pass_removed_meanwhile_is_not_reported_or_made_again(monkeypatch, outbox, caplog):
    gone = outbox.path.with_name(f"{outbox.path.name}.attempts.99999.1")
    monkeypatch.setattr(Path, "glob", lambda self, pattern: iter([gone]))
    assert dead_journals(outbox.path) == [] and take_orphans(outbox.path, None) == []
    assert not gone.exists() and caplog.records == []


@pytest.mark.asyncio
async def test_a_pass_that_fails_in_a_way_nobody_foresaw_is_tried_again(monkeypatch, outbox):
    """The writer's task died with the pass, and nothing wrote usage rows until the next call came in."""
    db = UniqueRowsDB()
    monkeypatch.setattr(usage_writer, "db", db)
    monkeypatch.setattr(settings, "usage_writer_retry_s", 0.01)
    _kept_row(outbox, ROW_ID)
    real_replay, passes = outbox.replay_batches, []

    async def fails_once(*args, **kwargs):
        passes.append(1)
        if len(passes) == 1:
            raise RuntimeError("a bug")
        return await real_replay(*args, **kwargs)

    monkeypatch.setattr(outbox, "replay_batches", fails_once)
    usage_writer.start_usage_replay()
    await _until(lambda: db.rows)
    assert [row[19] for row in db.rows] == [ROW_ID]
