"""A provider call leaves a usage row even when its process dies during it (OP-06).

Before each provider call an attempt line goes to the process's journal,
fsynced, with the row id the call's row will carry. A later pass of the
writer bills the open attempts of a process that is gone as
attempt:interrupted rows (at the attempt's bound, cost_status unconfirmed),
after every row that process left in the outbox, so a call whose row did
reach usage_log is never billed twice.
"""
import asyncio
import json
import os
import subprocess
import sys
import textwrap
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path

import asyncpg
import pytest

from app.core.database import USAGE_ROW_ID_INDEX
from app.gateway import attempt_journal, routes
from app.gateway.attempt_journal import COMPACT_AT_BYTES, AttemptJournal, journal_glob, take_orphans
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
    row = routes.UsageRow(tenant_id="t_1", provider="anthropic", model="claude-sonnet-5-5", input_tokens=100,
                          output_tokens=10, cost_usd=0.0003, routing_decision=routing_decision, row_id=row_id)
    outbox.append({"row": row.to_outbox(), "created_at": "2026-12-26T08:00:01+00:00"})


@pytest.mark.asyncio
async def test_an_attempt_line_is_on_disk_while_the_provider_has_the_call(harness, monkeypatch):
    monkeypatch.setattr(routes, "_log_usage", REAL_LOG_USAGE)
    db = UniqueRowsDB()
    monkeypatch.setattr(routes, "db", db)
    seen: list[dict] = []

    class Watching(FakeAdapter):
        async def complete(self, request, extra_headers=None):
            [journal] = _journals(routes._outbox)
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
    await routes.flush_usage()
    [row] = db.rows
    assert row[19] == begun["row_id"]  # the call's row carries the attempt's id
    # And the attempt is closed once its row is safe: a crash now bills nothing more.
    [journal] = _journals(routes._outbox)
    assert json.loads(journal.read_text().splitlines()[-1]) == {"end": begun["row_id"]}
    assert not routes._outbox.attempts.is_open(begun["row_id"])


@pytest.mark.asyncio
async def test_a_call_whose_process_died_is_billed_at_its_bound_and_marked_unconfirmed(monkeypatch, outbox):
    db = UniqueRowsDB()
    monkeypatch.setattr(routes, "db", db)
    journal = _dead_journal(outbox, _attempt(), _attempt("0d4a3f6e-2b1c-4e8d-9f7a-5c6b7d8e9f00"),
                            ended=("0d4a3f6e-2b1c-4e8d-9f7a-5c6b7d8e9f00",))

    assert await routes.replay_usage_outbox() == 1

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
    monkeypatch.setattr(routes, "db", db)
    journal = _dead_journal(outbox, _attempt())
    with _locked(journal):  # its process holds the lock: the call may still be running
        await routes.replay_usage_outbox()
    assert db.rows == [] and journal.exists()


@pytest.mark.asyncio
async def test_a_call_whose_row_reached_the_outbox_is_billed_once_at_its_true_cost(monkeypatch, outbox):
    # The process appended the row, then died before its end line: the row wins, not the bound.
    db = UniqueRowsDB()
    monkeypatch.setattr(routes, "db", db)
    _dead_journal(outbox, _attempt())
    _kept_row(outbox, ROW_ID)

    await routes.replay_usage_outbox()

    [row] = db.rows
    assert (row[8], row[6], row[19]) == ("direct", 0.0003, ROW_ID)


@pytest.mark.asyncio
async def test_open_attempts_wait_until_every_row_their_process_left_is_written(monkeypatch, outbox):
    # Billed first, the bound would take the row id, and the call's own row would be refused.
    flaky = UniqueRowsDB(batches_fail=True)
    monkeypatch.setattr(routes, "db", flaky)
    journal = _dead_journal(outbox, _attempt())
    _kept_row(outbox, ROW_ID)

    await routes.replay_usage_outbox()
    assert flaky.rows == [] and journal.exists()  # the outbox's rows did not go in: nothing is billed yet

    flaky.batches_fail = False
    await routes.replay_usage_outbox()
    [row] = flaky.rows
    assert row[8] == "direct" and not journal.exists()


_CHILD = textwrap.dedent('''
    """Serve one chat call whose provider kills this process (SIGKILL) while it has the call."""
    import asyncio, os, signal, sys
    from pathlib import Path

    from app.gateway import routes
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
        routes._outbox = UsageOutbox(sys.argv[2])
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
    monkeypatch.setattr(routes, "db", db)
    await routes.replay_usage_outbox()

    [row] = db.rows
    assert (row[8], row[20], row[12], json.loads(row[16])) == (
        "attempt:interrupted", "unconfirmed", "claude-sonnet-5-5", {"run": "r1"})
    assert row[6] > 0  # billed at the attempt's bound: never free
    assert _journals(outbox) == []


@pytest.mark.asyncio
async def test_an_attempt_that_failed_before_reaching_the_provider_is_closed(harness, monkeypatch):
    # A refusal, or a cancel while it waited for a pooled connection: nothing to bill after a crash either.
    from app.adapters.errors import ProviderError
    monkeypatch.setattr(routes, "db", UniqueRowsDB())

    class NeverSent(FakeAdapter):
        async def complete(self, request, extra_headers=None):
            raise asyncio.CancelledError()

    harness.providers(anthropic=("claude-sonnet-5-5", ("claude-*",), FakeAdapter(
        ProviderError.unavailable("anthropic", "connection refused"))))
    harness.keys_mode()
    key = await harness.issue()
    await harness.chat(key)
    journal = routes._outbox.attempts
    assert journal.path is not None and not journal._open

    harness.providers(anthropic=("claude-sonnet-5-5", ("claude-*",), NeverSent()))
    try:
        await harness.chat(key)
    except BaseException:  # the cancel, however the app's middleware hands it on
        pass
    assert not journal._open  # closed by the sweep after the request's billable attempts were booked


@pytest.fixture
def outbox(monkeypatch, tmp_path):
    return routes._outbox  # tests/conftest.py gives each test its own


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

    monkeypatch.setattr(routes, "db", Away())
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
                               routing_decision="direct")
    except _Killed:
        pass
    await routes._writer.stop()

    kept = [json.loads(line)["row"] for line in outbox.path.read_text().splitlines()]
    assert [row["part"] for row in kept] == [0, 1]  # both, in one write
    assert kept[0]["row_id"] == ROW_ID and kept[1]["row_id"] != ROW_ID
    assert not outbox.attempts.is_open(ROW_ID)
