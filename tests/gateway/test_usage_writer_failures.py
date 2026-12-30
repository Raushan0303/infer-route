"""When the way to Postgres fails, no billed row goes missing without a word, and none is written after the writer stopped.

Postgres refusing a row, a disk refusing a line, a call cancelled or a shutdown while its row is being kept, a pass
that breaks, a call its process died during (app/gateway/usage_writer.py).
"""
import asyncio
import gc
import json
import threading
import weakref
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import asyncpg
import pytest
from prometheus_client import REGISTRY

from app.budget.ledger import budget_scopes
from app.core.config import settings
from app.core.database import DatabaseUnavailable
from app.gateway import group_commit, routes, usage_writer
from app.gateway.usage_outbox import UsageOutbox
from app.gateway.usage_row import OUTBOX_LINE_VERSION, outbox_file
from app.observability.log_writer import ONLY_RECORD
from tests.virtual_time import run_in_virtual_time

MADE = datetime(2026, 12, 28, 9, tzinfo=timezone.utc).isoformat()


class Ledger:
    """A usage_log that refuses the request ids in `refuses`, is away while `down`, and holds a write while `held`."""

    def __init__(self, *, refuses: tuple[str, ...] = (), down: bool = False, answers: int | None = None):
        self.refuses, self.down, self.answers = refuses, down, answers
        self.held: asyncio.Event | None = None
        self.asked = 0  # how often a pass came for a connection
        self.writing = asyncio.Event()
        self.rows: list[tuple] = []

    @property
    def requests(self) -> list[str]:
        return [row[10] for row in self.rows]

    async def _write(self, many) -> None:
        self.writing.set()
        if self.held is not None:
            await self.held.wait()
        if any(args[10] in self.refuses for args in many):
            raise asyncpg.DataError("integer out of range")
        if self.answers is not None:
            if self.answers <= 0:
                raise ConnectionResetError("Postgres went away")
            self.answers -= 1
        self.rows.extend(tuple(args) for args in many)

    async def get_pool(self):
        self.asked += 1
        if self.down:
            raise DatabaseUnavailable("backing off")
        ledger = self

        class Conn:
            async def execute(self, sql, *args):
                await ledger._write([args])

            async def executemany(self, sql, many):
                await ledger._write(many)

        class Pool:
            @asynccontextmanager
            async def acquire(self):
                yield Conn()
        return Pool()


@pytest.fixture
def ledger(monkeypatch):
    ledger = Ledger()
    monkeypatch.setattr(usage_writer, "db", ledger)
    return ledger


async def log(request_id: str) -> None:
    await routes._log_usage("t_1", "anthropic", "claude-sonnet-5-5", 10, 1, cost_usd=0.5, request_id=request_id)


def sample(name: str, **labels) -> float:
    return REGISTRY.get_sample_value(name, labels) or 0.0


def counts(*names: str):
    """How far each counter has moved since."""
    before = [sample(name) for name in names]
    return lambda: [sample(name) - was for name, was in zip(names, before, strict=True)]


async def until(condition) -> None:
    async with asyncio.timeout(30):
        while not condition():  # noqa: ASYNC110 - counters, with no event to wait on
            await asyncio.sleep(0.005)


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["claude-sonnet-5-5", "a\x00b"], ids=["nothing-to-mend", "mended-in-vain"])
async def test_a_row_postgres_refuses_for_good_is_said_to_be_lost(ledger, caplog, model):
    ledger.refuses = ("req_bad",)
    moved = counts("inferroute_usage_rows_written_total", "inferroute_usage_rows_dropped_total")
    await routes._log_usage("t_1", "anthropic", model, 10, 1, cost_usd=0.5, request_id="req_bad")
    await log("req_good")
    assert await usage_writer.flush_usage() == 1
    assert ledger.requests == ["req_good"] and moved() == [1, 1]
    assert "request req_bad rejected by Postgres and dropped: integer out of range" in caplog.text
    assert [getattr(r, ONLY_RECORD, False) for r in caplog.records if "and dropped" in r.getMessage()] == [True]


@pytest.mark.asyncio
async def test_a_pass_cut_short_counts_the_rows_it_wrote_and_the_rows_that_wait(ledger, caplog):
    # A row the batch is refused for sends it in one row at a time; Postgres goes away after two of them.
    ledger.refuses, ledger.answers = ("req_bad",), 2
    moved = counts("inferroute_usage_rows_written_total", "inferroute_usage_rows_dropped_total",
                   "inferroute_usage_rows_spooled_total")
    for request_id in ("req_a", "req_bad", "req_b", "req_c", "req_d"):
        await log(request_id)
    assert await usage_writer.flush_usage() == 2
    assert ledger.requests == ["req_a", "req_b"] and moved() == [2, 1, 2]
    assert "Postgres did not take 2 usage rows" in caplog.text and "requests req_c, req_d" in caplog.text
    ledger.answers = None
    assert await usage_writer.flush_usage() == 2
    assert ledger.requests == ["req_a", "req_b", "req_c", "req_d"]  # each once
    # Nothing is remembered of an outage that is over: a long one would leave an id behind for every call.
    assert not usage_writer._spooled


@pytest.mark.parametrize("lost_s_ago, oldest_waits_s, stuck", [
    (None, None, False), (None, 29.9, False), (None, 30, True),  # none waits, only for its batch, for long enough
    (59.9, None, True), (60, None, False), (60, 30, True),  # a lost row counts for a minute
])
def test_postgres_takes_no_rows_when_one_waited_long_or_was_just_lost(monkeypatch, tmp_path, lost_s_ago, oldest_waits_s,
                                                                      stuck):
    now, outbox = datetime(2026, 12, 28, 12, tzinfo=timezone.utc), UsageOutbox(tmp_path / "outbox.jsonl")
    if oldest_waits_s is not None:
        outbox.append({"row": {}, "created_at": (now - timedelta(seconds=oldest_waits_s)).isoformat()})
    monkeypatch.setattr(usage_writer, "_outbox", outbox)
    monkeypatch.setattr(usage_writer, "datetime", SimpleNamespace(now=lambda tz: now))
    monkeypatch.setattr(usage_writer, "time", SimpleNamespace(monotonic=lambda: 1000.0))
    monkeypatch.setattr(usage_writer, "_lost_at", None if lost_s_ago is None else 1000.0 - lost_s_ago)
    assert usage_writer.usage_rows_stuck(30) is stuck


@pytest.mark.asyncio
async def test_a_row_logged_after_a_call_s_rows_were_kept_together_is_kept_as_well(ledger):
    async with usage_writer._kept_in_one_write():
        await log("req_a")
        await log("req_a")
    await log("req_b")
    await usage_writer.flush_usage()
    assert ledger.requests == ["req_a", "req_a", "req_b"]


@pytest.mark.asyncio
async def test_two_rows_that_fill_a_batch_are_written_without_the_wait_for_more(ledger, monkeypatch):
    monkeypatch.setattr(settings, "usage_batch_max_rows", 2)
    monkeypatch.setattr(settings, "usage_batch_max_wait_ms", 3_600_000)
    async with usage_writer._kept_in_one_write():
        await log("req_a")
        await log("req_a")
    await until(lambda: ledger.requests == ["req_a", "req_a"])


@pytest.mark.asyncio
async def test_shutdown_writes_the_row_of_a_call_cancelled_while_the_disk_was_slow(ledger, monkeypatch):
    disk, syncing = threading.Event(), threading.Event()
    real_write = group_commit.write_lines

    def slow(*args, **kwargs):
        syncing.set()
        assert disk.wait(30)
        return real_write(*args, **kwargs)

    monkeypatch.setattr("app.gateway.usage_outbox.write_lines", slow)
    call = asyncio.create_task(log("req_cancelled"))
    try:
        await asyncio.to_thread(syncing.wait, 30)
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
        stopping = asyncio.create_task(usage_writer.stop_usage_replay())
        await asyncio.sleep(0.1)  # as far as it gets before the disk answers
    finally:
        disk.set()
    await stopping
    assert ledger.requests == ["req_cancelled"]


@pytest.mark.asyncio
async def test_a_row_that_is_kept_leaves_nothing_behind_in_the_process(ledger):
    await log("req_a")
    await usage_writer.flush_usage()
    await asyncio.sleep(0)
    left = [weakref.ref(task) for task in usage_writer._being_kept]
    gc.collect()
    assert [task() for task in left] == []  # a gateway that kept each one would grow with every call


@pytest.mark.asyncio
@pytest.mark.parametrize("stop", ["flush", "shutdown"])
async def test_a_stop_takes_over_from_the_pass_under_way(ledger, monkeypatch, stop):
    # That pass waits for a Postgres that does not answer, and holds the replay lock: left to itself, it would
    # turn this one away and the rows would stay.
    monkeypatch.setattr(settings, "usage_batch_max_wait_ms", 1)
    ledger.held = asyncio.Event()
    await log("req_a")
    async with asyncio.timeout(30):
        await ledger.writing.wait()
    ledger.held = None  # it answers new writes
    await (usage_writer.flush_usage() if stop == "flush" else usage_writer.stop_usage_replay())
    assert ledger.requests == ["req_a"]
    assert not usage_writer._outbox.pending()


@pytest.mark.asyncio
async def test_no_pass_runs_once_the_writer_is_stopped_however_often_it_was_started(ledger, monkeypatch):
    # The pool is closed next: a pass left running would find it gone, after the last word was said.
    monkeypatch.setattr(settings, "usage_batch_max_wait_ms", 1)
    monkeypatch.setattr(settings, "usage_writer_retry_s", 0.01)
    ledger.down = True
    await log("req_a")
    usage_writer.start_usage_replay()
    usage_writer.start_usage_replay()
    await until(lambda: ledger.asked >= 2)
    await usage_writer._writer.stop()
    asked = ledger.asked
    await asyncio.sleep(0.2)
    assert ledger.asked == asked and usage_writer._outbox.pending()


@pytest.mark.asyncio
async def test_an_outage_is_asked_about_once_in_each_retry_wait(ledger, monkeypatch):
    monkeypatch.setattr(settings, "usage_batch_max_wait_ms", 1)
    monkeypatch.setattr(settings, "usage_writer_retry_s", 3600.0)
    ledger.down = True
    await log("req_a")
    await until(lambda: ledger.asked)
    await asyncio.sleep(0.2)
    assert ledger.asked == 1


@pytest.mark.asyncio
async def test_a_lost_budget_is_not_rebuilt_from_a_log_the_waiting_rows_never_reached(ledger, monkeypatch):
    await log("req_a")
    await usage_writer._writer.stop()

    async def broken(*args, **kwargs):
        raise OSError(5, "Input/output error")

    async def in_log(scope) -> int:
        return 0

    monkeypatch.setattr(usage_writer._outbox, "replay_batches", broken)
    monkeypatch.setattr(usage_writer, "spent_in_log", in_log)
    [scope, *_] = budget_scopes("t_1", None, tenant_monthly_usd=5.0, tenant_daily_usd=None)
    with pytest.raises(RuntimeError, match="could not be written"):  # the call is refused, not let through on $0 spent
        await usage_writer.spent_on_record(scope)


@pytest.mark.asyncio
async def test_a_newer_build_s_line_the_disk_refuses_is_logged_whole_and_counted(ledger, tmp_path, caplog):
    newer = {"v": OUTBOX_LINE_VERSION + 1, "row": {"tenant_id": "t_1", "a_field_from_later": 1}, "created_at": MADE}
    usage_writer._outbox.append(newer)
    # The file it belongs in cannot be written: something else has its name.
    (tmp_path / outbox_file(usage_writer._outbox.path.name, OUTBOX_LINE_VERSION + 1)).mkdir()
    moved = counts("inferroute_usage_rows_dropped_total")
    assert await usage_writer.flush_usage() == 0
    assert moved() == [1]
    assert json.dumps(newer) in caplog.text  # so that its row can be put in by hand


def dead_process(*attempts: dict) -> None:
    """A journal of a process that died during `attempts`."""
    path = usage_writer._outbox.path
    path.with_name(f"{path.name}.attempts.99999.1").write_text(
        "".join(json.dumps({"begin": attempt}) + "\n" for attempt in attempts))


ATTEMPT = {"row_id": "6f1c2b9e-1d0a-4c55-9a3e-2b7d4e8f0a11", "tenant_id": "t_died", "provider": "anthropic",
           "model": "claude-sonnet-5-5", "requested_model": "auto", "trace_id": "tr_1", "bound_usd": 0.42,
           "created_at": MADE}


@pytest.mark.asyncio
async def test_a_call_its_process_died_during_is_on_the_metrics_at_its_bound(ledger):
    labels = {"tenant_id": "t_died", "model": "claude-sonnet-5-5"}
    interrupted = counts("inferroute_usage_attempts_interrupted_total")
    names = ("inferroute_cost_usd_total", "inferroute_input_tokens_total", "inferroute_output_tokens_total")
    before = [sample(name, **labels) for name in names]
    dead_process(ATTEMPT)
    assert await usage_writer.flush_usage() == 1
    assert interrupted() == [1]
    cost, tokens_in, tokens_out = [sample(name, **labels) - was for name, was in zip(names, before, strict=True)]
    assert cost == pytest.approx(0.42)  # the spend graphs agree with the bill
    assert tokens_in == tokens_out == 0  # what it used is not known: no token is made up


@pytest.mark.asyncio
async def test_a_dead_process_s_call_is_found_by_its_trace_and_by_the_model_asked_for_when_none_was_chosen(ledger):
    dead_process({**ATTEMPT, "model": None})
    await usage_writer.flush_usage()
    [row] = ledger.rows
    assert (row[2], row[9], row[12]) == ("auto", "tr_1", "auto")


@pytest.mark.asyncio
async def test_a_journal_line_that_is_no_attempt_is_no_row(ledger, caplog):
    dead_process({"row_id": "r-1", "tenant_id": "t_1"}, ATTEMPT)
    assert await usage_writer.flush_usage() == 1
    assert len(ledger.rows) == 1 and "An attempt line is not an attempt and was dropped" in caplog.text


@pytest.mark.asyncio
async def test_an_append_torn_after_its_first_byte_does_not_spoil_the_next_row(ledger):
    usage_writer._outbox.path.write_bytes(b"{")  # the process died writing it: the next start's pass finds this
    await usage_writer.flush_usage()
    await log("req_a")  # on the end of the torn line, it would be no row either
    await usage_writer.flush_usage()
    assert ledger.requests == ["req_a"]


def test_a_row_the_disk_refuses_waits_five_seconds_for_a_postgres_that_hangs(ledger, monkeypatch, caplog):
    # On the request's path: its caller waits as long, and streaming.CLOSE_TIMEOUT_S leaves room for it.
    def refused(lines):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(usage_writer._outbox, "append_soon", refused)

    async def waited() -> float:
        ledger.held, began = asyncio.Event(), asyncio.get_running_loop().time()
        await log("req_a")
        return asyncio.get_running_loop().time() - began

    assert run_in_virtual_time(waited()) == pytest.approx(5.0)
    assert "LOST" in caplog.text
