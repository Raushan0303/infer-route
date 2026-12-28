"""What a writer pass costs, and that it always gets further: a slow Postgres, a long outage, a row arriving.

- A batch Postgres refuses goes in row by row, each row with a deadline of
  its own. One deadline for the whole batch cut every pass off at about the
  same row on a slow Postgres, and the next pass began again at the top: the
  outbox never drained.
- A pass that stops partway keeps only the rows it did not write.
- While Postgres is away a pass reads one batch: it neither rewrites the
  claim nor makes a new one, and the depth gauge reads only new rows.
- A row that comes in while the writer waits to retry wakes it.
- A pass that finds another worker's pass holding the replay lock looks
  again after the batch window, not after the outage retry: nothing is down.
"""
import asyncio
import fcntl
import json
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import asyncpg
import pytest

from app.core.config import settings
from app.core.database import USAGE_ROW_ID_INDEX, DatabaseUnavailable
from app.gateway import usage_writer
from app.gateway.models import MAX_MODEL_CHARS
from app.gateway.usage_outbox import BatchCutShort, ReplayResult, UsageOutbox, _LineCounter
from app.gateway.usage_row import OUTBOX_LINE_VERSION, TEXT_COLUMN_WIDTHS, UsageRow
from tests.virtual_time import run_in_virtual_time


def _duplicate() -> asyncpg.UniqueViolationError:
    error = asyncpg.UniqueViolationError("duplicate key value violates unique constraint")
    error.constraint_name = USAGE_ROW_ID_INDEX
    return error


class SlowUniqueDB:
    """usage_log with idx_usage_log_row_id, `per_trip_s` a round trip; down after `answers` round trips, if set."""

    def __init__(self, per_trip_s: float = 0.0, answers: int | None = None, down: bool = False):
        self.ids: set[str] = set()
        self.per_trip_s, self.answers, self.down = per_trip_s, answers, down
        self.inserts: list[str] = []  # the row id of each single-row INSERT sent

    async def _trip(self) -> None:
        if self.answers is not None:
            if self.answers <= 0:
                raise ConnectionResetError("Postgres went away")
            self.answers -= 1
        await asyncio.sleep(self.per_trip_s)

    async def get_pool(self):
        if self.down:
            raise DatabaseUnavailable("backing off")
        db = self

        class Conn:
            async def execute(self, sql, *args):
                await db._trip()
                db.inserts.append(args[19])
                if args[19] in db.ids:
                    raise _duplicate()
                db.ids.add(args[19])

            async def executemany(self, sql, many):
                await db._trip()
                if any(args[19] in db.ids for args in many):
                    raise _duplicate()  # one round trip, and the whole batch undone
                db.ids.update(args[19] for args in many)

        class Pool:
            @asynccontextmanager
            async def acquire(self):
                yield Conn()
        return Pool()


def _keep_rows(count: int) -> list[str]:
    """`count` rows in the outbox, as replies leave them; their row ids."""
    ids = []
    for _ in range(count):
        row = usage_writer.UsageRow(tenant_id="t_1", provider="anthropic", model="claude-sonnet-5-5", input_tokens=1,
                              output_tokens=1, cost_usd=0.001, routing_decision="direct")
        usage_writer._outbox.append({"row": row.to_outbox(), "created_at": datetime.now(timezone.utc).isoformat()})
        ids.append(row.row_id)
    return ids


def _claims() -> list:
    path = usage_writer._outbox.path
    return sorted(path.parent.glob(f"{path.name}.replaying.*"))


@pytest.mark.asyncio
async def test_a_refused_batch_drains_on_a_slow_postgres(monkeypatch):
    # 10x scaled down: a 0.2 s deadline and 3 ms a round trip; 200 rows one by one take 0.6 s.
    monkeypatch.setattr(usage_writer, "USAGE_INSERT_TIMEOUT_S", 0.2)
    db = SlowUniqueDB(per_trip_s=0.003)
    monkeypatch.setattr(usage_writer, "db", db)
    ids = _keep_rows(settings.usage_batch_max_rows)
    db.ids.add(ids[0])  # its INSERT went in before a pass was cut off

    await usage_writer.replay_usage_outbox()

    assert db.ids == set(ids)
    assert not usage_writer._outbox.pending()


@pytest.mark.asyncio
async def test_a_pass_postgres_leaves_partway_keeps_only_the_rows_it_did_not_write(monkeypatch):
    ids = _keep_rows(10)
    db = SlowUniqueDB(answers=1 + 4)  # the refused batch, then four rows, then Postgres is gone
    db.ids.add(ids[0])
    monkeypatch.setattr(usage_writer, "db", db)
    await usage_writer.replay_usage_outbox()
    assert db.ids == set(ids[:4])

    db.answers = None  # back
    await usage_writer.replay_usage_outbox()

    assert db.ids == set(ids)
    assert db.inserts.count(ids[1]) == 1  # written once: the next pass started after it, not at the top


@pytest.mark.asyncio
async def test_a_write_batch_cut_short_keeps_the_claim_from_the_first_row_it_did_not_write(tmp_path):
    outbox = UsageOutbox(tmp_path / "outbox.jsonl")
    for n in range(5):
        outbox.append({"n": n})
    outbox._append_lines(["not json"])  # a torn line, dropped
    outbox.append({"n": 5})

    async def writes_two(batch):
        raise BatchCutShort(2) from ConnectionResetError("gone")

    result = await outbox.replay_batches(writes_two, 10)
    assert result == ReplayResult(2, False)
    written = []

    async def writes_all(batch):
        written.extend(row["n"] for row in batch)

    await outbox.replay_batches(writes_all, 10)
    assert written == [2, 3, 4, 5]


@pytest.mark.asyncio
async def test_a_pass_during_an_outage_leaves_the_claim_as_it_is_and_makes_no_new_one(monkeypatch):
    monkeypatch.setattr(usage_writer, "db", SlowUniqueDB(down=True))
    _keep_rows(500)
    await usage_writer.replay_usage_outbox()  # the outage's first pass claims the outbox
    [claim] = _claims()
    before = os.stat(claim)

    for _ in range(3):
        _keep_rows(1)  # a reply meanwhile
        await usage_writer.replay_usage_outbox()

    assert _claims() == [claim]  # the new rows wait in the outbox, not in a claim a pass
    after = os.stat(claim)
    assert (after.st_ino, after.st_size) == (before.st_ino, before.st_size)  # not rewritten
    assert usage_writer._outbox.waiting().rows == 503


def test_the_depth_count_reads_only_what_was_appended(tmp_path):
    path = tmp_path / "outbox.jsonl"
    path.write_text("".join(json.dumps({"n": n}) + "\n" for n in range(1000)))
    counter = _LineCounter()
    assert counter.count([path]) == 1000

    # Blank out a newline far from the head, in place: a count that read the
    # file again would see one line fewer.
    data = path.read_bytes()
    with open(path, "r+b") as f:
        f.seek(data.index(b"\n", len(data) // 2))
        f.write(b" ")
    with open(path, "a") as f:
        f.write(json.dumps({"n": 1000}) + "\n")
    assert counter.count([path]) == 1001


def test_the_depth_count_counts_a_replaced_file_afresh(tmp_path):
    path = tmp_path / "claim"
    path.write_text("".join(json.dumps({"n": n}) + "\n" for n in range(10)))
    counter = _LineCounter()
    assert counter.count([path]) == 10
    staged = tmp_path / ".claim.tmp"
    staged.write_text("".join(json.dumps({"n": n}) + "\n" for n in range(7, 10)))
    os.replace(staged, path)  # trimmed, as a pass that stopped partway leaves it
    assert counter.count([path]) == 3
    path.unlink()
    assert counter.count([path]) == 0


def test_the_depth_count_tells_two_files_of_one_inode_by_their_first_rows_request_id(tmp_path):
    # Every text before the id is as long as it may be. At 256 bytes the head ended in the model's name.
    before_it = {name: "x" * TEXT_COLUMN_WIDTHS[name] for name in ("tenant_id", "provider", "routing_decision", "trace_id")}

    def rows(first_id: str, count: int) -> str:
        row = UsageRow(**before_it, model="m" * MAX_MODEL_CHARS, input_tokens=10**6, output_tokens=10**6,
                       cost_usd=0.123456789, request_id=first_id.rjust(TEXT_COLUMN_WIDTHS["request_id"], "0"))
        return (json.dumps({"v": OUTBOX_LINE_VERSION, "row": row.to_outbox()}) + "\n") * count

    path = tmp_path / "outbox.jsonl"
    path.write_text(rows("1", 5))
    counter = _LineCounter()
    assert counter.count([path]) == 5
    path.write_text(rows("2", 10).replace("\n", " ", 1))  # in place, as a filesystem that hands an inode out again
    assert counter.count([path]) == 9  # read on from the fifth row it is 10


@pytest.mark.asyncio
async def test_a_row_that_comes_in_while_the_writer_waits_to_retry_wakes_it(monkeypatch):
    monkeypatch.setattr(settings, "usage_writer_retry_s", 5.0)
    monkeypatch.setattr(settings, "usage_batch_max_wait_ms", 50)
    db = SlowUniqueDB(down=True)
    monkeypatch.setattr(usage_writer, "db", db)
    ids = _keep_rows(1)
    usage_writer._writer.notify()
    await asyncio.sleep(0.2)  # its pass found Postgres away; it waits to retry
    assert not db.ids

    db.down = False  # Postgres is back, and a reply comes in
    ids += _keep_rows(1)
    usage_writer._writer.notify()
    started = time.monotonic()
    while db.ids != set(ids):
        assert time.monotonic() - started < 2.0, "the row waited out the retry"
        await asyncio.sleep(0.01)
    await usage_writer._writer.stop()


def test_a_full_batch_starts_one_pass_and_the_next_waits_for_the_retry_when_postgres_is_away(monkeypatch):
    monkeypatch.setattr(settings, "usage_batch_max_rows", 2)
    monkeypatch.setattr(settings, "usage_batch_max_wait_ms", 1000)
    monkeypatch.setattr(settings, "usage_writer_retry_s", 5.0)
    passes = []

    async def postgres_is_away() -> ReplayResult:
        passes.append(asyncio.get_running_loop().time() - began)
        return ReplayResult(written=0, finished=False)

    async def scenario() -> None:
        nonlocal began
        began = asyncio.get_running_loop().time()
        usage_writer._writer.notify()
        await asyncio.sleep(0.5)  # the writer waits for its batch
        usage_writer._writer.notify()
        await asyncio.sleep(7)
        await usage_writer._writer.stop()

    began = 0.0
    monkeypatch.setattr(usage_writer, "_replay_pass", postgres_is_away)
    _keep_rows(2)
    run_in_virtual_time(scenario())
    assert passes == [0.5, 6.5]  # the full batch, then the retry after 5 s and its batch window of 1 s


@pytest.mark.asyncio
async def test_rows_arriving_through_an_outage_cost_a_pass_per_batch_window_at_most(monkeypatch):
    monkeypatch.setattr(settings, "usage_writer_retry_s", 5.0)
    monkeypatch.setattr(settings, "usage_batch_max_wait_ms", 100)
    monkeypatch.setattr(usage_writer, "db", SlowUniqueDB(down=True))
    passes = 0
    real_pass = usage_writer._replay_pass

    async def counted_pass() -> ReplayResult:
        nonlocal passes
        passes += 1
        return await real_pass()

    monkeypatch.setattr(usage_writer, "_replay_pass", counted_pass)
    started = time.monotonic()
    for _ in range(25):  # a reply every 20 ms for half a second, Postgres away throughout
        _keep_rows(1)
        usage_writer._writer.notify()
        await asyncio.sleep(0.02)
    await usage_writer._writer.stop()
    windows = (time.monotonic() - started) / 0.1
    assert passes <= windows + 2  # about one per 100 ms window, not one per row (25)


def _another_workers_pass(outbox_path):
    """Hold `outbox_path`'s replay lock from an open file of its own, as another worker's pass does."""
    lock = open(outbox_path.with_name(f"{outbox_path.name}.replay.lock"), "a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return lock


@pytest.mark.asyncio
async def test_a_pass_says_when_another_pass_held_a_replay_lock(tmp_path):
    outbox = UsageOutbox(tmp_path / "outbox.jsonl.v2", earlier=[tmp_path / "outbox.jsonl"])
    older = UsageOutbox(tmp_path / "outbox.jsonl")

    async def writes(batch):
        pass

    for held in (outbox.path, older.path):  # this build's file, or an older build's
        outbox.append({"n": 1})
        older.append({"n": 0})
        lock = _another_workers_pass(held)
        try:
            result = await outbox.replay_batches(writes, 10)
        finally:
            lock.close()
        assert result.busy and not result.finished
    assert (await outbox.replay_batches(writes, 10)).busy is False  # nobody else's pass: not busy


@pytest.mark.asyncio
async def test_an_outage_is_not_busy_though_another_pass_holds_the_other_file(tmp_path):
    """"Busy" makes the writer look again after the batch window: with Postgres away that is a failing pass 4 times a second."""
    outbox = UsageOutbox(tmp_path / "outbox.jsonl.v2", earlier=[tmp_path / "outbox.jsonl"])
    older = UsageOutbox(tmp_path / "outbox.jsonl")

    async def refuses(batch):
        raise DatabaseUnavailable("Postgres away")

    outbox.append({"n": 1})
    older.append({"n": 0})
    for held in (outbox.path, older.path):
        lock = _another_workers_pass(held)
        try:
            result = await outbox.replay_batches(refuses, 10)
        finally:
            lock.close()
        assert (result.finished, result.busy) == (False, False), held.name


@pytest.mark.asyncio
async def test_a_row_waiting_on_another_workers_pass_is_written_soon_after_that_pass_ends(monkeypatch):
    # The other worker's pass claimed the outbox before this row came in, so it will not write it,
    # and nothing is down: waiting out the outage retry (5 s by default) would leave the row behind.
    monkeypatch.setattr(settings, "usage_writer_retry_s", 3.0)
    monkeypatch.setattr(settings, "usage_batch_max_wait_ms", 50)
    db = SlowUniqueDB()
    monkeypatch.setattr(usage_writer, "db", db)
    usage_writer._outbox.path.parent.mkdir(parents=True, exist_ok=True)
    other = _another_workers_pass(usage_writer._outbox.path)
    ids = _keep_rows(1)
    usage_writer._writer.notify()
    await asyncio.sleep(0.2)
    other.close()  # its pass ends
    released = time.monotonic()
    while db.ids != set(ids):
        assert time.monotonic() - released < 1.0, "the row waited out the outage retry"
        await asyncio.sleep(0.01)
    await usage_writer._writer.stop()
