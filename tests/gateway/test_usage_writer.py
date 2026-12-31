"""Replies never wait for Postgres: usage rows go to the outbox, and the writer moves them in batches (PERF-03).

Every plain reply, cache hits included, used to wait for its usage row's
INSERT: a Postgres answering in 1 s made every reply 1 s slower (1.09 s in
the probe), and a stalled one held replies the provider had already been
paid for. Now a row is fsynced to the outbox and the reply goes; the writer
inserts up to usage_batch_max_rows rows at a time, usage_batch_max_wait_ms
after the first, and retries while Postgres is away.
"""
import asyncio
import time
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone

import pytest
from prometheus_client import REGISTRY

from app.core.config import settings
from app.core.database import DatabaseUnavailable
from app.gateway import routes, usage_writer
from tests.gateway.app_harness import reply

REAL_LOG_USAGE = routes._log_usage  # the harness captures rows instead; these tests need the real writer


class SlowDB:
    """A Postgres that takes `delay_s` over each statement, and records each batch it is sent."""

    def __init__(self, delay_s: float = 0.0, down: bool = False):
        self.delay_s = delay_s
        self.down = down
        self.batches: list[list[tuple]] = []

    @property
    def rows(self) -> list[tuple]:
        return [row for batch in self.batches for row in batch]

    async def get_pool(self):
        if self.down:
            raise DatabaseUnavailable("backing off")
        db = self

        class Conn:
            async def execute(self, sql, *args):
                await asyncio.sleep(db.delay_s)
                db.batches.append([args])

            async def executemany(self, sql, many):
                await asyncio.sleep(db.delay_s)
                db.batches.append([tuple(args) for args in many])

        class Pool:
            @asynccontextmanager
            async def acquire(self):
                yield Conn()
        return Pool()


async def _until(condition, timeout_s: float = 2.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        await asyncio.sleep(0.01)


async def _log(request_id: str) -> None:
    await routes._log_usage("t_1", "anthropic", "claude-sonnet-5-5", 10, 1, cost_usd=0.0001, request_id=request_id)


@pytest.mark.asyncio
async def test_a_plain_reply_does_not_wait_for_postgres(harness, monkeypatch):
    monkeypatch.setattr(routes, "_log_usage", REAL_LOG_USAGE)
    db = SlowDB(delay_s=1.0)
    monkeypatch.setattr(usage_writer, "db", db)
    harness.sonnet(reply())
    harness.keys_mode()
    key = await harness.issue()

    started = time.monotonic()
    response = await harness.chat(key)
    took = time.monotonic() - started

    assert response.status_code == 200
    assert took < 0.5, f"the reply waited {took:.2f} s for a Postgres that answers in 1 s"
    assert db.rows == [] and usage_writer._outbox.pending()  # on disk, not yet in usage_log
    await usage_writer.flush_usage()
    [row] = db.rows
    assert row[10] == response.headers["x-request-id"]


@pytest.mark.asyncio
async def test_rows_go_in_batches_of_at_most_the_batch_size(monkeypatch):
    monkeypatch.setattr(settings, "usage_batch_max_wait_ms", 60_000)  # nothing is written before all seven are there
    db = SlowDB()
    monkeypatch.setattr(usage_writer, "db", db)
    for n in range(7):
        await _log(f"req_{n}")
    monkeypatch.setattr(settings, "usage_batch_max_rows", 3)
    await usage_writer.flush_usage()
    assert [len(batch) for batch in db.batches] == [3, 3, 1]
    assert [row[10] for row in db.rows] == [f"req_{n}" for n in range(7)]  # in the order they were made


@pytest.mark.asyncio
async def test_a_full_batch_is_written_at_once(monkeypatch):
    monkeypatch.setattr(settings, "usage_batch_max_rows", 2)
    monkeypatch.setattr(settings, "usage_batch_max_wait_ms", 60_000)
    db = SlowDB()
    monkeypatch.setattr(usage_writer, "db", db)
    await _log("req_a")
    await asyncio.sleep(0.05)
    assert db.rows == []  # one row: the writer waits for more, up to the wait
    await _log("req_b")
    await _until(lambda: len(db.rows) == 2)  # two: a full batch, written without waiting a minute


@pytest.mark.asyncio
async def test_a_batch_that_is_not_full_is_written_after_the_wait(monkeypatch):
    monkeypatch.setattr(settings, "usage_batch_max_wait_ms", 50)
    db = SlowDB()
    monkeypatch.setattr(usage_writer, "db", db)
    await _log("req_a")
    await _until(lambda: len(db.rows) == 1)


@pytest.mark.asyncio
async def test_rows_kept_through_an_outage_are_written_when_it_ends_with_no_new_traffic(monkeypatch):
    monkeypatch.setattr(settings, "usage_batch_max_wait_ms", 10)
    monkeypatch.setattr(settings, "usage_writer_retry_s", 0.05)
    db = SlowDB(down=True)
    monkeypatch.setattr(usage_writer, "db", db)
    await _log("req_a")
    await asyncio.sleep(0.1)
    assert usage_writer._outbox.pending()
    db.down = False  # Postgres is back; no request comes in
    await _until(lambda: len(db.rows) == 1)
    await usage_writer._writer.stop()


def _sample(name: str) -> float:
    return REGISTRY.get_sample_value(name) or 0.0


@pytest.mark.asyncio
async def test_the_depth_gauges_show_the_rows_waiting_and_the_oldest_ones_age(monkeypatch):
    db = SlowDB(down=True)
    monkeypatch.setattr(usage_writer, "db", db)
    old = (datetime.now(timezone.utc) - timedelta(minutes=10)).isoformat()
    usage_writer._outbox.append({"row": {"tenant_id": "t", "provider": "p", "model": "m", "input_tokens": 1,
                                   "output_tokens": 1}, "created_at": old})
    await _log("req_b")
    await usage_writer.flush_usage()
    assert _sample("inferroute_usage_outbox_rows") == 2
    age = (datetime.now(timezone.utc) - usage_writer._outbox.oldest_row_at()).total_seconds()  # the age gauge's source
    assert 590 < age < 900

    db.down = False
    await usage_writer.flush_usage()
    assert _sample("inferroute_usage_outbox_rows") == 0
    assert usage_writer._outbox.oldest_row_at() is None


@pytest.mark.asyncio
async def test_shutdown_writes_the_rows_of_the_last_moments(monkeypatch):
    monkeypatch.setattr(settings, "usage_batch_max_wait_ms", 60_000)
    db = SlowDB()
    monkeypatch.setattr(usage_writer, "db", db)
    await _log("req_last")
    await usage_writer.stop_usage_replay()
    assert [row[10] for row in db.rows] == ["req_last"]


@pytest.mark.asyncio
async def test_a_shutdown_pass_that_cannot_finish_leaves_the_rows_for_the_next_start(monkeypatch):
    monkeypatch.setattr(settings, "usage_flush_timeout_s", 0.05)
    monkeypatch.setattr(usage_writer, "db", SlowDB(delay_s=60))
    await _log("req_kept")
    await asyncio.wait_for(usage_writer.stop_usage_replay(), 5)
    assert usage_writer._outbox.waiting().rows == 1
