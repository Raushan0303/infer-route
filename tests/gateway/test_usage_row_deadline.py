"""A usage row survives a Postgres stall: it goes to the outbox, never nowhere (MON-03).

A stream's books are written when it closes, under a 15 s deadline
(app/gateway/streaming.py CLOSE_TIMEOUT_S). When Postgres stalled past it (a
failover, a long lock), the deadline cancelled the INSERT, and a cancel is
not an Exception, so _log_usage's outbox never saw the row. The ledger had
the charge and usage_log never got the call, with no log line and no metric.

Now every row is in the outbox, fsynced, before anything talks to Postgres
(PERF-03), so a stall cannot reach the row at all: _log_usage returns at
once, and the writer's INSERT has its own deadline. A writer pass that
stalls, or is cancelled (shutdown), leaves its rows in the outbox. Keeping a
row whose INSERT may have gone in is safe: a replay writes each row_id once
(idx_usage_log_row_id).
"""
import asyncio
import json
from contextlib import asynccontextmanager

import anyio
import asyncpg
import pytest

from app.core.database import Database
from app.gateway import routes, streaming, usage_writer
from app.gateway.usage_outbox import UsageOutbox


class StalledDB:
    """A Postgres that takes the connection and never answers the INSERT."""

    def __init__(self) -> None:
        self.inserts_started = 0

    async def get_pool(self):
        db = self

        class Conn:
            async def execute(self, sql, *args):
                db.inserts_started += 1
                await asyncio.Event().wait()

            async def executemany(self, sql, many):
                db.inserts_started += 1
                await asyncio.Event().wait()

        class Pool:
            @asynccontextmanager
            async def acquire(self):
                yield Conn()
        return Pool()


@pytest.fixture
def outbox(monkeypatch, tmp_path):
    box = UsageOutbox(tmp_path / "usage_outbox.jsonl")
    monkeypatch.setattr(usage_writer, "_outbox", box)
    return box


def _lines(outbox: UsageOutbox) -> list[str]:
    """The request id of each row the outbox keeps, in order: in the claims a pass left, then in the outbox."""
    files = [*outbox._claims(), outbox.path]
    return [json.loads(line)["row"]["request_id"] for path in files if path.exists()
            for line in path.read_text().splitlines() if line]


def test_the_insert_deadline_ends_before_the_stream_close_deadline():
    # Otherwise a stall would always reach the close's cancel first.
    assert usage_writer.USAGE_INSERT_TIMEOUT_S < streaming.CLOSE_TIMEOUT_S


@pytest.mark.asyncio
async def test_a_stalled_insert_keeps_the_row_in_the_outbox_at_its_deadline(monkeypatch, outbox):
    db = StalledDB()
    monkeypatch.setattr(usage_writer, "db", db)
    monkeypatch.setattr(usage_writer, "USAGE_INSERT_TIMEOUT_S", 0.05)

    await asyncio.wait_for(routes._log_usage("t_1", "anthropic", "claude-sonnet-5-5", 100, 10,
                                             cost_usd=0.0003, request_id="req_stalled"), 5)
    assert db.inserts_started == 0  # the row's request never waits on Postgres
    await asyncio.wait_for(usage_writer.flush_usage(), 5)  # the writer's pass ends at its deadline

    assert db.inserts_started == 1
    assert _lines(outbox) == ["req_stalled"]


@pytest.mark.asyncio
async def test_a_pool_with_no_connection_free_keeps_the_row_in_the_outbox_too(monkeypatch, outbox):
    """acquire() is given no time of its own: the deadline of the write holds the wait for the pool as well."""
    class FullPool(StalledDB):
        async def get_pool(self):
            db = self

            class Pool:
                @asynccontextmanager
                async def acquire(self):
                    db.inserts_started += 1
                    await asyncio.Event().wait()
                    yield
            return Pool()

    db = FullPool()
    monkeypatch.setattr(usage_writer, "db", db)
    monkeypatch.setattr(usage_writer, "USAGE_INSERT_TIMEOUT_S", 0.05)
    await routes._log_usage("t_1", "anthropic", "claude-sonnet-5-5", 100, 10, cost_usd=0.0003, request_id="req_waits")
    await asyncio.wait_for(usage_writer.flush_usage(), 5)
    assert db.inserts_started and _lines(outbox) == ["req_waits"]


@pytest.mark.asyncio
async def test_a_row_whose_insert_is_cancelled_is_kept_before_the_cancel_goes_on(monkeypatch, outbox):
    # The stream close's own deadline (move_on_after, shielded), cut short.
    monkeypatch.setattr(usage_writer, "db", StalledDB())
    await routes._log_usage("t_1", "anthropic", "claude-sonnet-5-5", 100, 10, cost_usd=0.0003,
                            request_id="req_cancelled")
    with anyio.move_on_after(0.05, shield=True) as close_deadline:
        await usage_writer.flush_usage()
    assert close_deadline.cancelled_caught
    assert _lines(outbox) == ["req_cancelled"]


@pytest.mark.asyncio
async def test_a_cancelled_insert_is_still_a_cancel(monkeypatch, outbox):
    monkeypatch.setattr(usage_writer, "db", StalledDB())
    await routes._log_usage("t_1", "p", "m", 1, 1, request_id="req_shutdown")
    task = asyncio.ensure_future(usage_writer.flush_usage())
    await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert _lines(outbox) == ["req_shutdown"]


@pytest.mark.asyncio
async def test_a_connect_the_deadline_cuts_starts_the_reconnect_backoff(monkeypatch, outbox):
    # The deadline also covers the connect inside db.get_pool(). A connect
    # that hangs (a host that drops packets) is cancelled, which is not an
    # Exception, so the backoff never started: every next row tried a fresh
    # connect and waited out the whole deadline, on a reply's path.
    attempts = []

    async def hanging_connect(**_):
        attempts.append(1)
        await asyncio.Event().wait()

    monkeypatch.setattr(asyncpg, "create_pool", hanging_connect)
    monkeypatch.setattr(usage_writer, "db", Database())
    monkeypatch.setattr(usage_writer, "USAGE_INSERT_TIMEOUT_S", 0.05)

    for request_id in ("req_1", "req_2", "req_3"):
        await asyncio.wait_for(routes._log_usage("t_1", "p", "m", 1, 1, request_id=request_id), 5)
        await asyncio.wait_for(usage_writer.flush_usage(), 5)

    assert len(attempts) == 1  # the next two passes met the backoff, and left the rows in the outbox
    assert _lines(outbox) == ["req_1", "req_2", "req_3"]
