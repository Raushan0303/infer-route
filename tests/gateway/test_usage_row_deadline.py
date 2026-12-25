"""A usage row survives a Postgres stall: it goes to the outbox, never nowhere (MON-03).

A stream's books are written when it closes, under a 15 s deadline
(app/gateway/streaming.py CLOSE_TIMEOUT_S). When Postgres stalled past it (a
failover, a long lock), the deadline cancelled the INSERT, and a cancel is
not an Exception, so _log_usage's outbox never saw the row. The ledger had
the charge and usage_log never got the call, with no log line and no metric.

Now the INSERT has its own deadline, well inside the close's: a stall
becomes a TimeoutError, and the row is kept for later like any other
failure. A cancel that lands anyway (shutdown, or the close's deadline) also
keeps the row before it goes on. Keeping a row whose INSERT may have gone in
is safe: the replay writes each row_id once (idx_usage_log_row_id).
"""
import asyncio
import json
from contextlib import asynccontextmanager

import anyio
import asyncpg
import pytest

from app.core.database import Database
from app.gateway import routes, streaming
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

        class Pool:
            @asynccontextmanager
            async def acquire(self):
                yield Conn()
        return Pool()


@pytest.fixture
def outbox(monkeypatch, tmp_path):
    box = UsageOutbox(tmp_path / "usage_outbox.jsonl")
    monkeypatch.setattr(routes, "_outbox", box)
    return box


def _lines(outbox: UsageOutbox) -> list[str]:
    """The request id of each row the outbox keeps, in order."""
    return [json.loads(line)["row"]["request_id"] for line in outbox.path.read_text().splitlines() if line]


def test_the_insert_deadline_ends_before_the_stream_close_deadline():
    # Otherwise a stall would always reach the close's cancel first.
    assert routes.USAGE_INSERT_TIMEOUT_S < streaming.CLOSE_TIMEOUT_S


@pytest.mark.asyncio
async def test_a_stalled_insert_keeps_the_row_in_the_outbox_at_its_deadline(monkeypatch, outbox):
    db = StalledDB()
    monkeypatch.setattr(routes, "db", db)
    monkeypatch.setattr(routes, "USAGE_INSERT_TIMEOUT_S", 0.05)

    await asyncio.wait_for(routes._log_usage("t_1", "anthropic", "claude-sonnet-5-5", 100, 10,
                                             cost_usd=0.0003, request_id="req_stalled"), 5)

    assert db.inserts_started == 1
    assert _lines(outbox) == ["req_stalled"]


@pytest.mark.asyncio
async def test_a_row_whose_insert_is_cancelled_is_kept_before_the_cancel_goes_on(monkeypatch, outbox):
    # The stream close's own deadline (move_on_after, shielded), cut short.
    monkeypatch.setattr(routes, "db", StalledDB())
    with anyio.move_on_after(0.05, shield=True) as close_deadline:
        await routes._log_usage("t_1", "anthropic", "claude-sonnet-5-5", 100, 10, cost_usd=0.0003,
                                request_id="req_cancelled")
    assert close_deadline.cancelled_caught
    assert _lines(outbox) == ["req_cancelled"]


@pytest.mark.asyncio
async def test_a_cancelled_insert_is_still_a_cancel(monkeypatch, outbox):
    monkeypatch.setattr(routes, "db", StalledDB())
    task = asyncio.ensure_future(routes._log_usage("t_1", "p", "m", 1, 1, request_id="req_shutdown"))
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
    monkeypatch.setattr(routes, "db", Database())
    monkeypatch.setattr(routes, "USAGE_INSERT_TIMEOUT_S", 0.05)

    for request_id in ("req_1", "req_2", "req_3"):
        await asyncio.wait_for(routes._log_usage("t_1", "p", "m", 1, 1, request_id=request_id), 5)

    assert len(attempts) == 1  # the next two rows met the backoff, and went straight to the outbox
    assert _lines(outbox) == ["req_1", "req_2", "req_3"]
