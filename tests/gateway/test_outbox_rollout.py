"""A rolling deploy shares the outbox directory between old and new workers: no row may be lost to either.

A build up to 720cead keeps rows in INFERROUTE_USAGE_OUTBOX_PATH itself and
makes a UsageRow of each line it replays; a line with the bill-of-record
fields (purpose, part, unit prices...) is a TypeError there, and it drops
the row. This build writes `<path>.v2`, which no older build claims, and
drains `<path>`: an older build's lines are rows it can read.
"""
import fcntl
import json
from collections.abc import Iterator
from contextlib import asynccontextmanager, contextmanager
from datetime import datetime, timezone
from pathlib import Path

import pytest

from app.gateway import routes, usage_writer
from app.gateway.usage_outbox import UsageOutbox

REAL_LOG_USAGE = routes._log_usage

# UsageRow's fields at 720cead: what an older worker can make a row of.
FIELDS_AT_720CEAD = {
    "tenant_id", "provider", "model", "input_tokens", "output_tokens", "cost_usd", "cache_hit", "routing_decision",
    "trace_id", "request_id", "key_id", "requested_model", "cache_read_tokens", "cache_write_tokens",
    "finish_reason", "metadata", "cost_status", "sanitized", "row_id",
}


class RecordingDB:
    def __init__(self):
        self.rows: list[tuple] = []

    async def get_pool(self):
        db = self

        class Conn:
            async def execute(self, sql, *args):
                db.rows.append(args)

            async def executemany(self, sql, many):
                db.rows.extend(tuple(args) for args in many)

        class Pool:
            @asynccontextmanager
            async def acquire(self):
                yield Conn()
        return Pool()


def _older_build_line(request_id: str) -> dict:
    """A line as a 720cead worker keeps it."""
    row = {name: None for name in FIELDS_AT_720CEAD} | {
        "tenant_id": "t_old", "provider": "anthropic", "model": "claude-sonnet-5-5", "input_tokens": 5,
        "output_tokens": 1, "cost_usd": 0.0001, "cache_hit": False, "routing_decision": "direct", "trace_id": "",
        "request_id": request_id, "cache_read_tokens": 0, "cache_write_tokens": 0, "metadata": {},
        "sanitized": False, "row_id": f"00000000-0000-4000-8000-00000000000{request_id[-1]}",
    }
    return {"row": row, "created_at": datetime(2026, 12, 26, 8, tzinfo=timezone.utc).isoformat()}


@contextmanager
def _held(lock_path: Path) -> Iterator[None]:
    """`lock_path`'s flock, held as another process would hold it."""
    with open(lock_path, "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


@pytest.fixture
def shared(monkeypatch, tmp_path):
    """INFERROUTE_USAGE_OUTBOX_PATH as old and new workers both see it, and this build's outbox for it."""
    configured = tmp_path / "usage_outbox.jsonl"
    outbox = usage_writer.usage_outbox_at(str(configured))
    monkeypatch.setattr(usage_writer, "_outbox", outbox)
    monkeypatch.setattr(routes, "_log_usage", REAL_LOG_USAGE)
    yield configured
    outbox.attempts.close()


@pytest.mark.asyncio
async def test_an_older_worker_never_sees_a_row_this_build_keeps(monkeypatch, shared):
    monkeypatch.setattr(usage_writer, "db", RecordingDB())
    await routes._log_usage("t_new", "anthropic", "claude-sonnet-5-5", 100, 10, cost_usd=0.0003,
                            request_id="req_new", purpose="tenant", part=0, price_version="prices-x")
    await usage_writer._writer.stop()

    unreadable_to_it: list[list[str]] = []

    async def as_720cead_would(kept: dict) -> None:
        unreadable_to_it.append(sorted(set(kept["row"]) - FIELDS_AT_720CEAD))  # a TypeError there: dropped

    # The older worker's replay: its outbox is the configured path itself.
    await UsageOutbox(shared).replay(as_720cead_would)
    assert unreadable_to_it == []

    db = RecordingDB()
    monkeypatch.setattr(usage_writer, "db", db)
    assert await usage_writer.replay_usage_outbox() == 1
    assert [args[10] for args in db.rows] == ["req_new"]


@pytest.mark.asyncio
async def test_rows_an_older_worker_kept_are_written_first_by_this_build(monkeypatch, shared):
    # An older worker's claim (its replay was cut off), then a row it kept after.
    claim = shared.with_name(f"{shared.name}.replaying.00000000000000000001")
    claim.write_text(json.dumps(_older_build_line("req_old1")) + "\n")
    UsageOutbox(shared).append(_older_build_line("req_old2"))
    monkeypatch.setattr(usage_writer, "db", RecordingDB())
    await routes._log_usage("t_new", "anthropic", "claude-sonnet-5-5", 100, 10, cost_usd=0.0003, request_id="req_new")
    await usage_writer._writer.stop()
    assert usage_writer._outbox.waiting().rows == 3

    db = RecordingDB()
    monkeypatch.setattr(usage_writer, "db", db)
    assert await usage_writer.replay_usage_outbox() == 3
    assert [args[10] for args in db.rows] == ["req_old1", "req_old2", "req_new"]
    assert not usage_writer._outbox.pending()


@pytest.mark.asyncio
async def test_an_older_workers_running_replay_keeps_its_file_to_itself(monkeypatch, shared):
    UsageOutbox(shared).append(_older_build_line("req_old1"))
    monkeypatch.setattr(usage_writer, "db", RecordingDB())
    await routes._log_usage("t_new", "anthropic", "claude-sonnet-5-5", 100, 10, cost_usd=0.0003, request_id="req_new")
    await usage_writer._writer.stop()
    db = RecordingDB()
    monkeypatch.setattr(usage_writer, "db", db)
    with _held(shared.with_name(f"{shared.name}.replay.lock")):  # an older worker's replay is running
        assert await usage_writer.replay_usage_outbox() == 1
    assert [args[10] for args in db.rows] == ["req_new"]
    assert usage_writer._outbox.pending()  # the older worker's row is its own replay's, or the next pass's
