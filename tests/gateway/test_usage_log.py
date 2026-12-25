"""_log_usage: one row per served call, in the column order the INSERT names."""
import json
import logging
from contextlib import asynccontextmanager

import asyncpg
import pytest

from app.core.database import DatabaseUnavailable
from app.gateway import routes
from app.gateway.usage_outbox import UsageOutbox


class RecordingDB:
    def __init__(self, fail: Exception | None = None):
        self.fail = fail
        self.executed = []

    async def get_pool(self):
        if self.fail:
            raise self.fail
        db = self

        class Conn:
            async def execute(self, sql, *args):
                db.executed.append((sql, args))

        class Pool:
            @asynccontextmanager
            async def acquire(self):
                yield Conn()
        return Pool()


@pytest.mark.asyncio
async def test_a_row_carries_every_attribution_field(monkeypatch):
    db = RecordingDB()
    monkeypatch.setattr(routes, "db", db)
    await routes._log_usage("t_1", "anthropic", "claude-opus-4-8", 5000, 300, cache_hit=False,
                            routing_decision="direct", trace_id="tr1", cost_usd=0.0321,
                            request_id="req_1", key_id="key_1", requested_model="claude-sonnet-5-5",
                            cache_read_tokens=4000, cache_write_tokens=600, finish_reason="stop",
                            metadata={"campaign": "q4"})
    sql, args = db.executed[0]
    assert sql == routes._USAGE_INSERT
    # The cost goes in twice: cost_usd (six decimals on older tables) and
    # cost_usd_exact; created_at None means "now" (a replayed row has its own).
    assert args == ("t_1", "anthropic", "claude-opus-4-8", 5000, 300, 5300, 0.0321, False, "direct", "tr1",
                    "req_1", "key_1", "claude-sonnet-5-5", 4000, 600, "stop", json.dumps({"campaign": "q4"}),
                    0.0321, None)


@pytest.mark.asyncio
async def test_an_unknown_cost_is_null_and_metadata_defaults_to_an_empty_object(monkeypatch):
    db = RecordingDB()
    monkeypatch.setattr(routes, "db", db)
    await routes._log_usage("t_1", "openai", "gpt-9", 10, 1, cost_usd=None)
    args = db.executed[0][1]
    assert args[6] is None and args[17] is None and args[16] == "{}"


@pytest.fixture
def outbox(monkeypatch, tmp_path):
    box = UsageOutbox(tmp_path / "usage_outbox.jsonl")
    monkeypatch.setattr(routes, "_outbox", box)
    return box


@pytest.mark.asyncio
async def test_a_down_database_never_fails_the_request(monkeypatch, caplog, outbox):
    caplog.set_level(logging.DEBUG, logger="inferroute")
    monkeypatch.setattr(routes, "db", RecordingDB(fail=DatabaseUnavailable("backing off")))
    await routes._log_usage("t_1", "p", "m", 1, 1, request_id="req_9")
    monkeypatch.setattr(routes, "db", RecordingDB(fail=RuntimeError("column missing")))
    await routes._log_usage("t_1", "p", "m", 1, 1, request_id="req_9")
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    # Changed on purpose: an outage used to drop the row with a DEBUG line.
    assert len(warnings) == 2 and all("req_9" in w.getMessage() for w in warnings)


@pytest.mark.asyncio
async def test_rows_made_while_postgres_is_away_are_kept_and_written_when_it_is_back(monkeypatch, outbox):
    monkeypatch.setattr(routes, "db", RecordingDB(fail=DatabaseUnavailable("backing off")))
    await routes._log_usage("t_1", "anthropic", "claude-sonnet-5-5", 100, 10, cost_usd=0.0003, request_id="req_a")
    await routes._log_usage("t_1", "anthropic", "claude-sonnet-5-5", 200, 20, cost_usd=0.0006, request_id="req_b")
    assert outbox.pending()

    back = RecordingDB()
    monkeypatch.setattr(routes, "db", back)
    await routes._log_usage("t_1", "anthropic", "claude-sonnet-5-5", 300, 30, cost_usd=0.0009, request_id="req_c")
    await routes._replay_task  # the replay runs off the request path
    request_ids = [args[10] for _, args in back.executed]
    assert request_ids == ["req_c", "req_a", "req_b"]
    kept_at = back.executed[1][1][-1]
    assert kept_at is not None and kept_at.tzinfo is not None  # the time the row was made, not the replay's
    assert not outbox.pending()


@pytest.mark.asyncio
async def test_a_replay_that_fails_again_keeps_every_row_for_the_next_one(monkeypatch, outbox):
    monkeypatch.setattr(routes, "db", RecordingDB(fail=DatabaseUnavailable("down")))
    for request_id in ("req_a", "req_b"):
        await routes._log_usage("t_1", "p", "m", 1, 1, request_id=request_id)
    assert await routes.replay_usage_outbox() == 0
    monkeypatch.setattr(routes, "db", RecordingDB())
    assert await routes.replay_usage_outbox() == 2


@pytest.mark.asyncio
async def test_appends_from_another_worker_during_a_replay_are_not_lost(monkeypatch, outbox):
    monkeypatch.setattr(routes, "db", RecordingDB(fail=DatabaseUnavailable("down")))
    await routes._log_usage("t_1", "p", "m", 1, 1, request_id="req_a")
    written = []

    async def write(row):
        # Another process appends while this replay is writing the rows it claimed.
        outbox.append({"args": row["args"][:10] + ["req_late"] + row["args"][11:], "created_at": row["created_at"]})
        written.append(row["args"][10])

    assert await outbox.replay(write) == 1
    assert written == ["req_a"]
    assert outbox.pending()  # the late row is in the new file, for the next replay


@pytest.mark.asyncio
async def test_a_row_postgres_rejects_is_dropped_loudly_not_kept_to_fail_again(monkeypatch, caplog, outbox):
    monkeypatch.setattr(routes, "db", RecordingDB(fail=asyncpg.DataError("numeric field overflow")))
    await routes._log_usage("t_1", "p", "m", 1, 1, request_id="req_bad")
    assert not outbox.pending()
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1 and "req_bad" in errors[0].getMessage()
