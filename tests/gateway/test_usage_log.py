"""_log_usage: one row per served call, in the column order the INSERT names."""
import json
import logging
import uuid
from contextlib import asynccontextmanager

import asyncpg
import pytest
from prometheus_client import REGISTRY

from app.core.database import DatabaseUnavailable
from app.gateway import routes
from app.gateway.usage_outbox import UsageOutbox


class RecordingDB:
    """Records each INSERT. refuse(args) -> an exception: Postgres refuses that row, as asyncpg raises it."""

    def __init__(self, fail: Exception | None = None, refuse=None):
        self.fail = fail
        self.refuse = refuse
        self.executed = []

    async def get_pool(self):
        if self.fail:
            raise self.fail
        db = self

        class Conn:
            async def execute(self, sql, *args):
                refusal = db.refuse(args) if db.refuse else None
                if refusal is not None:
                    raise refusal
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
                            metadata={"campaign": "q4"}, cost_status="priced")
    sql, args = db.executed[0]
    assert sql == routes._USAGE_INSERT
    # The cost goes in twice: cost_usd (six decimals on older tables) and
    # cost_usd_exact; sanitized False (stored as written); then the row's own
    # id and how its cost was arrived at; created_at None means "now" (a
    # replayed row has its own).
    *values, row_id, cost_status, created_at = args
    assert values == ["t_1", "anthropic", "claude-opus-4-8", 5000, 300, 5300, 0.0321, False, "direct", "tr1",
                      "req_1", "key_1", "claude-sonnet-5-5", 4000, 600, "stop", json.dumps({"campaign": "q4"}),
                      0.0321, False]
    assert str(uuid.UUID(row_id)) == row_id and (cost_status, created_at) == ("priced", None)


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


_ROW_COUNTERS = ("spooled", "replayed", "dropped", "sanitized")


class RowCounters:
    """How far each usage-row counter (inferroute_usage_rows_<what>_total) moved since it was made (OBS-09).

    usage_rows_dropped_total is the one signal that billing rows were lost,
    so each path that moves a counter is checked to move it, and only it.
    """

    def __init__(self):
        self._start = self._read()

    @staticmethod
    def _read() -> dict[str, float]:
        return {what: REGISTRY.get_sample_value(f"inferroute_usage_rows_{what}_total") or 0.0
                for what in _ROW_COUNTERS}

    def moved(self) -> dict[str, float]:
        now = self._read()
        return {what: now[what] - self._start[what] for what in _ROW_COUNTERS if now[what] != self._start[what]}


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
    counters = RowCounters()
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
    assert counters.moved() == {"spooled": 2, "replayed": 2}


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

    async def write(kept):
        # Another process appends while this replay is writing the rows it claimed.
        outbox.append({"row": {**kept["row"], "request_id": "req_late"}, "created_at": kept["created_at"]})
        written.append(kept["row"]["request_id"])

    assert await outbox.replay(write) == 1
    assert written == ["req_a"]
    assert outbox.pending()  # the late row is in the new file, for the next replay


@pytest.mark.asyncio
async def test_a_row_postgres_rejects_is_dropped_loudly_not_kept_to_fail_again(monkeypatch, caplog, outbox):
    counters = RowCounters()
    monkeypatch.setattr(routes, "db", RecordingDB(fail=asyncpg.DataError("numeric field overflow")))
    await routes._log_usage("t_1", "p", "m", 1, 1, request_id="req_bad")
    assert not outbox.pending()
    assert counters.moved() == {"dropped": 1}
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1 and "req_bad" in errors[0].getMessage()


def _refuse_over_wide_models(args):
    # usage_log.model is VARCHAR(128); asyncpg raises this DataError subclass.
    if len(args[2]) > 128:
        return asyncpg.StringDataRightTruncationError("value too long for type character varying(128)")
    return None


@pytest.mark.asyncio
async def test_a_billed_row_postgres_refuses_goes_in_once_more_made_storable(monkeypatch, caplog, outbox):
    # A provider's own name for the model that answered can be longer than the column.
    db = RecordingDB(refuse=_refuse_over_wide_models)
    monkeypatch.setattr(routes, "db", db)
    counters = RowCounters()
    await routes._log_usage("t_1", "vllm", "m" * 200, 1000, 200, cost_usd=0.004, request_id="req_long")
    assert counters.moved() == {"sanitized": 1}
    [(_, args)] = db.executed
    assert args[2] == "m" * 128 and args[18] is True  # model cut to its column, sanitized
    assert (args[3], args[4], args[6]) == (1000, 200, 0.004)  # tokens and cost as billed
    assert not outbox.pending()
    errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1 and "req_long" in errors[0] and "model" in errors[0]


@pytest.mark.asyncio
async def test_a_kept_row_postgres_refuses_on_replay_goes_in_made_storable(monkeypatch, outbox):
    monkeypatch.setattr(routes, "db", RecordingDB(fail=DatabaseUnavailable("down")))
    await routes._log_usage("t_1", "vllm", "m" * 200, 10, 1, request_id="req_kept")
    back = RecordingDB(refuse=_refuse_over_wide_models)
    monkeypatch.setattr(routes, "db", back)
    assert await routes.replay_usage_outbox() == 1
    assert [(args[2], args[10], args[18]) for _, args in back.executed] == [("m" * 128, "req_kept", True)]


def _earlier_line(request_id: str, created_at: str = "2026-12-24T09:30:00+00:00") -> dict:
    """An outbox line as an earlier build kept it: its INSERT's 18 values, in column order."""
    args = ["t_1", "anthropic", "claude-sonnet-5-5", 100, 10, 110, 0.0003, False, "direct", "trace1",
            request_id, "key1", "claude-sonnet-5-5", 40, 0, "stop", json.dumps({"campaign": "q4"}), 0.0003]
    return {"args": args, "created_at": created_at}


@pytest.mark.asyncio
async def test_rows_an_earlier_build_kept_are_written_when_replayed(monkeypatch, outbox):
    # Changed on purpose: such lines were dropped as "rejected by Postgres", which never saw them.
    for request_id in ("req_a", "req_b"):
        outbox.append(_earlier_line(request_id))
    back = RecordingDB()
    monkeypatch.setattr(routes, "db", back)

    assert await routes.replay_usage_outbox() == 2

    (_, first), (_, second) = back.executed
    *values, row_id, cost_status, created_at = first
    assert values == ["t_1", "anthropic", "claude-sonnet-5-5", 100, 10, 110, 0.0003, False, "direct", "trace1",
                      "req_a", "key1", "claude-sonnet-5-5", 40, 0, "stop", json.dumps({"campaign": "q4"}), 0.0003,
                      False]
    assert cost_status is None and created_at.isoformat() == "2026-12-24T09:30:00+00:00"
    assert str(uuid.UUID(row_id)) == row_id and second[-3] != row_id  # each row its own id
    assert not outbox.pending()


@pytest.mark.asyncio
async def test_a_line_that_is_not_a_row_is_dropped_as_such_not_blamed_on_postgres(monkeypatch, caplog, outbox):
    outbox.append({"something": "else", "created_at": "2026-12-24T09:30:00+00:00"})
    monkeypatch.setattr(routes, "db", RecordingDB())
    counters = RowCounters()
    assert await routes.replay_usage_outbox() == 0
    assert counters.moved() == {"dropped": 1}
    (error,) = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert "not a usage row" in error and "Postgres" not in error and '"something": "else"' in error


@pytest.mark.asyncio
async def test_a_row_the_outbox_cannot_keep_while_postgres_is_away_counts_as_dropped(monkeypatch, caplog, outbox):
    def full_disk(kept):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(outbox, "append", full_disk)
    monkeypatch.setattr(routes, "db", RecordingDB(fail=DatabaseUnavailable("down")))
    counters = RowCounters()
    await routes._log_usage("t_1", "p", "m", 1, 1, request_id="req_lost")
    assert counters.moved() == {"dropped": 1}  # lost, not kept: spooled stays where it was
    (error,) = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert "req_lost" in error and "LOST" in error
