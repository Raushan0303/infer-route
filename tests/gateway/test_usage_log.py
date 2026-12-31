"""_log_usage: one row per served call, in the column order the INSERT names.

Every row goes to the outbox first and reaches usage_log in a batch
(usage_writer.UsageWriter); usage_writer.flush_usage() writes what the outbox holds and
waits for it, so a test can look at the rows.
"""
import json
import logging
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import asyncpg
import pytest
from prometheus_client import REGISTRY

from app.core.database import DatabaseUnavailable
from app.gateway import routes, usage_writer
from app.gateway.usage_outbox import UsageOutbox
from app.gateway.usage_row import UsageRow
from app.observability.log_writer import ONLY_RECORD


class RecordingDB:
    """Records each INSERT. refuse(args) -> an exception: Postgres refuses that row, as asyncpg raises it.

    executemany is atomic, as asyncpg's is: one refused row and none goes in.
    """

    def __init__(self, fail: Exception | None = None, refuse=None):
        self.fail = fail
        self.refuse = refuse
        self.executed = []
        self.batches = 0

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

            async def executemany(self, sql, many):
                for args in many:
                    refusal = db.refuse(args) if db.refuse else None
                    if refusal is not None:
                        raise refusal
                db.batches += 1
                db.executed.extend((sql, tuple(args)) for args in many)

        class Pool:
            @asynccontextmanager
            async def acquire(self):
                yield Conn()
        return Pool()


@pytest.mark.asyncio
async def test_a_row_carries_every_attribution_field(monkeypatch):
    db = RecordingDB()
    monkeypatch.setattr(usage_writer, "db", db)
    await routes._log_usage("t_1", "anthropic", "claude-opus-4-8", 5000, 300, cache_hit=False,
                            routing_decision="direct", trace_id="tr1", cost_usd=0.0321,
                            request_id="req_1", key_id="key_1", requested_model="claude-sonnet-5-5",
                            cache_read_tokens=4000, cache_write_tokens=600, finish_reason="stop",
                            metadata={"campaign": "q4"}, cost_status="priced",
                            unit_prices={"input": 5.0, "output": 25.0}, price_version="prices-x", region="us",
                            cache_write_1h_tokens=100, charged_usd=0.05)
    assert db.executed == []  # changed on purpose: the reply no longer waits for Postgres (PERF-03)
    await usage_writer.flush_usage()
    sql, args = db.executed[0]
    assert sql == usage_writer._USAGE_INSERT
    # The cost goes in twice: cost_usd (six decimals on older tables) and
    # cost_usd_exact; sanitized False (stored as written); then the row's own
    # id and how its cost was arrived at; then how it was billed (purpose,
    # part, 1-hour cache writes, unit prices, price version, region); what the
    # budget ledger was charged for it; and created_at: when the row was made, kept with it in the outbox.
    *values, row_id, cost_status, purpose, part, one_hour, unit_prices, version, region, charged, created_at = args
    assert values == ["t_1", "anthropic", "claude-opus-4-8", 5000, 300, 5300, 0.0321, False, "direct", "tr1",
                      "req_1", "key_1", "claude-sonnet-5-5", 4000, 600, "stop", json.dumps({"campaign": "q4"}),
                      0.0321, False]
    assert str(uuid.UUID(row_id)) == row_id and cost_status == "priced"
    assert (purpose, part, one_hour, json.loads(unit_prices), version, region) == (
        "tenant", 0, 100, {"input": 5.0, "output": 25.0}, "prices-x", "us")
    assert charged == 0.05 and created_at.tzinfo is not None


@pytest.mark.asyncio
async def test_an_unknown_cost_is_null_and_metadata_defaults_to_an_empty_object(monkeypatch):
    db = RecordingDB()
    monkeypatch.setattr(usage_writer, "db", db)
    await routes._log_usage("t_1", "openai", "gpt-9", 10, 1, cost_usd=None)
    await usage_writer.flush_usage()
    args = db.executed[0][1]
    assert args[6] is None and args[17] is None and args[16] == "{}"
    assert args[24] is None  # no unit prices: NULL, not the JSON text "null"


@pytest.fixture
def outbox(monkeypatch, tmp_path):
    box = UsageOutbox(tmp_path / "usage_outbox.jsonl")
    monkeypatch.setattr(usage_writer, "_outbox", box)
    return box


_ROW_COUNTERS = ("spooled", "replayed", "dropped", "sanitized", "written")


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
    monkeypatch.setattr(usage_writer, "db", RecordingDB(fail=DatabaseUnavailable("backing off")))
    await routes._log_usage("t_1", "p", "m", 1, 1, request_id="req_9")
    await usage_writer.flush_usage()
    monkeypatch.setattr(usage_writer, "db", RecordingDB(fail=RuntimeError("column missing")))
    await routes._log_usage("t_1", "p", "m", 1, 1, request_id="req_10")
    await usage_writer.flush_usage()
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING
                and "Postgres did not take" in r.getMessage()]
    # Changed on purpose: an outage used to drop the row with a DEBUG line;
    # then each row said so as it was made; now the writer says so once for
    # each row it could not write, the first time (req_10 waits behind req_9).
    assert len(warnings) == 1 and "req_9" in warnings[0]
    assert outbox.waiting().rows == 2


@pytest.mark.asyncio
async def test_rows_made_while_postgres_is_away_are_kept_and_written_when_it_is_back(monkeypatch, outbox):
    counters = RowCounters()
    monkeypatch.setattr(usage_writer, "db", RecordingDB(fail=DatabaseUnavailable("backing off")))
    await routes._log_usage("t_1", "anthropic", "claude-sonnet-5-5", 100, 10, cost_usd=0.0003, request_id="req_a")
    await routes._log_usage("t_1", "anthropic", "claude-sonnet-5-5", 200, 20, cost_usd=0.0006, request_id="req_b")
    await usage_writer.flush_usage()
    assert outbox.pending()
    await usage_writer.flush_usage()  # still away: the rows are not counted as kept twice

    back = RecordingDB()
    monkeypatch.setattr(usage_writer, "db", back)
    await routes._log_usage("t_1", "anthropic", "claude-sonnet-5-5", 300, 30, cost_usd=0.0009, request_id="req_c")
    await usage_writer.flush_usage()
    request_ids = [args[10] for _, args in back.executed]
    # Changed on purpose: the outbox keeps the order rows were made in.
    assert request_ids == ["req_a", "req_b", "req_c"]
    kept_at = back.executed[0][1][-1]
    assert kept_at is not None and kept_at.tzinfo is not None  # the time the row was made, not the replay's
    assert not outbox.pending()
    assert counters.moved() == {"spooled": 2, "replayed": 2, "written": 3}


@pytest.mark.asyncio
async def test_a_replay_that_fails_again_keeps_every_row_for_the_next_one(monkeypatch, outbox):
    monkeypatch.setattr(usage_writer, "db", RecordingDB(fail=DatabaseUnavailable("down")))
    for request_id in ("req_a", "req_b"):
        await routes._log_usage("t_1", "p", "m", 1, 1, request_id=request_id)
    await usage_writer._writer.stop()
    assert await usage_writer.replay_usage_outbox() == 0
    monkeypatch.setattr(usage_writer, "db", RecordingDB())
    assert await usage_writer.replay_usage_outbox() == 2


@pytest.mark.asyncio
async def test_appends_from_another_worker_during_a_replay_are_not_lost(monkeypatch, outbox):
    monkeypatch.setattr(usage_writer, "db", RecordingDB(fail=DatabaseUnavailable("down")))
    await routes._log_usage("t_1", "p", "m", 1, 1, request_id="req_a")
    await usage_writer._writer.stop()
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
    monkeypatch.setattr(usage_writer, "db", RecordingDB(fail=asyncpg.DataError("numeric field overflow")))
    await routes._log_usage("t_1", "p", "m", 1, 1, request_id="req_bad")
    await usage_writer.flush_usage()
    assert not outbox.pending()
    assert counters.moved() == {"dropped": 1}
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1 and "req_bad" in errors[0].getMessage()
    lost = _row_in(errors[0].getMessage())
    assert (lost["tenant_id"], lost["input_tokens"], lost["output_tokens"], lost["cost_usd"]) == ("t_1", 1, 1, 0.0)


@pytest.mark.asyncio
async def test_a_refused_rows_log_line_says_when_the_call_was_not_when_it_was_refused(monkeypatch, caplog, outbox):
    monkeypatch.setattr(usage_writer, "db", RecordingDB(fail=asyncpg.DataError("numeric field overflow")))
    made = datetime(2026, 12, 1, 3, 4, 5, tzinfo=timezone.utc)
    assert await usage_writer._insert_storable(UsageRow("t_1", "p", "m", 1, 1), made) == 0
    assert _row_in(caplog.records[-1].getMessage())["created_at"] == made.isoformat()
    # So does one that is refused once more after its text was made storable.
    assert await usage_writer._insert_storable(UsageRow("t_1", "p", "m" * 200, 1, 1), made) == 0
    lost = _row_in(caplog.records[-1].getMessage())
    assert lost["created_at"] == made.isoformat() and lost["model"] == "m" * 200


def _refuse_over_wide_models(args):
    # usage_log.model is VARCHAR(128); asyncpg raises this DataError subclass.
    if len(args[2]) > 128:
        return asyncpg.StringDataRightTruncationError("value too long for type character varying(128)")
    return None


@pytest.mark.asyncio
async def test_a_billed_row_postgres_refuses_goes_in_once_more_made_storable(monkeypatch, caplog, outbox):
    # A provider's own name for the model that answered can be longer than the column.
    db = RecordingDB(refuse=_refuse_over_wide_models)
    monkeypatch.setattr(usage_writer, "db", db)
    counters = RowCounters()
    await routes._log_usage("t_1", "vllm", "m" * 200, 1000, 200, cost_usd=0.004, request_id="req_long")
    await usage_writer.flush_usage()
    assert counters.moved() == {"sanitized": 1, "written": 1}
    [(_, args)] = db.executed
    assert args[2] == "m" * 128 and args[18] is True  # model cut to its column, sanitized
    assert (args[3], args[4], args[6]) == (1000, 200, 0.004)  # tokens and cost as billed
    assert not outbox.pending()
    errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert len(errors) == 1 and "req_long" in errors[0] and "model" in errors[0]


@pytest.mark.asyncio
async def test_a_kept_row_postgres_refuses_on_replay_goes_in_made_storable(monkeypatch, outbox):
    monkeypatch.setattr(usage_writer, "db", RecordingDB(fail=DatabaseUnavailable("down")))
    await routes._log_usage("t_1", "vllm", "m" * 200, 10, 1, request_id="req_kept")
    await usage_writer._writer.stop()
    back = RecordingDB(refuse=_refuse_over_wide_models)
    monkeypatch.setattr(usage_writer, "db", back)
    assert await usage_writer.replay_usage_outbox() == 1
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
    monkeypatch.setattr(usage_writer, "db", back)

    assert await usage_writer.replay_usage_outbox() == 2

    (_, first), (_, second) = back.executed
    *values, row_id, cost_status, _purpose, _part, _one_hour, _unit_prices, _version, _region, charged, created_at = first
    assert values == ["t_1", "anthropic", "claude-sonnet-5-5", 100, 10, 110, 0.0003, False, "direct", "trace1",
                      "req_a", "key1", "claude-sonnet-5-5", 40, 0, "stop", json.dumps({"campaign": "q4"}), 0.0003,
                      False]
    assert cost_status is None and charged is None and created_at.isoformat() == "2026-12-24T09:30:00+00:00"
    assert str(uuid.UUID(row_id)) == row_id and second[19] != row_id  # each row its own id
    assert not outbox.pending()


@pytest.mark.asyncio
async def test_a_line_that_is_not_a_row_is_dropped_as_such_not_blamed_on_postgres(monkeypatch, caplog, outbox):
    outbox.append({"something": "else", "created_at": "2026-12-24T09:30:00+00:00"})
    monkeypatch.setattr(usage_writer, "db", RecordingDB())
    counters = RowCounters()
    assert await usage_writer.replay_usage_outbox() == 0
    assert counters.moved() == {"dropped": 1}
    (error,) = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert "not a usage row" in error and "Postgres" not in error and '"something": "else"' in error
    assert not outbox.pending()


def test_a_line_nested_too_deep_to_log_is_dropped_all_the_same(caplog):
    """The parser has stack for a few thousand levels more than the writer: the log line failed, and the pass with it."""
    nested: list = []
    for _ in range(1_000_000):
        nested = [nested]
    counters = RowCounters()
    usage_writer._drop_unreadable(nested, TypeError("no row"))
    assert counters.moved() == {"dropped": 1}
    (error,) = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert "not a usage row" in error and "too deep" in error


@pytest.mark.asyncio
async def test_a_row_the_outbox_cannot_keep_while_postgres_is_away_counts_as_dropped(monkeypatch, caplog, outbox):
    def full_disk(kept):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(outbox, "_append_lines", full_disk)  # every append goes through it
    monkeypatch.setattr(usage_writer, "db", RecordingDB(fail=DatabaseUnavailable("down")))
    counters = RowCounters()
    await routes._log_usage("t_1", "p", "m", 1, 1, request_id="req_lost")
    assert counters.moved() == {"dropped": 1}  # lost, not kept: spooled stays where it was
    errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    # Changed on purpose: the outbox comes first now, so its failure is said first, then the loss.
    assert len(errors) == 2 and "directly" in errors[0] and "req_lost" in errors[1] and "LOST" in errors[1]


def _row_in(line: str) -> dict:
    return json.loads(line.partition("The row: ")[2])


@pytest.mark.asyncio
async def test_a_lost_rows_log_line_is_enough_to_insert_it_again_and_quotes_nobody(monkeypatch, caplog, outbox):
    """It named the request only: the runbook said to insert the row again from a log without its tokens (RUN-R4-6)."""
    def full_disk(kept):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(outbox, "_append_lines", full_disk)
    monkeypatch.setattr(usage_writer, "db", RecordingDB(fail=DatabaseUnavailable("down")))
    before = datetime.now(timezone.utc)
    await routes._log_usage("t_1", "openai", "gpt-4o", 1200, 34, cost_usd=0.0034, charged_usd=0.01, request_id="req_lost",
                            key_id="key_1", requested_model="my secret plan", metadata={"note": "my secret plan"},
                            cache_read_tokens=1000, cost_status="priced", unit_prices={"input": 2.5})
    lost = caplog.records[-1].getMessage()
    assert "LOST" in lost and "secret" not in lost
    assert getattr(caplog.records[-1], ONLY_RECORD)  # a stuck log reader costs other lines first
    row = _row_in(lost)
    assert before <= datetime.fromisoformat(row.pop("created_at")) <= datetime.now(timezone.utc)
    assert len(row.pop("row_id")) == 36
    assert row == {
        "tenant_id": "t_1", "provider": "openai", "model": "gpt-4o", "input_tokens": 1200, "output_tokens": 34,
        "cost_usd": 0.0034, "charged_usd": 0.01, "cost_status": "priced", "request_id": "req_lost", "key_id": "key_1",
        "cache_hit": False, "cache_read_tokens": 1000, "cache_write_tokens": 0, "cache_write_1h_tokens": 0,
        "purpose": "tenant", "part": 0, "unit_prices": {"input": 2.5}, "price_version": None,
        "region": None}


@pytest.mark.asyncio
async def test_a_row_the_outbox_cannot_keep_goes_straight_to_postgres(monkeypatch, caplog, outbox):
    def full_disk(kept):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(outbox, "_append_lines", full_disk)  # every append goes through it
    db = RecordingDB()
    monkeypatch.setattr(usage_writer, "db", db)
    counters = RowCounters()
    await routes._log_usage("t_1", "p", "m", 1, 1, request_id="req_direct")
    assert [args[10] for _, args in db.executed] == ["req_direct"]  # written before _log_usage returned
    assert counters.moved() == {"written": 1}
