"""usage_log against a real Postgres: every billed call leaves its row, and only once.

The real app (routes, middleware) with a fake provider behind it, writing
through the real _log_usage into a throwaway database. Skipped without
INFERROUTE_TEST_POSTGRES_DSN (tests/postgres_server.py).
"""
import asyncio
import json
import logging

import pytest
import pytest_asyncio

from app.adapters.errors import ProviderError
from app.core.config import settings
from app.core.database import DatabaseUnavailable
from app.gateway import routes, usage, usage_writer
from app.gateway.usage_outbox import UsageOutbox
from app.gateway.usage_row import UsageRow
from app.observability.metrics import usage_rows_dropped_total
from tests.gateway.app_harness import FakeAdapter, reply
from tests.gateway.test_usage_log import _earlier_line
from tests.postgres_server import migrated

REAL_LOG_USAGE = routes._log_usage  # taken before a harness swaps in its capture


@pytest_asyncio.fixture
async def usage_db(fresh_dsn, monkeypatch, tmp_path):
    db = await migrated(fresh_dsn)
    for module in (usage_writer, usage):
        monkeypatch.setattr(module, "db", db)
    # An outbox of this test's own: another test's kept rows must not replay into this database.
    monkeypatch.setattr(usage_writer, "_outbox", UsageOutbox(tmp_path / "usage_outbox.jsonl"))
    yield db
    await db.close()


@pytest.fixture
def logged(harness, monkeypatch, usage_db):
    """The harness, with usage rows written to usage_db instead of captured."""
    monkeypatch.setattr(routes, "_log_usage", REAL_LOG_USAGE)
    harness.open_mode()
    return harness


async def _rows(db) -> list:
    await usage_writer.flush_usage()  # rows reach usage_log in batches, off the request's path
    pool = await db.get_pool()
    async with pool.acquire() as conn:
        return await conn.fetch("SELECT * FROM usage_log ORDER BY id")


@pytest.mark.asyncio
@pytest.mark.parametrize("body_metadata,header", [
    ({"campaign": "q4\u0000"}, None),
    (None, '{"campaign": "q4\\u0000"}'),
    (None, '{"campaign": "\\ud800"}'),
])
async def test_metadata_postgres_cannot_keep_is_refused_before_anything_is_billed(logged, usage_db,
                                                                                  body_metadata, header):
    adapter = logged.sonnet(reply())
    fields = {"metadata": body_metadata} if body_metadata else {}
    r = await logged.chat("dev", headers={"X-InferRoute-Metadata": header} if header else None, **fields)
    assert r.status_code == 400, r.text
    assert adapter.requests == []  # no provider call: nothing billed that a row would have to record
    assert await _rows(usage_db) == []


@pytest.mark.asyncio
async def test_an_attempt_that_got_no_answer_is_stored_as_a_call_of_unknown_cost(logged, usage_db):
    timed_out = ProviderError.no_answer("openai", "timed out waiting for the provider", model="gpt-4o")
    logged.providers(openai=("gpt-4o", ("gpt-4o*",), FakeAdapter(timed_out)))
    r = await logged.chat("dev", model="gpt-4o", max_tokens=100)
    assert r.status_code == 504, r.text
    [row] = await _rows(usage_db)
    assert (row["provider"], row["model"], row["routing_decision"]) == ("openai", "gpt-4o", "attempt:unanswered")
    assert (row["cost_usd"], row["cost_usd_exact"], row["cost_status"]) == (None, None, "unknown")
    assert row["request_id"] == r.headers["x-request-id"]


@pytest.mark.asyncio
async def test_a_served_call_stores_how_its_cost_was_arrived_at(logged, usage_db):
    logged.sonnet(reply())
    assert (await logged.chat("dev", max_tokens=100)).status_code == 200
    [row] = await _rows(usage_db)
    assert row["cost_status"] == "priced"


@pytest.mark.asyncio
async def test_a_tab_padded_model_leaves_its_row_under_the_name_it_was_routed_by(logged, usage_db):
    logged.sonnet(reply())
    r = await logged.chat("dev", model="claude-sonnet-5-5" + "\t" * 300, max_tokens=100)
    assert r.status_code == 200, r.text
    [row] = await _rows(usage_db)
    assert row["requested_model"] == "claude-sonnet-5-5" and row["sanitized"] is False
    assert float(row["cost_usd_exact"]) == pytest.approx(r.json()["cost_usd"])


@pytest.mark.asyncio
async def test_a_row_postgres_refuses_as_written_goes_in_sanitized(logged, usage_db):
    # An OpenAI-compatible server names the model that answered: longer than usage_log.model's 128.
    logged.sonnet(reply(model="m" * 200))
    r = await logged.chat("dev", max_tokens=100)
    assert r.status_code == 200, r.text
    [row] = await _rows(usage_db)
    assert row["model"] == "m" * 128 and row["sanitized"] is True
    assert (row["input_tokens"], row["output_tokens"]) == (1000, 200)  # the billed counts, kept


@pytest.mark.asyncio
async def test_a_kept_row_postgres_refuses_goes_in_sanitized_when_replayed(usage_db):
    kept = UsageRow("t_1", "anthropic", "claude-sonnet-5-5", 100, 10, cost_usd=0.0003, request_id="req_kept",
                    metadata={"campaign": "q4\u0000"})
    usage_writer._outbox.append({"row": kept.to_outbox(), "created_at": "2026-12-26T08:00:00+00:00"})
    assert await usage_writer.replay_usage_outbox() == 1
    [row] = await _rows(usage_db)
    assert (row["request_id"], row["sanitized"]) == ("req_kept", True)
    assert json.loads(row["metadata"]) == {"campaign": "q4\ufffd"}


class _Away:
    """Postgres while it is down."""

    async def get_pool(self):
        raise DatabaseUnavailable("Postgres unavailable; next reconnect attempt in 30s")


async def _kept_while_away(monkeypatch, usage_db, request_ids) -> None:
    monkeypatch.setattr(usage_writer, "db", _Away())
    for request_id in request_ids:
        await REAL_LOG_USAGE("t_1", "anthropic", "claude-sonnet-5-5", 100, 10, cost_usd=0.0003,
                             request_id=request_id)
    await usage_writer._writer.stop()
    monkeypatch.setattr(usage_writer, "db", usage_db)
    assert usage_writer._outbox.pending()


@pytest.mark.asyncio
async def test_a_replay_cut_off_right_after_an_insert_writes_that_row_once(usage_db, monkeypatch, caplog):
    await _kept_while_away(monkeypatch, usage_db, ["req_a", "req_b", "req_c"])
    monkeypatch.setattr(settings, "usage_batch_max_rows", 2)
    real_insert = usage_writer._insert_batch

    async def shutdown_after_the_first_batch(rows):
        await real_insert(rows)
        raise asyncio.CancelledError  # the INSERT went in; the outbox never heard back

    monkeypatch.setattr(usage_writer, "_insert_batch", shutdown_after_the_first_batch)
    with pytest.raises(asyncio.CancelledError):
        await usage_writer.replay_usage_outbox()
    monkeypatch.setattr(usage_writer, "_insert_batch", real_insert)
    # Changed on purpose: rows go in two at a time here, so the cut came after req_a and req_b.
    assert await usage_writer.replay_usage_outbox() == 1  # req_c; req_a and req_b were in already
    assert [row["request_id"] for row in await _rows(usage_db)] == ["req_a", "req_b", "req_c"]
    assert not usage_writer._outbox.pending()
    # Skipped as written already, not refused: nothing is reported lost.
    assert [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR] == []


@pytest.mark.asyncio
async def test_a_claim_left_whole_by_a_killed_replayer_adds_nothing_when_replayed(usage_db, monkeypatch):
    await _kept_while_away(monkeypatch, usage_db, ["req_a", "req_b"])
    kept = usage_writer._outbox.path.read_text()
    assert await usage_writer.replay_usage_outbox() == 2
    # What a process killed after its INSERTs, before it trimmed its claim, leaves behind.
    usage_writer._outbox.path.with_name(f"{usage_writer._outbox.path.name}.replaying.00000000000000000001").write_text(kept)
    assert await usage_writer.replay_usage_outbox() == 0
    assert [row["request_id"] for row in await _rows(usage_db)] == ["req_a", "req_b"]


@pytest.mark.asyncio
async def test_a_row_that_clashes_on_another_key_is_reported_lost_not_taken_for_written(usage_db, caplog):
    # The id sequence behind ids copied in with their rows (a restore that left it behind, a promoted
    # logical replica): each INSERT clashes on the primary key. ON CONFLICT DO NOTHING skipped such a
    # billed row as "already written", and nothing was logged or counted.
    pool = await usage_db.get_pool()
    async with pool.acquire() as conn:
        await conn.execute("INSERT INTO usage_log (id, tenant_id, provider, model) "
                           "SELECT n, 't_copied', 'openai', 'gpt-4o' FROM generate_series(1, 3) n")
    dropped_before = usage_rows_dropped_total._value.get()

    await REAL_LOG_USAGE("t_live", "anthropic", "claude-sonnet-5-5", 100, 10, cost_usd=0.0003, request_id="req_1")
    await usage_writer.flush_usage()

    assert usage_rows_dropped_total._value.get() == dropped_before + 1
    (lost,) = [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]
    assert "req_1" in lost and "usage_log_pkey" in lost
    assert [row["tenant_id"] for row in await _rows(usage_db)] == ["t_copied"] * 3


@pytest.mark.asyncio
async def test_rows_an_earlier_build_kept_go_in_once_even_when_replayed_twice(usage_db):
    lines = [_earlier_line(request_id) for request_id in ("req_a", "req_b")]
    for line in lines:
        usage_writer._outbox.append(line)
    assert await usage_writer.replay_usage_outbox() == 2
    for line in lines:  # what a replayer killed before it trimmed its claim leaves behind
        usage_writer._outbox.append(line)
    assert await usage_writer.replay_usage_outbox() == 0

    rows = [(row["request_id"], row["input_tokens"], str(row["cost_usd_exact"]), row["cost_status"],
             json.loads(row["metadata"])) for row in await _rows(usage_db)]
    assert rows == [("req_a", 100, "0.0003000000", None, {"campaign": "q4"}),
                    ("req_b", 100, "0.0003000000", None, {"campaign": "q4"})]


@pytest.mark.asyncio
async def test_what_the_caps_were_charged_is_stored_beside_an_unknown_cost(logged, usage_db):
    """What app/budget/rebuild.py restores a lost ledger from (MONEY-N4)."""
    await routes._log_usage("t_1", "openai", "gpt-4o", 0, 0, cost_usd=None, cost_status="unknown",
                            charged_usd=0.1234567891)
    await routes._log_usage("t_1", "openai", "gpt-4o", 10, 1, cost_usd=0.5)
    unanswered, served = await _rows(usage_db)
    assert unanswered["cost_usd_exact"] is None and str(unanswered["charged_usd"]) == "0.1234567891"
    assert served["charged_usd"] is None
