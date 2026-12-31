"""A usage row and usage_log's columns, against a real Postgres: over-long text costs a label's end, never the row.

Skipped without INFERROUTE_TEST_POSTGRES_DSN (tests/postgres_server.py).
"""
import dataclasses
import uuid
from datetime import datetime, timezone

import pytest

from app.gateway import usage_writer
from app.gateway.usage_row import OUTBOX_LINE_FIELDS, UsageRow, outbox_file
from app.gateway.usage_writer import interrupted_row
from app.observability.log_writer import ONLY_RECORD
from tests.gateway.test_usage_log_postgres import _rows, usage_db  # noqa: F401 - usage_db is a fixture

MADE = datetime(2026, 12, 27, 9, tzinfo=timezone.utc)


async def _column_widths(db) -> dict[str, int]:
    """usage_log's text columns and how many characters each holds, as Postgres has them."""
    pool = await db.get_pool()
    async with pool.acquire() as conn:
        columns = await conn.fetch(
            "SELECT column_name, character_maximum_length AS width FROM information_schema.columns "
            "WHERE table_name = 'usage_log' AND data_type = 'character varying'")
    return {column["column_name"]: column["width"] for column in columns}


@pytest.mark.asyncio
async def test_a_row_too_long_in_every_text_column_is_stored_with_each_label_as_full_as_its_column(usage_db):  # noqa: F811
    widths = await _column_widths(usage_db)
    assert len(widths) >= 13
    # Every one of them is a field of the row, so none can be left out here.
    row = UsageRow(input_tokens=1000, output_tokens=200, cost_usd=0.004,
                   **{name: "x" * (width + 50) for name, width in widths.items()})
    assert await usage_writer._insert_storable(row, MADE) == 1
    [stored] = await _rows(usage_db)
    assert {name: len(stored[name]) for name in widths} == widths
    assert (stored["sanitized"], stored["input_tokens"], stored["output_tokens"]) == (True, 1000, 200)


@pytest.mark.asyncio
async def test_a_call_its_process_died_during_is_stored_as_the_tenant_s_own_with_no_tokens(usage_db):  # noqa: F811
    row, made = interrupted_row({"tenant_id": "t_1", "provider": "openai", "model": "gpt-4o", "bound_usd": 0.5,
                                 "row_id": str(uuid.uuid4()), "created_at": MADE.isoformat()})
    assert await usage_writer._insert_storable(row, made) == 1
    [stored] = await _rows(usage_db)
    # What it used is not known, so no count is made up; and it was stored as written, for the tenant's own call.
    assert [stored[name] for name in ("input_tokens", "output_tokens", "total_tokens", "cache_read_tokens",
                                      "cache_write_tokens", "cache_write_1h_tokens", "part")] == [0] * 7
    assert (stored["cache_hit"], stored["sanitized"], stored["purpose"]) == (False, False, "tenant")


@pytest.mark.asyncio
async def test_a_line_from_before_the_bill_of_record_is_the_tenant_s_own_first_part(usage_db):  # noqa: F811
    newest = dataclasses.asdict(UsageRow("t_1", "anthropic", "claude-sonnet-5-5", 10, 2, cost_usd=0.001))
    line = {"v": 1, "created_at": MADE.isoformat(),
            "row": {name: newest[name] for name in OUTBOX_LINE_FIELDS[1]}}
    usage_writer._outbox.append(line)
    [stored] = await _rows(usage_db)
    assert (stored["purpose"], stored["part"], stored["cache_write_1h_tokens"]) == ("tenant", 0, 0)
    assert (stored["unit_prices"], stored["price_version"], stored["region"]) == (None, None, None)


def test_each_line_format_keeps_the_file_the_build_that_wrote_it_drains():
    # Literal names: a build already running looks for its rows under these, whatever this one does.
    assert [outbox_file("/data/usage_outbox.jsonl", version) for version in (1, 2, 3)] == \
        ["/data/usage_outbox.jsonl", "/data/usage_outbox.jsonl.v2", "/data/usage_outbox.jsonl.v3"]


@pytest.mark.asyncio
@pytest.mark.parametrize("version", [0, -1, "3"])
async def test_a_line_whose_format_is_no_format_is_dropped_saying_so(version, caplog):
    usage_writer._outbox.append({"v": version, "row": UsageRow("t_1", "p", "m", 1, 1).to_outbox(),
                                 "created_at": MADE.isoformat()})
    assert await usage_writer.flush_usage() == 0
    # Whoever puts the row in by hand is told what was wrong with the line, and has the line.
    [record] = [r for r in caplog.records if "is not a usage row and was dropped" in r.getMessage()]
    dropped = record.getMessage()
    assert getattr(record, ONLY_RECORD)
    assert f"an outbox line's format is a positive number, not {version!r}" in dropped and '"tenant_id": "t_1"' in dropped
