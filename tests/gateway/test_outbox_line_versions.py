"""Each outbox line says its format, and no build drops a line of a format it does not know (OP-07).

A format's file is `<INFERROUTE_USAGE_OUTBOX_PATH>.v<n>` (app/gateway/routes.py usage_outbox_at):
a build writes its newest and drains every older one, so an older build never claims a line it cannot read.
"""
import dataclasses
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from app.gateway import routes, usage_writer
from app.gateway.usage_outbox import UsageOutbox
from app.gateway.usage_row import OUTBOX_LINE_FIELDS, OUTBOX_LINE_VERSION, UsageRow, outbox_file
from app.observability.metrics import usage_rows_dropped_total
from tests.gateway.test_outbox_rollout import FIELDS_AT_720CEAD, RecordingDB

MADE = datetime(2026, 12, 26, 8, tzinfo=timezone.utc).isoformat()


def _lines(path: str | Path) -> list[dict]:
    """The lines a small local outbox file holds (a test's, read at once)."""
    return [json.loads(text) for text in Path(path).read_text().splitlines()]


def test_a_change_to_the_row_s_fields_is_a_new_line_format():
    # C-OUTBOX-ROUND1-LINES: fields were added and an older build, sharing the file, dropped the rows.
    # Add a field to UsageRow and this fails until OUTBOX_LINE_FIELDS lists a new format (and so a new file).
    assert OUTBOX_LINE_FIELDS[OUTBOX_LINE_VERSION] == tuple(f.name for f in dataclasses.fields(UsageRow))
    assert set(OUTBOX_LINE_FIELDS[1]) == FIELDS_AT_720CEAD
    assert sorted(OUTBOX_LINE_FIELDS) == list(range(1, OUTBOX_LINE_VERSION + 1))


def test_each_format_has_its_own_file_and_a_build_drains_the_older_ones(tmp_path):
    configured = str(tmp_path / "usage_outbox.jsonl")
    outbox = usage_writer.usage_outbox_at(configured)
    assert outbox.path.name == f"usage_outbox.jsonl.v{OUTBOX_LINE_VERSION}"
    assert [str(p) for p in outbox.paths()] == [outbox_file(configured, v) for v in range(1, OUTBOX_LINE_VERSION + 1)]


def _line(version: int | None, request_id: str, **extra) -> dict:
    row = dataclasses.asdict(UsageRow("t_1", "openai", "gpt-4o-mini", 3, 1, request_id=request_id))
    row = {name: value for name, value in row.items() if version is None or name in OUTBOX_LINE_FIELDS[version]}
    line = {"row": {**row, **extra}, "created_at": MADE}
    return line if version is None else {"v": version, **line}


@pytest.mark.asyncio
async def test_a_kept_row_s_line_says_its_format(monkeypatch):
    monkeypatch.setattr(usage_writer._writer, "notify", lambda rows=1: None)  # the line is what is checked here
    await routes._log_usage("t_1", "openai", "gpt-4o-mini", 3, 1, request_id="req_v")
    (line,) = _lines(usage_writer._outbox.path)
    assert line["v"] == OUTBOX_LINE_VERSION and line["row"]["request_id"] == "req_v"


@pytest.mark.asyncio
async def test_lines_of_every_format_this_build_knows_are_written(monkeypatch):
    database = RecordingDB()
    monkeypatch.setattr(usage_writer, "db", database)
    for line in (_line(None, "req_unversioned"), _line(1, "req_v1"), _line(OUTBOX_LINE_VERSION, "req_v2")):
        usage_writer._outbox.append(line)
    assert await usage_writer.flush_usage() == 3
    assert sorted(args[10] for args in database.rows) == ["req_unversioned", "req_v1", "req_v2"]


@pytest.mark.asyncio
async def test_a_line_of_a_newer_format_is_moved_to_that_format_s_file_never_dropped(monkeypatch):
    database = RecordingDB()
    monkeypatch.setattr(usage_writer, "db", database)
    newer = {"v": OUTBOX_LINE_VERSION + 1, "row": {"tenant_id": "t_1", "a_field_from_later": 1}, "created_at": MADE}
    usage_writer._outbox.append(newer)
    usage_writer._outbox.append(_line(OUTBOX_LINE_VERSION, "req_now"))
    dropped = usage_rows_dropped_total._value.get()
    assert await usage_writer.flush_usage() == 1
    assert [args[10] for args in database.rows] == ["req_now"]
    assert usage_rows_dropped_total._value.get() == dropped  # it used to be a TypeError, and dropped
    target = outbox_file(str(usage_writer._outbox.path), OUTBOX_LINE_VERSION + 1)
    assert _lines(target) == [newer]


@pytest.mark.asyncio
async def test_a_line_with_a_field_its_format_does_not_have_is_not_a_row(monkeypatch):
    monkeypatch.setattr(usage_writer, "db", RecordingDB())
    usage_writer._outbox.append(_line(1, "req_odd", purpose="tenant"))  # format 1 has no purpose
    dropped = usage_rows_dropped_total._value.get()
    assert await usage_writer.flush_usage() == 0
    assert usage_rows_dropped_total._value.get() == dropped + 1


@pytest.mark.asyncio
async def test_a_dead_process_of_an_older_format_has_its_open_attempts_billed(tmp_path):
    # When the format moves on, the older build's journals sit beside the older file.
    older = tmp_path / "usage_outbox.jsonl.v2"
    journal = tmp_path / "usage_outbox.jsonl.v2.attempts.4242.1"
    journal.write_text(json.dumps({"begin": {"row_id": "r-1", "tenant_id": "t_1"}}) + "\n")  # nobody holds its lock
    outbox = UsageOutbox(tmp_path / "usage_outbox.jsonl.v3", earlier=[older])
    assert outbox.has_journals()
    settled = []

    async def settle(orphans) -> int:
        settled.extend(orphan.path for orphan in orphans)
        return 0

    async def write_batch(rows):
        return None

    await outbox.replay_batches(write_batch, 10, settle_orphans=settle)
    assert settled == [journal]
