"""UsageOutbox: rows kept while Postgres is away are written later, in order, at least once."""
import asyncio
from types import SimpleNamespace

import pytest

from app.gateway import usage_outbox
from app.gateway.usage_outbox import UsageOutbox


@pytest.fixture
def outbox(tmp_path):
    return UsageOutbox(tmp_path / "usage_outbox.jsonl")


def keep(outbox: UsageOutbox, *ids: str) -> None:
    for row_id in ids:
        outbox.append({"id": row_id})


class Postgres:
    """Takes rows until told to go away; `hold` makes each write wait (an INSERT in flight)."""

    def __init__(self, *, away_at: str | None = None, hold: asyncio.Event | None = None):
        self.rows: list[str] = []
        self.away_at = away_at
        self.hold = hold

    async def write(self, row: dict) -> None:
        if row["id"] == self.away_at:
            raise ConnectionError("Postgres went away")
        if self.hold is not None:
            await self.hold.wait()
        self.rows.append(row["id"])


@pytest.mark.asyncio
async def test_rows_are_written_oldest_first_and_the_outbox_empties(outbox):
    keep(outbox, "a", "b", "c")
    postgres = Postgres()
    assert await outbox.replay(postgres.write) == 3
    assert postgres.rows == ["a", "b", "c"]
    assert not outbox.pending()


@pytest.mark.asyncio
async def test_a_replay_that_stops_keeps_the_rest_and_the_next_one_starts_there(outbox):
    keep(outbox, "a", "b", "c")
    assert await outbox.replay(Postgres(away_at="b").write) == 1
    keep(outbox, "d")  # made after the first replay stopped
    postgres = Postgres()
    assert await outbox.replay(postgres.write) == 3
    assert postgres.rows == ["b", "c", "d"]  # "a" not again, the order kept


@pytest.mark.asyncio
async def test_a_replay_cancelled_at_shutdown_keeps_every_row_it_did_not_finish(outbox):
    keep(outbox, "a", "b")
    hold = asyncio.Event()
    replay = asyncio.create_task(outbox.replay(Postgres(hold=hold).write))
    await asyncio.sleep(0.01)  # "a" is in flight
    replay.cancel()
    with pytest.raises(asyncio.CancelledError):
        await replay
    postgres = Postgres()
    assert await outbox.replay(postgres.write) == 2
    assert postgres.rows == ["a", "b"]  # "a" may have gone in: at least once, never lost


@pytest.mark.asyncio
async def test_a_claim_left_by_a_process_that_died_mid_replay_is_written_first(outbox, tmp_path):
    # What a replayer killed mid-way leaves: its claim, and no lock (it died with the process).
    (tmp_path / "usage_outbox.jsonl.replaying.00000000000000000001").write_text('{"id": "old"}\n')
    keep(outbox, "new")
    assert outbox.pending()
    postgres = Postgres()
    assert await outbox.replay(postgres.write) == 2
    assert postgres.rows == ["old", "new"]
    assert not outbox.pending()


@pytest.mark.asyncio
async def test_one_replay_at_a_time(outbox):
    keep(outbox, "a")
    hold = asyncio.Event()
    first = asyncio.create_task(outbox.replay(Postgres(hold=hold).write))
    await asyncio.sleep(0.01)
    assert await outbox.replay(Postgres().write) == 0  # does not wait, and does not write "a" twice
    hold.set()
    assert await first == 1


@pytest.mark.asyncio
async def test_a_line_torn_by_a_crash_mid_append_is_dropped_and_the_rest_written(outbox, caplog):
    outbox.path.write_text('{"id": "a"}\n{"id": "b\n{"id": "c"}\n')
    postgres = Postgres()
    assert await outbox.replay(postgres.write) == 2
    assert postgres.rows == ["a", "c"]
    assert "unreadable line" in caplog.text


@pytest.mark.parametrize("free, writable, takes", [
    (512, True, True), (511, True, False), (512, False, False), (511, False, False), (None, True, False)])
def test_the_volume_takes_rows_with_its_floor_free_and_leave_to_write(monkeypatch, tmp_path, free, writable, takes):
    def disk_usage(folder):
        if free is None:
            raise OSError(5, "Input/output error")
        return SimpleNamespace(free=free)

    monkeypatch.setattr(usage_outbox.shutil, "disk_usage", disk_usage)
    monkeypatch.setattr(usage_outbox.os, "access", lambda folder, mode: writable)
    assert usage_outbox.takes_rows(tmp_path / "outbox.jsonl", 512) is takes
