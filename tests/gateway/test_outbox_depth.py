"""What the usage outbox says about the rows that wait: how many, how old the oldest is, and what it does with bad lines.

An operator's alert on the oldest waiting row reads this (app/observability/outbox_gauge.py).
"""
import json
import os
from datetime import datetime, timedelta, timezone

import pytest

from app.gateway import usage_outbox
from app.gateway.usage_outbox import BatchCutShort, ReplayResult, UsageOutbox, Waiting, _LineCounter

NOON = datetime(2026, 12, 27, 12, tzinfo=timezone.utc)


def kept(name: str, minutes_ago: int) -> dict:
    return {"id": name, "created_at": (NOON - timedelta(minutes=minutes_ago)).isoformat()}


async def away(rows: list[dict]) -> None:
    raise ConnectionError("Postgres is away")


@pytest.mark.asyncio
async def test_the_oldest_row_is_found_in_whichever_file_it_waits(tmp_path):
    older_build = UsageOutbox(tmp_path / "usage_outbox.jsonl")
    outbox = UsageOutbox(tmp_path / "usage_outbox.jsonl.v2", earlier=[tmp_path / "usage_outbox.jsonl"])
    assert outbox.waiting() == Waiting(0, None) and outbox.oldest_row_at() is None

    outbox.append(kept("claimed", 10))
    assert not (await outbox.replay_batches(away, 10)).finished  # an outage's pass: the row waits in a claim
    outbox.append(kept("new", 5))
    assert outbox.waiting() == Waiting(2, NOON - timedelta(minutes=10))
    assert outbox.oldest_row_at() == NOON - timedelta(minutes=10)

    older_build.append(kept("an older build's", 30))
    assert outbox.waiting() == Waiting(3, NOON - timedelta(minutes=30))
    assert outbox.oldest_row_at() == NOON - timedelta(minutes=30)


@pytest.mark.parametrize("first_line", [
    '{"id": "a"}',  # does not say when
    '{"id": "a", "created_at": "2026-12-27T09:00:00"}',  # nor in which time zone: it cannot be compared
    '{"id": "a", "created_at": "yesterday"}', '{"id": "a", "created_at": 5}', "[]", "{torn",
])
def test_a_row_that_does_not_say_when_it_was_made_is_counted_and_has_no_age(tmp_path, first_line):
    outbox = UsageOutbox(tmp_path / "usage_outbox.jsonl")
    outbox.path.write_text(first_line + "\n")
    assert outbox.waiting() == Waiting(1, None) and outbox.oldest_row_at() is None


@pytest.mark.asyncio
async def test_a_pass_with_nothing_to_do_is_not_held_up_by_another_build_s_pass(tmp_path):
    # An older build's worker is at work on its own file, where nothing waits for this one. Reported as busy,
    # the writer would run a pass every batch window for as long as that goes on.
    older_build = UsageOutbox(tmp_path / "usage_outbox.jsonl")
    outbox = UsageOutbox(tmp_path / "usage_outbox.jsonl.v2", earlier=[older_build.path])

    async def nothing_left(orphans) -> int:
        return 0

    held = older_build._replay_lock()
    try:
        result = await outbox.replay_batches(away, 10, settle_orphans=nothing_left)
    finally:
        held.close()
    assert result == ReplayResult(written=0, finished=True, busy=False)


@pytest.mark.asyncio
async def test_a_pass_says_how_many_rows_it_wrote_from_every_file_and_every_dead_process(tmp_path):
    older_build = UsageOutbox(tmp_path / "usage_outbox.jsonl")
    outbox = UsageOutbox(tmp_path / "usage_outbox.jsonl.v2", earlier=[older_build.path])
    for name in ("a", "b"):
        older_build.append(kept(name, 9))
    for name in ("c", "d", "e"):
        outbox.append(kept(name, 5))
    for box in (older_build, outbox):  # each left by a process that died during one call
        journal = box.path.with_name(f"{box.path.name}.attempts.4242.1")
        journal.write_text(json.dumps({"begin": {"row_id": "r", "tenant_id": "t_1"}}) + "\n")
    taken: list[dict] = []

    async def write(rows: list[dict]) -> None:
        taken.extend(rows)

    async def bill_each(orphans) -> int:
        return len(orphans)

    result = await outbox.replay_batches(write, 2, settle_orphans=bill_each)
    assert [row["id"] for row in taken] == ["a", "b", "c", "d", "e"]
    assert result == ReplayResult(written=7, finished=True, busy=False)


@pytest.mark.asyncio
async def test_a_first_row_makes_the_directory_it_is_kept_in(tmp_path):
    # A new volume is empty: the row must not need a directory somebody made by hand.
    outbox = UsageOutbox(tmp_path / "data" / "inferroute" / "usage_outbox.jsonl")
    assert await outbox.replay_batches(away, 10) == ReplayResult(written=0, finished=True)  # nothing there yet
    fresh = UsageOutbox(tmp_path / "other" / "inferroute" / "usage_outbox.jsonl")
    fresh.append(kept("a", 1))
    assert fresh.waiting().rows == 1


@pytest.mark.asyncio
async def test_a_batch_cut_short_after_its_last_row_is_not_written_again(tmp_path):
    outbox = UsageOutbox(tmp_path / "usage_outbox.jsonl")
    for name in ("a", "b", "c"):
        outbox.append(kept(name, 1))

    async def two_then_stop(rows: list[dict]) -> None:
        raise BatchCutShort(len(rows)) from ConnectionError("Postgres went away")

    result = await outbox.replay_batches(two_then_stop, 2)
    assert (result.written, result.finished) == (2, False)
    left: list[dict] = []

    async def write(rows: list[dict]) -> None:
        left.extend(rows)

    assert (await outbox.replay_batches(write, 2)).finished
    assert [row["id"] for row in left] == ["c"]


@pytest.mark.asyncio
async def test_a_claim_removed_by_hand_while_it_is_written_ends_the_pass_all_the_same(tmp_path):
    outbox = UsageOutbox(tmp_path / "usage_outbox.jsonl")
    outbox.append(kept("a", 1))

    async def write(rows: list[dict]) -> None:
        for claim in tmp_path.glob("*.replaying.*"):
            claim.unlink()

    assert await outbox.replay_batches(write, 10) == ReplayResult(written=1, finished=True)


def _rows(count: int, start: int = 0) -> str:
    return "".join(json.dumps({"n": n, "pad": "x" * 300}) + "\n" for n in range(start, start + count))


def test_the_depth_is_right_when_a_file_is_replaced_by_a_longer_one(tmp_path):
    # Between two scrapes the outbox was claimed and written, and more rows came in than the last one had.
    outbox = UsageOutbox(tmp_path / "usage_outbox.jsonl")
    outbox.path.write_text(_rows(2))
    assert outbox.waiting().rows == 2
    staged = tmp_path / "staged"
    staged.write_text(_rows(5, start=10))
    staged.replace(outbox.path)
    assert outbox.waiting().rows == 5


@pytest.mark.parametrize("left", [2, 200], ids=["inside the head", "past the head"])
def test_the_depth_is_right_after_a_write_the_disk_refused_was_cut_back(tmp_path, left):
    # The count knows a file by its first bytes: shorter than those it is another file, longer it is the same one.
    assert (len(_rows(left)) > _LineCounter._HEAD_BYTES) is (left == 200)
    outbox = UsageOutbox(tmp_path / "usage_outbox.jsonl")
    outbox.path.write_text(_rows(left + 2))
    assert outbox.waiting().rows == left + 2
    with open(outbox.path, "r+b") as f:  # the same file, shorter
        f.truncate(len(_rows(left)))
    assert outbox.waiting().rows == left


def test_a_scrape_with_nothing_new_reads_none_of_the_rows_again(tmp_path):
    outbox = UsageOutbox(tmp_path / "usage_outbox.jsonl")
    outbox.path.write_text(_rows(10))
    assert outbox.waiting().rows == 10
    data = outbox.path.read_bytes()
    with open(outbox.path, "r+b") as f:  # a newline blanked in place: a count that read the file again would miss it
        f.seek(data.index(b"\n", len(data) // 2))
        f.write(b" ")
    assert outbox.waiting().rows == 10


@pytest.mark.asyncio
async def test_an_empty_outbox_file_is_nothing_that_waits(tmp_path):
    outbox = UsageOutbox(tmp_path / "usage_outbox.jsonl")
    outbox.path.touch()
    assert not outbox.pending()  # else the writer would look again for ever
    assert await outbox.replay_batches(away, 10) == ReplayResult(written=0, finished=True)
    assert not outbox.pending()


@pytest.mark.asyncio
async def test_the_rows_a_stopped_pass_keeps_are_on_disk_before_they_replace_the_claim(tmp_path, monkeypatch):
    # Power lost just after the rename must not leave a claim with nothing in it.
    outbox = UsageOutbox(tmp_path / "usage_outbox.jsonl")
    for name in ("a", "b", "c"):
        outbox.append(kept(name, 1))
    synced: dict[int, int] = {}  # inode -> its size when the disk was last asked to keep it
    real_fsync = os.fsync

    def spy(fd: int) -> None:
        synced[os.fstat(fd).st_ino] = os.fstat(fd).st_size
        real_fsync(fd)

    monkeypatch.setattr(usage_outbox.os, "fsync", spy)

    async def one_then_stop(rows: list[dict]) -> None:
        raise BatchCutShort(1) from ConnectionError("Postgres went away")

    await outbox.replay_batches(one_then_stop, 10)
    [claim] = tmp_path.glob("*.replaying.*")
    assert [json.loads(line)["id"] for line in claim.read_text().splitlines()] == ["b", "c"]
    assert synced.get(claim.stat().st_ino) == claim.stat().st_size
