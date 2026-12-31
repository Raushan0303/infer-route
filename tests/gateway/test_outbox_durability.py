"""The usage outbox keeps every row through a crash and through a writer racing a replay (Q-04).

- An append fsyncs the outbox before it returns, after the row is written.
- An append that opened the outbox just before a replay claimed it (renamed
  it aside) writes to the new outbox, not to the claim the replay is reading.
- A process appending while another replays: every row reaches the writer.
- A replay killed with SIGKILL mid-claim leaves the claim, and the next
  replay writes it: rows at least once (usage_log's row_id index makes it
  exactly once), never lost.
"""
import asyncio
import fcntl
import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

from app.gateway import usage_outbox
from app.gateway.usage_outbox import UsageOutbox

ROOT = Path(__file__).resolve().parents[2]


def _env() -> dict:
    return {"PATH": os.environ.get("PATH", ""), "PYTHONPATH": str(ROOT), "PYTHONDONTWRITEBYTECODE": "1"}


def _spawn(tmp_path: Path, source: str, *args: str) -> subprocess.Popen:
    script = tmp_path / f"child_{time.time_ns()}.py"
    script.write_text(textwrap.dedent(source))
    return subprocess.Popen([sys.executable, str(script), *args], cwd=tmp_path, env=_env(),
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def _wait_for(path: Path, child: subprocess.Popen, timeout_s: float = 30.0) -> None:
    deadline = time.monotonic() + timeout_s
    while not path.exists():
        assert child.poll() is None, child.communicate()[1][-2000:]
        assert time.monotonic() < deadline, "the child never got there"
        time.sleep(0.01)


def test_an_append_is_fsynced_after_its_row_is_written(tmp_path, monkeypatch):
    outbox = UsageOutbox(tmp_path / "usage_outbox.jsonl")
    synced = []
    real_fsync = os.fsync

    def spy(fd):
        # What the disk is asked to keep: the outbox's inode, with the row in it.
        synced.append((os.fstat(fd).st_ino, os.fstat(fd).st_size))
        real_fsync(fd)

    monkeypatch.setattr(usage_outbox.os, "fsync", spy)
    outbox.append({"n": 1})
    size = outbox.path.stat().st_size
    assert synced == [(outbox.path.stat().st_ino, size)] and size > 0


_APPENDS_ONE_ROW = '''
    import sys
    from pathlib import Path
    from app.gateway.usage_outbox import UsageOutbox
    outbox, ready = UsageOutbox(sys.argv[1]), Path(sys.argv[2])
    ready.touch()
    outbox.append({"n": "late"})  # opens the outbox, then waits for its lock
'''


def test_an_append_that_waited_out_a_claim_goes_to_the_new_outbox(tmp_path):
    outbox = UsageOutbox(tmp_path / "usage_outbox.jsonl")
    outbox.append({"n": "early"})
    claim = outbox.path.with_name(f"{outbox.path.name}.replaying.{time.time_ns():020d}")
    ready = tmp_path / "ready"
    with open(outbox.path, "a") as held:
        fcntl.flock(held, fcntl.LOCK_EX)  # as a replay's claim holds it
        child = _spawn(tmp_path, _APPENDS_ONE_ROW, str(outbox.path), str(ready))
        _wait_for(ready, child)
        time.sleep(0.5)  # the child has the old file open and waits on its lock
        os.rename(outbox.path, claim)
        fcntl.flock(held, fcntl.LOCK_UN)
    assert child.wait(timeout=30) == 0, child.communicate()[1][-2000:]
    assert [json.loads(line)["n"] for line in claim.read_text().splitlines()] == ["early"]
    assert [json.loads(line)["n"] for line in outbox.path.read_text().splitlines()] == ["late"]


@pytest.mark.asyncio
async def test_a_replay_waits_for_an_append_that_is_half_way_and_then_writes_its_row(tmp_path):
    """A claim made meanwhile held half a row: the replay dropped it as torn and removed the file, and the append
    went on into a file without a name. That bill was gone."""
    outbox = UsageOutbox(tmp_path / "usage_outbox.jsonl")
    outbox.append({"n": "early"})
    written: list[str] = []

    async def write(row: dict) -> None:
        written.append(row["n"])

    with open(outbox.path, "ab", buffering=0) as appending:  # noqa: ASYNC230 - the other process
        fcntl.flock(appending, fcntl.LOCK_EX)  # as an append in another process holds it
        appending.write(b'{"n": ')
        replay = asyncio.create_task(outbox.replay(write))
        await asyncio.sleep(0.3)
        assert not replay.done() and written == []
        appending.write(b'"late"}\n')
        fcntl.flock(appending, fcntl.LOCK_UN)
    assert await asyncio.wait_for(replay, 30) == 2
    assert written == ["early", "late"]


_APPENDS_MANY = '''
    import sys
    from app.gateway.usage_outbox import UsageOutbox
    outbox = UsageOutbox(sys.argv[1])
    for n in range(int(sys.argv[2])):
        outbox.append({"n": n})
'''


@pytest.mark.asyncio
async def test_a_process_appending_while_another_replays_loses_no_row(tmp_path):
    outbox = UsageOutbox(tmp_path / "usage_outbox.jsonl")
    written = []

    async def write(rows):
        written.extend(row["n"] for row in rows)

    rows = 400
    child = _spawn(tmp_path, _APPENDS_MANY, str(outbox.path), str(rows))
    while child.poll() is None:
        await outbox.replay_batches(write, 7)
    assert child.returncode == 0, child.communicate()[1][-2000:]
    await outbox.replay_batches(write, 7)
    assert sorted(written) == list(range(rows))  # each row once, none lost
    assert not outbox.pending()


_DIES_MID_REPLAY = '''
    import asyncio, json, os, signal, sys
    from app.gateway.usage_outbox import UsageOutbox

    async def main():
        outbox, written = UsageOutbox(sys.argv[1]), open(sys.argv[2], "a")
        batches = 0

        async def write(rows):
            nonlocal batches
            batches += 1
            if batches == 2:
                os.kill(os.getpid(), signal.SIGKILL)  # mid replay: one batch written, the claim not trimmed
            written.write("".join(json.dumps(row) + "\\n" for row in rows))
            written.flush()

        await outbox.replay_batches(write, 3)

    asyncio.run(main())
'''


@pytest.mark.asyncio
async def test_a_replay_killed_mid_claim_leaves_it_for_the_next_replay(tmp_path):
    outbox = UsageOutbox(tmp_path / "usage_outbox.jsonl")
    for n in range(10):
        outbox.append({"n": n})
    first_pass = tmp_path / "written_by_the_dead_replay.jsonl"
    child = _spawn(tmp_path, _DIES_MID_REPLAY, str(outbox.path), str(first_pass))
    assert child.wait(timeout=60) == -signal.SIGKILL, child.communicate()[1][-2000:]
    assert [json.loads(line)["n"] for line in first_pass.read_text().splitlines()] == [0, 1, 2]
    assert outbox.pending()  # the claim is still there, whole

    written = []

    async def write(rows):
        written.extend(row["n"] for row in rows)

    result = await outbox.replay_batches(write, 3)  # the dead process's replay lock went with it
    assert result.finished and written == list(range(10))  # 0-2 again: at least once, deduped by row_id
    assert not outbox.pending()
