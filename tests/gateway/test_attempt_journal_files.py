"""The attempt journal's files: made where they belong, one per process, and none left behind (QUAL-SURVIVORS).

Planted bugs in these passed the suite. Each would lose an attempt's line, or
leave files that nobody bills and nobody deletes. What a line promises once it
is written is test_attempt_journal_sync.py's.
"""
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from app.gateway import attempt_journal
from app.gateway.attempt_journal import AttemptJournal, take_orphans


def _rows(outbox: Path) -> list[list[str]]:
    """The open attempts of each journal beside `outbox` that no process holds."""
    orphans = take_orphans(outbox, own=None)
    rows = [[attempt["row_id"] for attempt in orphan.open_attempts()] for orphan in orphans]
    for orphan in orphans:
        orphan.release()
    return rows


def test_the_first_attempt_makes_the_folders_the_outbox_is_configured_in(tmp_path):
    outbox = tmp_path / "var" / "lib" / "outbox.jsonl"
    for row_id in ("one process", "the next, in the same folder"):
        journal = AttemptJournal(outbox)
        journal.begin({"row_id": row_id})
        journal.close()
    assert _rows(outbox) == [["one process"], ["the next, in the same folder"]]


def test_a_closed_journal_holds_every_line_and_no_lock(tmp_path):
    outbox = tmp_path / "outbox.jsonl"
    journal = AttemptJournal(outbox)
    for row_id in ("open", "ended"):
        journal.begin({"row_id": row_id})
    assert _rows(outbox) == []  # its process lives: nobody may bill its attempts
    journal.end("ended")
    journal.close()
    assert _rows(outbox) == [["open"]]


def test_a_forked_child_writes_a_journal_of_its_own(tmp_path):
    """The parent's lock is the parent's life: a line the child put in its file would be judged by that."""
    outbox = tmp_path / "outbox.jsonl"
    script = textwrap.dedent("""
        import os, signal, sys
        from pathlib import Path
        from app.gateway.attempt_journal import AttemptJournal
        journal = AttemptJournal(Path(sys.argv[1]))
        journal.begin({"row_id": "parent"})
        child = os.fork()
        if child == 0:
            signal.alarm(60)  # a child that waits for ever ends here, and fails the test
            journal.begin({"row_id": "child"})
            os._exit(0)
        _, status = os.waitpid(child, 0)
        journal.begin({"row_id": "parent again"})
        sys.exit(1 if status else 0)
    """)
    root = Path(attempt_journal.__file__).parents[2]
    env = os.environ | {"PYTHONPATH": os.pathsep.join([str(root), os.environ.get("PYTHONPATH", "")])}
    done = subprocess.run([sys.executable, "-W", "ignore", "-c", script, str(outbox)], env=env, cwd=tmp_path,
                          capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    assert sorted(_rows(outbox)) == [["child"], ["parent", "parent again"]]


def test_a_journal_that_cannot_be_put_in_place_refuses_the_call_and_leaves_no_file(tmp_path, monkeypatch):
    journal = AttemptJournal(tmp_path / "outbox.jsonl")

    def refuses(source, target):
        raise OSError("read-only")

    monkeypatch.setattr(os, "replace", refuses)
    with pytest.raises(OSError, match="read-only"):
        journal.begin({"row_id": "refused"})
    assert list(tmp_path.iterdir()) == []
    monkeypatch.undo()
    journal.begin({"row_id": "taken"})  # the next call is not held to the last one's failure
    journal.close()
    assert _rows(tmp_path / "outbox.jsonl") == [["taken"]]


def test_a_running_process_takes_a_dead_ones_journal_and_leaves_its_own(tmp_path):
    outbox = tmp_path / "outbox.jsonl"
    own = AttemptJournal(outbox)
    own.begin({"row_id": "in flight here"})
    dead = tmp_path / "outbox.jsonl.attempts.1.1"
    dead.write_text('{"begin": {"row_id": "a"}}\n')
    [orphan] = take_orphans(outbox, own=own.path)
    assert orphan.path == dead and [attempt["row_id"] for attempt in orphan.open_attempts()] == ["a"]
    orphan.release()
    own.close()


def test_a_line_that_is_no_attempt_does_not_hide_those_that_are(tmp_path):
    outbox = tmp_path / "outbox.jsonl"
    path = tmp_path / "outbox.jsonl.attempts.1.1"
    path.write_text('{"begin": {"row_id": "a"}}\n[1]\n7\n{"begin": "b"}\n{"begin": {}}\n{"end": "never begun"}\n'
                    '{"begin": {"row_id": "c"}}\n{"end": "a"}\n{"begin": {"row')
    assert _rows(outbox) == [["c"]]


def test_a_journal_that_is_gone_already_can_still_be_removed(tmp_path):
    (tmp_path / "outbox.jsonl.attempts.1.1").write_text('{"begin": {"row_id": "a"}}\n')
    [orphan] = take_orphans(tmp_path / "outbox.jsonl", own=None)
    orphan.path.unlink()
    orphan.remove()  # its attempts are billed: an error here would only have them billed again
    assert take_orphans(tmp_path / "outbox.jsonl", own=None) == []


def test_only_the_file_that_has_the_name_now_is_the_journal(tmp_path):
    path = tmp_path / "journal"
    with path.open("w") as handle:
        assert attempt_journal._names(path, handle)
        path.rename(tmp_path / "old")
        assert not attempt_journal._names(path, handle)  # removed by whoever billed it
        path.write_text("")
        assert not attempt_journal._names(path, handle)  # replaced by a compaction
