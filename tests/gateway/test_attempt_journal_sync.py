"""An attempt line is on the disk, not just in the kernel's memory, before its provider call starts (QUAL-SURVIVORS).

The journal exists for a process, or a machine, that dies mid-call: a line
that only reached the page cache is lost with the machine, and the call is
billed by the provider and never by the gateway. Removing the sync passed the
whole suite, because a test that reads the file back reads the page cache.
So these watch os.fsync itself: which file, and how much of it was there.
"""
import os
from pathlib import Path

import pytest

from app.gateway import attempt_journal
from app.gateway.attempt_journal import AttemptJournal


@pytest.fixture
def synced(monkeypatch):
    """inode -> its size at its last fsync."""
    sizes: dict[int, int] = {}
    real = os.fsync

    def fsync(fd):
        real(fd)
        stat = os.fstat(fd)
        sizes[stat.st_ino] = stat.st_size

    monkeypatch.setattr(os, "fsync", fsync)
    return sizes


@pytest.fixture
def journal(tmp_path):
    journal = AttemptJournal(tmp_path / "usage_outbox.jsonl")
    yield journal
    journal.close()


def _synced_text(journal: AttemptJournal, synced: dict[int, int]) -> str:
    """What the journal's file held when it was last synced: what a machine that stops now keeps."""
    inode = os.stat(journal.path).st_ino
    return journal.path.read_bytes()[:synced.get(inode, 0)].decode()


def _synced_when_renamed(monkeypatch, synced: dict[int, int]) -> list[str]:
    """Collects, for each file renamed into place, the part of it that was synced by then."""
    texts: list[str] = []
    real = os.replace

    def replace(source, target):
        texts.append(Path(source).read_bytes()[:synced.get(os.stat(source).st_ino, 0)].decode())
        real(source, target)

    monkeypatch.setattr(os, "replace", replace)
    return texts


def test_every_attempt_is_synced_before_begin_returns(journal, synced):
    for row_id in ("first", "second", "third"):
        journal.begin({"row_id": row_id})
        assert f'"{row_id}"' in _synced_text(journal, synced)


def test_a_rewritten_journal_is_synced_with_every_open_attempt_in_it(journal, synced, monkeypatch):
    # The rewrite replaces the only copy of the lines: unsynced, a power cut would lose all of them at once.
    monkeypatch.setattr(attempt_journal, "COMPACT_AT_BYTES", 1)
    journal.begin({"row_id": "stays"})
    put_in_place = _synced_when_renamed(monkeypatch, synced)
    before = os.stat(journal.path).st_ino
    journal.begin({"row_id": "ends"})
    journal.end("ends")
    journal.begin({"row_id": "later"})  # by now the rewrite is done, whoever does it
    assert os.stat(journal.path).st_ino != before
    assert '"stays"' in _synced_text(journal, synced) and '"later"' in _synced_text(journal, synced)
    assert put_in_place and all('"stays"' in text for text in put_in_place)  # before it took the old one's name
