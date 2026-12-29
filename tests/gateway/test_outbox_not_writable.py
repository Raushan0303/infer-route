"""An outbox this process may not write (RUN5-1, RUN5-1a): refused at the start, and on a metric when it comes later.

A bind mount or a cluster volume that belongs to root was taken in silence: the instance was ready, its disk gauge
said how much was free, and a kill lost the calls it had at a provider (3 of 3), with nothing to show for it.
"""
import errno
import logging
import os
from pathlib import Path

import pytest
from prometheus_client import CollectorRegistry

from app import main
from app.core.config import settings
from app.gateway import usage_writer
from app.gateway.usage_outbox import UsageOutbox
from app.gateway.usage_writer import UsageOutboxNotWritable, check_usage_outbox
from app.observability.outbox_gauge import FREE_BYTES, OLDEST_ROW_AGE, PENDING_BYTES, WRITABLE, register_outbox_gauge

ROW = {"row": {"request_id": "req_1"}, "created_at": "2026-12-29T08:00:00+00:00"}


@pytest.fixture
def volume(tmp_path):
    if os.geteuid() == 0:
        pytest.skip("root may write to any folder")
    folder = tmp_path / "volume"
    folder.mkdir()
    yield folder
    folder.chmod(0o700)


@pytest.fixture
def outbox(monkeypatch, volume) -> UsageOutbox:
    """The gateway's own, as this build keeps it: with the files of older builds beside it."""
    outbox = usage_writer.usage_outbox_at(str(volume / "usage_outbox.jsonl"))
    monkeypatch.setattr(usage_writer, "_outbox", outbox)
    return outbox


def _refusing(error: int):
    def refuse(*args, **kwargs):
        raise OSError(error, os.strerror(error))
    return refuse


def test_a_volume_that_can_be_written_passes_and_keeps_nothing_of_the_check(outbox, volume):
    check_usage_outbox("keys")
    assert list(volume.iterdir()) == []


def test_the_check_has_bytes_on_the_disk_when_it_syncs(outbox, volume, monkeypatch):
    """An empty file can be made on a disk that takes no byte more."""
    synced = []
    monkeypatch.setattr("app.gateway.usage_outbox.os.fsync", lambda file: synced.append(os.fstat(file).st_size))
    check_usage_outbox("keys")
    assert len(synced) == 1 and synced[0] > 0


def test_a_new_volume_needs_no_folder_made_by_hand(monkeypatch, tmp_path):
    outbox = UsageOutbox(tmp_path / "data" / "inferroute" / "usage_outbox.jsonl")
    monkeypatch.setattr(usage_writer, "_outbox", outbox)
    check_usage_outbox("keys")
    assert outbox.path.parent.is_dir()


@pytest.mark.parametrize("rights", [0o500, 0o000])
def test_keys_mode_refuses_a_folder_it_may_not_write_and_says_who_it_is(outbox, volume, rights):
    volume.chmod(rights)
    with pytest.raises(UsageOutboxNotWritable) as refused:
        check_usage_outbox("keys")
    text = str(refused.value)
    assert str(volume) in text and "Permission denied" in text and f"user {os.getuid()}" in text
    assert "INFERROUTE_USAGE_OUTBOX_PATH" in text


def test_open_mode_starts_with_a_warning(outbox, volume, caplog):
    volume.chmod(0o500)
    check_usage_outbox("open")
    assert "cannot be written" in caplog.text and [r.levelno for r in caplog.records] == [logging.WARNING]


@pytest.mark.parametrize("name", ["usage_outbox.jsonl.v3", "usage_outbox.jsonl.v3.replay.lock"])
def test_a_file_of_another_user_in_a_folder_that_is_its_own_is_refused_too(outbox, volume, name):
    """The folder was given to the gateway's user and what an earlier run as root left in it was not."""
    (volume / name).touch(0o400)
    with pytest.raises(UsageOutboxNotWritable, match=name):
        check_usage_outbox("keys")


def test_an_older_build_s_file_counts_only_when_rows_wait_in_it(outbox, volume):
    """Nothing is written there: an empty one left by a run as root never stopped a deployment, and must not now."""
    old = volume / "usage_outbox.jsonl"
    old.touch(0o400)
    check_usage_outbox("keys")
    old.chmod(0o600)
    old.write_text("{}\n")
    old.chmod(0o400)
    with pytest.raises(UsageOutboxNotWritable):  # a pass stops there, and this build's rows behind it
        check_usage_outbox("keys")


@pytest.mark.parametrize("error", [errno.ENOSPC, errno.EDQUOT])
def test_a_full_disk_does_not_stop_a_start(outbox, monkeypatch, caplog, error):
    """Postgres takes the rows meanwhile, and OutboxDiskLow pages: a restart must not turn that into an outage."""
    monkeypatch.setattr("app.gateway.usage_outbox.os.fsync", _refusing(error))
    check_usage_outbox("keys")
    assert "is full" in caplog.text and "cannot be written" not in caplog.text


def test_a_disk_that_takes_the_bytes_and_cannot_sync_them_is_refused(outbox, volume, monkeypatch):
    monkeypatch.setattr("app.gateway.usage_outbox.os.fsync", _refusing(errno.EIO))
    with pytest.raises(UsageOutboxNotWritable):
        check_usage_outbox("keys")
    assert list(volume.iterdir()) == []


@pytest.mark.asyncio
async def test_the_app_refuses_before_it_opens_a_store(outbox, volume, monkeypatch):
    monkeypatch.setattr(settings, "auth_mode", "keys")
    monkeypatch.setattr(settings, "tenant_id_secret", "s" * 40)
    monkeypatch.setattr(main, "_limits_redis_client", lambda *_: pytest.fail("a store was opened"))
    volume.chmod(0o500)
    with pytest.raises(UsageOutboxNotWritable):
        async with main.lifespan(main.app):
            pass


# -- later, while it runs


@pytest.fixture
def scrape(outbox):
    registry = CollectorRegistry()
    register_outbox_gauge(lambda: outbox, registry)
    return registry.get_sample_value


def test_a_folder_that_changes_hands_later_shows_at_the_next_scrape_without_a_call(outbox, volume, scrape):
    outbox.append(ROW)
    assert scrape(WRITABLE) == 1
    volume.chmod(0o500)
    assert scrape(WRITABLE) == 0 and scrape(FREE_BYTES) > 0  # the disk's room says nothing of it
    volume.chmod(0o700)
    assert scrape(WRITABLE) == 1


def test_a_file_in_it_that_changes_hands_shows_too(outbox, volume, scrape):
    """A command run as root in the container leaves the outbox file root's, in a folder that is still the gateway's."""
    outbox.append(ROW)
    outbox.path.chmod(0o400)
    assert scrape(WRITABLE) == 0


def test_a_folder_it_may_not_even_enter_does_not_fail_the_whole_scrape(outbox, volume, scrape):
    """A 500 on /metrics takes every other series away, and pages for an instance that is down."""
    outbox.append(ROW)
    volume.chmod(0o000)
    assert (scrape(WRITABLE), scrape(PENDING_BYTES), scrape(OLDEST_ROW_AGE)) == (0, 0, 0)


@pytest.mark.parametrize("after_a_row", [False, True])
def test_a_scrape_writes_nothing_while_all_is_well(outbox, volume, scrape, monkeypatch, after_a_row):
    if after_a_row:
        outbox.append(ROW)
    monkeypatch.setattr("app.gateway.usage_outbox.os.fsync", _refusing(errno.EIO))
    before = {path: path.stat().st_mtime_ns for path in [volume, *volume.iterdir()]}
    assert scrape(WRITABLE) == 1
    assert {path: path.stat().st_mtime_ns for path in [volume, *volume.iterdir()]} == before


def test_an_append_the_disk_refused_shows_until_it_takes_one_again(outbox, scrape, monkeypatch):
    """The rights are as they were (a quota, a bad block), so only the write can tell; and no call is needed to mend it."""
    with monkeypatch.context() as broken:
        broken.setattr("app.gateway.group_commit.os.fsync", _refusing(errno.EIO))  # the same os module: the check's too
        with pytest.raises(OSError):
            outbox.append(ROW)
        assert scrape(WRITABLE) == 0
    assert scrape(WRITABLE) == 1
    outbox.append(ROW)
    broken_again = _refusing(errno.EIO)
    monkeypatch.setattr("app.gateway.usage_outbox.os.fsync", broken_again)
    assert scrape(WRITABLE) == 1  # an append went in since: the scrape writes nothing again


def test_the_gateway_s_own_registry_has_it(outbox, volume):
    from prometheus_client import REGISTRY
    assert REGISTRY.get_sample_value(WRITABLE) == 1
    volume.chmod(0o500)
    assert REGISTRY.get_sample_value(WRITABLE) == 0


def test_the_image_gives_its_user_the_folder_it_names():
    """What the shipped image starts with: the check must pass there with a new named volume, which copies the owner."""
    dockerfile = (Path(__file__).resolve().parents[2] / "Dockerfile").read_text()
    assert "--owner=10001 --group=10001 --mode=0700 /var/lib/inferroute" in dockerfile
    assert "INFERROUTE_USAGE_OUTBOX_PATH=/var/lib/inferroute/" in dockerfile and "USER 10001:10001" in dockerfile
