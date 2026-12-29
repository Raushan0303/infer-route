"""An outbox this process may not write (RUN5-1, RUN5-1a): refused at the start, and on a metric when it comes later.

A bind mount or a cluster volume that belongs to root was taken in silence: the instance was ready, its disk gauge
said how much was free, and a kill lost the calls it had at a provider (3 of 3), with nothing to show for it.

And what an earlier process left there that this one may not read: one such file held back every row behind it, with
all gauges as in good health (20 calls answered, 0 rows in Postgres).
"""
import errno
import io
import json
import logging
import os
from pathlib import Path

import pytest
from prometheus_client import CollectorRegistry

from app import main
from app.core.config import settings
from app.budget.ledger import budget_scopes
from app.gateway import usage_writer
from app.gateway.attempt_journal import take_orphans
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


def test_a_volume_that_can_be_written_passes_and_keeps_no_row_of_the_check(outbox, volume, caplog):
    check_usage_outbox("keys")
    assert list(volume.iterdir()) == [outbox.path] and not outbox.pending() and caplog.records == []


def test_the_check_has_bytes_on_the_disk_when_it_syncs(outbox, volume, monkeypatch):
    """An empty file can be made on a disk that takes no byte more."""
    synced = []
    monkeypatch.setattr("app.gateway.usage_outbox.os.fsync", lambda file: synced.append(os.fstat(file).st_size))
    check_usage_outbox("keys")
    assert synced[0] > 0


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


@pytest.mark.parametrize("rights", [0o400, 0o200])
def test_an_outbox_it_may_only_read_or_only_write_is_refused(outbox, rights):
    """Write only: rows go in, and the pass that is to bring them to Postgres cannot read them."""
    outbox.path.touch(rights)
    with pytest.raises(UsageOutboxNotWritable, match=outbox.path.name):
        check_usage_outbox("keys")


def test_an_outbox_that_is_a_link_to_nowhere_is_refused(outbox, volume):
    """The folder takes files, and every row's append fails."""
    outbox.path.symlink_to(volume / "gone" / "outbox")
    with pytest.raises(UsageOutboxNotWritable, match="No such file"):
        check_usage_outbox("keys")


def test_a_folder_it_may_not_list_is_refused(outbox, volume):
    """Rows go in there, and no pass would find them."""
    volume.chmod(0o300)
    with pytest.raises(UsageOutboxNotWritable, match="Permission denied"):
        check_usage_outbox("keys")


def test_an_older_build_s_file_counts_only_when_rows_wait_in_it(outbox, volume, caplog):
    """Nothing is written there: an empty one left by a run as root never stopped a deployment, and must not now."""
    old = volume / "usage_outbox.jsonl"
    old.touch(0o400)
    check_usage_outbox("keys")
    assert caplog.records == [] and outbox.writable()
    old.chmod(0o600)
    old.write_text("{}\n")
    old.chmod(0o400)
    check_usage_outbox("keys")  # its own rows do not wait for this one's
    assert str(old) in caplog.text and "is not billed until this process" in caplog.text and not outbox.writable()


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


# -- what an earlier process left and this one cannot read


def _left(outbox: UsageOutbox, kind: str, line: dict, rights: int) -> Path:
    path = outbox.path.with_name(f"{outbox.path.name}.{kind}")
    path.write_text(json.dumps(line) + "\n")
    path.chmod(rights)
    return path


CLAIM, JOURNAL = "replaying.00000000000000000001", "attempts.99999.1"
OPEN_CALL = {"begin": {"row_id": "r-1", "tenant_id": "t_1", "created_at": "2026-12-29T07:00:00+00:00"}}


@pytest.fixture
def replay(outbox):
    """One pass: (the ids of the rows it wrote, those of the open calls it billed, whether it finished)."""
    async def run():
        rows, calls = [], []

        async def write(batch):
            rows.extend(kept["row"]["request_id"] for kept in batch)

        async def settle(orphans):
            for orphan in orphans:
                calls.extend(attempt["row_id"] for attempt in orphan.open_attempts())
                orphan.remove()
            return len(calls)

        result = await outbox.replay_batches(write, 10, settle_orphans=settle)
        assert result.written == len(rows) + len(calls)
        return rows, calls, result.finished
    return run


def _errors(caplog) -> list[str]:
    return [record.getMessage() for record in caplog.records if record.levelno == logging.ERROR]


@pytest.mark.asyncio
@pytest.mark.parametrize("build", [-1, 0])
async def test_a_claim_it_may_not_read_holds_back_no_other_row_and_pages_until_it_can(outbox, replay, scrape, caplog, build):
    """This build's own, or an older one's. All calls were answered, no row reached Postgres, and every gauge was well."""
    theirs = [*outbox._earlier, outbox][build]
    claim = _left(theirs, CLAIM, {**ROW, "row": {"request_id": "theirs"}}, 0)
    _left(theirs, CLAIM.replace("1", "2"), {**ROW, "row": {"request_id": "next"}}, 0o600)
    check_usage_outbox("keys")  # a restart must not turn one bad file into an outage
    [said] = _errors(caplog)
    assert claim.name in said and "New rows do not wait for it" in said and f"user {os.getuid()}" in said
    outbox.append(ROW)
    assert outbox.waiting().rows == 2 and outbox.oldest_row_at() is not None  # of those it can read
    assert await replay() == (["next", "req_1"], [], False)
    outbox.append(ROW)
    assert await replay() == (["req_1"], [], False)
    assert [claim.name in error for error in _errors(caplog)[1:]] == [True]  # said once, not at each pass
    assert scrape(WRITABLE) == 0 and scrape(PENDING_BYTES) == claim.stat().st_size

    claim.chmod(0o600)
    assert scrape(WRITABLE) == 0  # until a pass has it: this process met it, and does not know what else is wrong
    assert await replay() == (["theirs"], [], True)
    assert scrape(WRITABLE) == 1 and not outbox.pending()


@pytest.mark.asyncio
async def test_a_dead_process_s_open_calls_wait_for_a_claim_that_was_passed_over(outbox, replay):
    """It may hold the true row of one: billed at its bound first, that row would be refused, and the bill stay wrong."""
    claim = _left(outbox, CLAIM, ROW, 0)
    _left(outbox, JOURNAL, OPEN_CALL, 0o600)
    assert await replay() == ([], [], False)
    claim.chmod(0o600)
    assert await replay() == (["req_1"], ["r-1"], True)


@pytest.mark.asyncio
async def test_a_bad_block_in_a_claim_shows_once_a_pass_met_it_and_goes_with_it(outbox, replay, scrape, monkeypatch):
    claim = _left(outbox, CLAIM, ROW, 0o600)
    with monkeypatch.context() as broken:
        broken.setattr("app.gateway.usage_outbox._next_batch", _refusing(errno.EIO))
        assert scrape(WRITABLE) == 1  # its first byte can be read
        assert await replay() == ([], [], False)
        assert scrape(WRITABLE) == 0
    claim.unlink()  # another process's pass had more luck
    assert scrape(WRITABLE) == 1


@pytest.mark.parametrize("kind, bad_from", [(CLAIM, 0), (JOURNAL, 60)])
def test_a_bad_block_shows_before_any_pass_at_a_claim_s_start_and_anywhere_in_a_journal(outbox, scrape, monkeypatch, kind,
                                                                                        bad_from):
    """The rights are well and it opens: only reading tells. Nobody else reads a journal's error out loud."""
    left = _left(outbox, kind, OPEN_CALL, 0o600)
    assert scrape(WRITABLE) == 1 and left.stat().st_size > 60

    class Damaged(io.BytesIO):
        def read(self, size=-1):
            if size == -1 or self.tell() + size > bad_from:
                raise OSError(errno.EIO, os.strerror(errno.EIO))
            return super().read(size)

    monkeypatch.setattr("app.gateway.usage_outbox.open", lambda *_, **__: Damaged(left.read_bytes()), raising=False)
    assert scrape(WRITABLE) == 0


@pytest.mark.asyncio
async def test_a_file_that_comes_back_bad_after_it_was_mended_is_said_again(outbox, replay, caplog):
    for _ in range(2):
        claim = _left(outbox, CLAIM, ROW, 0)
        await replay()
        claim.chmod(0o600)
        assert (await replay())[2]
    assert len(_errors(caplog)) == 2


@pytest.mark.asyncio
async def test_an_older_build_s_outbox_it_may_not_claim_holds_back_no_row_of_this_one(outbox, replay, scrape, caplog):
    for _ in range(2):
        old = outbox.paths()[0]
        old.write_text(json.dumps({**ROW, "row": {"request_id": "old"}}) + "\n")
        old.chmod(0o400)
        for _ in range(2):
            outbox.append(ROW)
            assert await replay() == (["req_1"], [], False)
        assert scrape(WRITABLE) == 0
        old.chmod(0o600)
        assert await replay() == (["old"], [], True)
        assert scrape(WRITABLE) == 1
    assert len(_errors(caplog)) == 2  # once each time it went wrong


@pytest.mark.asyncio
async def test_a_journal_it_may_only_read_is_billed(outbox, replay, scrape):
    """What `chown` without -R leaves of a run as root: the start said nothing, and the call was billed to nobody."""
    journal = _left(outbox, JOURNAL, OPEN_CALL, 0o444)
    assert outbox.has_dead_journals() and scrape(WRITABLE) == 1
    assert await replay() == ([], ["r-1"], True)
    assert not journal.exists()


def test_a_journal_that_cannot_be_locked_is_reported_and_ends_no_pass(outbox, monkeypatch, caplog):
    """On NFS a lock needs a file it may write."""
    journal = _left(outbox, JOURNAL, OPEN_CALL, 0o444)
    monkeypatch.setattr("app.gateway.attempt_journal.fcntl.flock", _refusing(errno.EBADF))
    assert take_orphans(outbox.path, None) == []
    [said] = _errors(caplog)
    assert journal.name in said and "cannot be read" in said


def test_a_journal_it_may_not_read_is_said_at_the_start_and_pages(outbox, scrape, caplog):
    journal = _left(outbox, JOURNAL, OPEN_CALL, 0)
    check_usage_outbox("keys")
    [said] = _errors(caplog)
    assert journal.name in said and "what is in it is not billed" in said and scrape(WRITABLE) == 0
    journal.chmod(0o600)
    assert scrape(WRITABLE) == 1


def test_an_older_build_s_journal_counts_too(outbox, scrape):
    _left(outbox._earlier[0], JOURNAL, OPEN_CALL, 0)
    assert scrape(WRITABLE) == 0


def test_a_file_a_pass_removed_since_it_was_listed_is_not_missed(outbox, monkeypatch):
    monkeypatch.setattr(outbox, "_claims", lambda: [outbox.path.with_name(f"{outbox.path.name}.{CLAIM}")])
    assert outbox.unread() == {}


@pytest.mark.asyncio
async def test_a_folder_it_may_no_longer_list_keeps_the_rows_where_they_are(outbox, volume, replay, scrape):
    """A pass moved them to a claim it could not find, and said that it was done."""
    outbox.append(ROW)
    volume.chmod(0o300)
    with pytest.raises(PermissionError):
        await replay()
    assert scrape(WRITABLE) == 0 and outbox.path.stat().st_size > 0
    volume.chmod(0o700)
    assert await replay() == (["req_1"], [], True)


def test_a_folder_it_may_no_longer_enter_has_rows_for_all_the_writer_knows(outbox, volume):
    """The question raised, which ended the writer's task: the rows there then waited for the next call."""
    outbox.append(ROW)
    volume.chmod(0)
    assert outbox.pending()


@pytest.mark.asyncio
async def test_what_a_scope_spent_is_not_known_while_a_claim_cannot_be_read(outbox):
    """As with Postgres away: a ledger rebuilt without those rows would let a tenant past its cap."""
    _left(outbox, CLAIM, ROW, 0)
    [scope, *_] = budget_scopes("t_1", None, tenant_monthly_usd=5.0, tenant_daily_usd=None)
    with pytest.raises(RuntimeError, match="could not be written"):
        await usage_writer.spent_on_record(scope)


@pytest.mark.asyncio
async def test_a_journal_that_cannot_be_removed_holds_up_no_other(outbox, monkeypatch, caplog):
    """Another user's, in a folder with the sticky bit: billed, and refused by its row ids from then on."""
    for number in (1, 2):
        _left(outbox, f"attempts.99999.{number}", {"begin": {**OPEN_CALL["begin"], "row_id": f"r-{number}"}}, 0o600)
    billed = []

    async def bill(attempt):
        billed.append(attempt["row_id"])
        return 1

    monkeypatch.setattr(usage_writer, "_bill_one_interrupted", bill)
    monkeypatch.setattr("app.gateway.attempt_journal.OrphanJournal.remove", _refusing(errno.EPERM))
    assert await usage_writer._bill_interrupted(take_orphans(outbox.path, None)) == 2
    assert billed == ["r-1", "r-2"] and len(_errors(caplog)) == 2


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


def test_an_append_that_failed_for_the_outbox_s_own_name_shows_though_the_folder_takes_files(outbox, volume, scrape):
    outbox.path.symlink_to(volume / "gone" / "outbox")
    with pytest.raises(OSError):
        outbox.append(ROW)
    assert scrape(WRITABLE) == 0
    outbox.path.unlink()
    assert scrape(WRITABLE) == 1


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
