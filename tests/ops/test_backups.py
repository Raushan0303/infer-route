"""The nightly backup and the restore drill (package 14, OP-11), run against the test Postgres.

Both need pg_dump and pg_restore at least as new as the server: on PATH, or
in the folder INFERROUTE_TEST_PG_BIN names. Each test makes its own databases
(the drill makes and drops two; the backup test uses tests/postgres_server.py's)
and never touches another.
"""
import asyncio
import importlib.util
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import asyncpg
import pytest
import pytest_asyncio

from tests.postgres_server import migrated, server_dsn

REPO = Path(__file__).resolve().parents[2]
BACKUP = REPO / "ops" / "backup" / "pg_backup.sh"
DAY_S = 24 * 3600


def _pg_bin() -> str | None:
    folder = os.environ.get("INFERROUTE_TEST_PG_BIN")
    found = shutil.which("pg_dump", path=folder) if folder else shutil.which("pg_dump")
    if not found or not (shutil.which("pg_restore", path=folder) if folder else shutil.which("pg_restore")):
        pytest.skip("pg_dump and pg_restore are not on PATH and INFERROUTE_TEST_PG_BIN names no folder with them")
    return str(Path(found).parent)


def _drill():
    spec = importlib.util.spec_from_file_location("restore_drill", REPO / "ops" / "backup" / "restore_drill.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["restore_drill"] = module  # dataclasses look the module up by name
    spec.loader.exec_module(module)
    return module


@pytest.mark.asyncio
async def test_the_restore_drill_restores_every_row_and_the_gateway_runs_on_the_copy():
    server = server_dsn("INFERROUTE_TEST_POSTGRES_DSN")
    report = await _drill().run_drill(server, rows=60, pg_bin=_pg_bin())
    assert report.differences == []
    assert report.checks == {
        "every_table_has_its_rows": True,
        "every_tenants_usage_totals_match": True,
        "the_source_had_usage_to_compare": True,
        "migration_runs_on_the_restored_database": True,
        "a_key_issued_before_the_backup_authenticates": True,
        "rows_written_after_the_backup_are_carried_once": True,
        "a_new_usage_row_goes_in_after_the_restored_and_carried_ones": True,
    }
    assert report.ok and report.dump_bytes > 0


def test_the_drill_hands_the_password_to_pg_tools_in_their_environment_not_their_arguments():
    target, env = _drill().libpq_args("postgresql://drill:s3cr%40t@db.internal:5432/inferroute")
    assert target == "postgresql://drill@db.internal:5432/inferroute"
    assert env["PGPASSWORD"] == "s3cr@t"


def _age(path: Path, days: float) -> None:
    then = time.time() - days * DAY_S
    os.utime(path, (then, then))


@pytest.mark.asyncio
async def test_the_nightly_backup_writes_a_restorable_dump_and_keeps_30_days(fresh_dsn, tmp_path):
    pg_bin = _pg_bin()
    db = await migrated(fresh_dsn)
    await db.close()
    folder = tmp_path / "backups"
    folder.mkdir()
    old, recent = folder / "inferroute-20261101T020000Z.dump", folder / "inferroute-20261127T020000Z.dump"
    unrelated = folder / "notes.txt"
    for path, days in ((old, 30.5), (recent, 29.5), (unrelated, 400)):
        path.write_text("x")
        _age(path, days)

    target, env = _drill().libpq_args(fresh_dsn)
    result = await asyncio.to_thread(
        subprocess.run, ["bash", str(BACKUP)], capture_output=True, text=True, timeout=120,
        env={**env, "BACKUP_DSN": target, "BACKUP_DIR": str(folder), "PG_BIN": pg_bin})
    assert result.returncode == 0, result.stderr

    written = sorted(set(folder.glob("inferroute-*.dump")) - {recent})
    assert len(written) == 1, "one new dump"
    assert not old.exists(), "a dump past 30 days is removed"
    assert recent.exists() and unrelated.exists(), "a dump inside 30 days, and any other file, stay"
    assert not list(folder.glob(".*.partial")), "no partial dump is left behind"
    listing = await asyncio.to_thread(
        subprocess.run, [str(Path(pg_bin) / "pg_restore"), "--list", str(written[0])], capture_output=True,
        text=True, timeout=60)
    assert listing.returncode == 0 and "TABLE public usage_log" in listing.stdout


def test_the_backup_refuses_a_retention_that_is_not_a_number_of_days(tmp_path):
    result = subprocess.run(["bash", str(BACKUP)], capture_output=True, text=True, timeout=30,
                            env={**os.environ, "BACKUP_DSN": "postgresql://x@127.0.0.1:1/x",
                                 "BACKUP_DIR": str(tmp_path), "BACKUP_KEEP_DAYS": "0"})
    assert result.returncode == 2 and "BACKUP_KEEP_DAYS" in result.stderr
    assert list(tmp_path.iterdir()) == []


def _fake_tools(folder: Path, *, pg_dump: str, pg_restore: str) -> str:
    """A PG_BIN whose pg_dump and pg_restore are these shell bodies ($@ is the arguments)."""
    folder.mkdir()
    for name, body in (("pg_dump", pg_dump), ("pg_restore", pg_restore)):
        tool = folder / name
        tool.write_text(f"#!/usr/bin/env bash\n{body}\n")
        tool.chmod(0o755)
    return str(folder)


# The fake pg_dump writes to the path after --file, as the real one does.
_WRITE_HALF_A_DUMP = 'while [ "$1" != "--file" ]; do shift; done; printf "PGDMP half" > "$2"'
# The fake pg_restore finds the table of the bill of record in every dump, in the real one's words.
_LISTS_THE_BILL = '[ "$1" != "--list" ] || echo "3508; 0 16410 TABLE DATA public usage_log postgres"'


def _run_backup(tmp_path: Path, pg_bin: str) -> tuple[subprocess.CompletedProcess, Path]:
    folder = tmp_path / "backups"
    result = subprocess.run(["bash", str(BACKUP)], capture_output=True, text=True, timeout=60,
                            env={"PATH": os.environ.get("PATH", ""), "BACKUP_DSN": "postgresql://x@db/x",
                                 "BACKUP_DIR": str(folder), "PG_BIN": pg_bin})
    return result, folder


def test_a_dump_cut_short_is_never_kept_as_a_backup(tmp_path):
    """pg_dump writes half a file and fails (a full disk, a dropped connection): nothing is left behind."""
    pg_bin = _fake_tools(tmp_path / "bin", pg_dump=f"{_WRITE_HALF_A_DUMP}; exit 1", pg_restore=_LISTS_THE_BILL)
    result, folder = _run_backup(tmp_path, pg_bin)
    assert result.returncode != 0
    assert list(folder.iterdir()) == []


@pytest.mark.asyncio
async def test_a_dump_cut_short_in_its_data_is_never_kept_as_a_backup(fresh_dsn, tmp_path):
    """pg_dump says it finished, but its file stops halfway through the data: the backup fails, keeps nothing.

    The real pg_dump and pg_restore: pg_dump's output is cut to half, as a disk that filled up
    under a dump whose exit status was lost would leave it. `pg_restore --list`, which the script
    used to check with, reads only the table of contents and passes such a file.
    """
    real = Path(_pg_bin())
    conn = await asyncpg.connect(fresh_dsn)
    try:  # enough data that half the dump is past its table of contents
        await conn.execute("CREATE TABLE filler AS SELECT g AS id, md5(g::text) AS v FROM generate_series(1, 100000) g")
    finally:
        await conn.close()
    pg_bin = _fake_tools(
        tmp_path / "bin",
        pg_dump=(f'"{real / "pg_dump"}" "$@" || exit 1\n'
                 'while [ "$1" != "--file" ]; do shift; done\n'
                 'size=$(wc -c < "$2"); head -c $((size / 2)) "$2" > "$2.cut" && mv "$2.cut" "$2"'),
        pg_restore=f'exec "{real / "pg_restore"}" "$@"')
    target, env = _drill().libpq_args(fresh_dsn)
    folder = tmp_path / "backups"
    result = await asyncio.to_thread(
        subprocess.run, ["bash", str(BACKUP)], capture_output=True, text=True, timeout=120,
        env={**env, "BACKUP_DSN": target, "BACKUP_DIR": str(folder), "PG_BIN": pg_bin})
    assert result.returncode != 0, result.stdout
    assert "could not read" in result.stderr or "end of file" in result.stderr, result.stderr
    assert list(folder.iterdir()) == []


@pytest.mark.asyncio
async def test_a_database_without_the_bill_is_no_backup(fresh_dsn, tmp_path):
    """A new deployment's first run came before the gateway's tables: an empty dump was that day's backup (RUN-R4-5)."""
    pg_bin = _pg_bin()
    target, env = _drill().libpq_args(fresh_dsn)
    metrics, folder = tmp_path / "backup.prom", tmp_path / "backups"

    async def back_up() -> subprocess.CompletedProcess:
        return await asyncio.to_thread(
            subprocess.run, ["bash", str(BACKUP)], capture_output=True, text=True, timeout=120,
            env={**env, "BACKUP_DSN": target, "BACKUP_DIR": str(folder), "PG_BIN": pg_bin,
                 "BACKUP_METRICS_FILE": str(metrics)})

    result = await back_up()
    assert result.returncode == 1 and "holds no usage_log" in result.stderr, result.stderr
    assert list(folder.iterdir()) == [] and not metrics.exists()
    db = await migrated(fresh_dsn)
    await db.close()
    result = await back_up()
    assert result.returncode == 0 and metrics.exists(), result.stderr


# -- the rollback's carry (OPERATIONS.md, "Upgrade and rollback", step 2) ------------------------------
#
# The step used to say `COPY (SELECT * FROM usage_log ...)` into the restored database. That carries each
# row's id while the restored sequence stays where the backup left it: the gateway's next rows hit
# usage_log_pkey, which it treats as a row Postgres refuses, and drops (probe_rollback_copy.py: 4 of 4).


def _carry():
    spec = importlib.util.spec_from_file_location("carry_usage_rows", REPO / "ops" / "backup" / "carry_usage_rows.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["carry_usage_rows"] = module
    spec.loader.exec_module(module)
    return module


def _row(n: int, row_id: str | None = None):
    from app.gateway.usage_row import UsageRow
    fields = {"row_id": row_id} if row_id else {}
    return UsageRow(tenant_id="t_rollback", provider="anthropic", model="claude-sonnet-5-5", input_tokens=10 + n,
                    output_tokens=5, cost_usd=0.01, request_id=f"req_rollback_{n}", **fields)


async def _insert(conn, row) -> int:
    from app.gateway.usage_writer import _USAGE_INSERT
    return await conn.fetchval(_USAGE_INSERT + " RETURNING id", *row.insert_args(), None)


@pytest_asyncio.fixture
async def restored_and_replaced(fresh_dsn):
    """Two migrated databases: the restored backup (3 rows) and the one it replaces (those 3, then 5 more)."""
    from tests.postgres_server import create_database, drop_database

    server = server_dsn("INFERROUTE_TEST_POSTGRES_DSN")
    replaced = await create_database(server)
    try:
        for dsn in (fresh_dsn, replaced):
            await (await migrated(dsn)).close()
        backed_up = [_row(n) for n in range(3)]
        restored_conn, replaced_conn = await asyncpg.connect(fresh_dsn), await asyncpg.connect(replaced)
        try:
            for row in backed_up:
                await _insert(restored_conn, row)
                await _insert(replaced_conn, row)
            for n in range(3, 8):  # written after the backup
                await _insert(replaced_conn, _row(n))
        finally:
            await restored_conn.close()
            await replaced_conn.close()
        yield fresh_dsn, replaced
    finally:
        await drop_database(server, replaced)


@pytest.mark.asyncio
async def test_the_rollback_carry_brings_every_row_once_and_the_gateways_next_rows_go_in(restored_and_replaced):
    from datetime import datetime, timezone

    restored, replaced = restored_and_replaced
    report = await _carry().carry_usage_rows(replaced, restored, since=datetime(2000, 1, 1, tzinfo=timezone.utc))
    assert (report.read, report.inserted) == (8, 5), "the backup's 3 rows are offered again and skipped"
    conn = await asyncpg.connect(restored)
    try:
        requests = [r["request_id"] for r in await conn.fetch("SELECT request_id FROM usage_log ORDER BY id")]
        assert requests == [f"req_rollback_{n}" for n in range(8)]
        new_ids = [await _insert(conn, _row(100 + n)) for n in range(4)]  # no usage_log_pkey violation
        assert new_ids == [report.next_id + n for n in range(4)]
    finally:
        await conn.close()


@pytest.mark.asyncio
async def test_the_carry_moves_the_id_sequence_past_ids_someone_already_copied(restored_and_replaced):
    """The old step 2 was already run (every column, id included): the carry still makes the database safe."""
    from datetime import datetime, timezone

    restored, replaced = restored_and_replaced
    source, target = await asyncpg.connect(replaced), await asyncpg.connect(restored)
    try:
        copied = await source.fetch("SELECT * FROM usage_log WHERE id > 3 ORDER BY id")
        await target.copy_records_to_table("usage_log", records=[tuple(r) for r in copied],
                                           columns=list(copied[0].keys()))
    finally:
        await source.close()
    try:
        report = await _carry().carry_usage_rows(replaced, restored, since=datetime(2000, 1, 1, tzinfo=timezone.utc))
        assert report.inserted == 0 and report.next_id > 8
        assert await _insert(target, _row(100)) == report.next_id
    finally:
        await target.close()


async def _requests(dsn: str) -> list[str]:
    conn = await asyncpg.connect(dsn)
    try:
        return [r["request_id"] for r in await conn.fetch("SELECT request_id FROM usage_log ORDER BY request_id")]
    finally:
        await conn.close()


@pytest.mark.asyncio
async def test_a_second_carry_after_the_switch_brings_the_rows_written_meanwhile(restored_and_replaced):
    """The gateways move to the restored database one at a time, so the ones not yet moved write to the
    replaced one after the first carry. Re-running the carry once every gateway has moved brings those rows
    over, once each, while the moved gateways' own rows stay put (OPERATIONS.md, Rollback step 2)."""
    from datetime import datetime, timezone

    restored, replaced = restored_and_replaced
    since = datetime(2000, 1, 1, tzinfo=timezone.utc)
    await _carry().carry_usage_rows(replaced, restored, since=since)
    source, target = await asyncpg.connect(replaced), await asyncpg.connect(restored)
    try:
        for n in range(20, 23):  # a gateway not yet moved
            await _insert(source, _row(n))
        for n in range(30, 32):  # a gateway already moved
            await _insert(target, _row(n))
    finally:
        await source.close()
        await target.close()
    report = await _carry().carry_usage_rows(replaced, restored, since=since)
    assert (report.read, report.inserted) == (11, 3)
    expected = sorted(f"req_rollback_{n}" for n in [*range(8), 20, 21, 22, 30, 31])
    assert await _requests(restored) == expected


@pytest.mark.asyncio
async def test_the_carry_never_moves_the_id_sequence_back_under_a_gateway_insert_in_flight(restored_and_replaced):
    """A re-run with nothing left to carry, while a gateway on the restored database holds the next id in an
    uncommitted insert. max(id) cannot see that id: a sequence set to max(id) hands it out again, and the
    gateway's next row is refused on usage_log_pkey (a billing row dropped)."""
    from datetime import datetime, timezone

    restored, replaced = restored_and_replaced
    since = datetime(2000, 1, 1, tzinfo=timezone.utc)
    await _carry().carry_usage_rows(replaced, restored, since=since)
    gateway = await asyncpg.connect(restored)
    try:
        in_flight = gateway.transaction()
        await in_flight.start()
        held = await _insert(gateway, _row(100))
        report = await _carry().carry_usage_rows(replaced, restored, since=since)
        await in_flight.commit()
        assert await _insert(gateway, _row(101)) > held  # no usage_log_pkey violation
        assert report.inserted == 0 and report.next_id > held
    finally:
        await gateway.close()


@pytest.mark.asyncio
async def test_the_carry_never_sets_a_sequence_that_is_not_behind(restored_and_replaced):
    """Gateways writing meanwhile take ids between the carry's read of the sequence and its setval, which
    undoes them: the next inserts take those ids again and are dropped on usage_log_pkey. That needs two
    sessions to interleave inside one statement, so what is checked is that there is no setval at all: it
    puts log_cnt (the ids already covered by the WAL) at 0, which nothing else here does."""
    from datetime import datetime, timezone

    restored, replaced = restored_and_replaced
    conn = await asyncpg.connect(restored)
    try:
        before = await conn.fetchrow("SELECT last_value, log_cnt, is_called FROM usage_log_id_seq")
        assert before["last_value"] == 3 and before["log_cnt"] > 0
        # Nothing was written since `since`, so the carry offers no row and takes no id either.
        report = await _carry().carry_usage_rows(replaced, restored, since=datetime(2999, 1, 1, tzinfo=timezone.utc))
        assert (report.read, report.next_id) == (0, 4)
        assert await conn.fetchrow("SELECT last_value, log_cnt, is_called FROM usage_log_id_seq") == before
    finally:
        await conn.close()


async def _waits_for_the_usage_log_lock(conn, task: asyncio.Task) -> bool:
    """True once a session waits for the EXCLUSIVE lock on usage_log; False if `task` ends without waiting."""
    while not task.done():
        if await conn.fetchval("SELECT EXISTS (SELECT 1 FROM pg_locks WHERE relation = 'usage_log'::regclass "
                               "AND mode = 'ExclusiveLock' AND NOT granted)"):
            return True
        await asyncio.sleep(0.01)
    return False


@pytest.mark.asyncio
async def test_the_carry_holds_gateway_inserts_back_while_it_moves_a_sequence_that_is_behind(restored_and_replaced):
    """Ids 6 to 8 were already copied in, so the sequence (3) has to move while a gateway writes. It moves only
    once the insert in flight is done, and before the carried rows take their ids from it: the replaced
    database's rows 4 and 5 would otherwise take ids up to 8, and the carry fail on usage_log_pkey."""
    from datetime import datetime, timezone

    restored, replaced = restored_and_replaced
    source, gateway, watcher = [await asyncpg.connect(dsn) for dsn in (replaced, restored, restored)]
    carrying = None
    try:
        copied = await source.fetch("SELECT * FROM usage_log WHERE id > 5 ORDER BY id")
        await watcher.copy_records_to_table("usage_log", records=[tuple(r) for r in copied],
                                            columns=list(copied[0].keys()))
        in_flight = gateway.transaction()
        await in_flight.start()
        assert await _insert(gateway, _row(100)) == 4
        carrying = asyncio.create_task(
            _carry().carry_usage_rows(replaced, restored, since=datetime(2000, 1, 1, tzinfo=timezone.utc)))
        waited = await _waits_for_the_usage_log_lock(watcher, carrying)
        await in_flight.commit()
        outcome = (await asyncio.gather(carrying, return_exceptions=True))[0]
        assert waited, f"the sequence was moved with a gateway insert in flight: {outcome!r}"
        assert not isinstance(outcome, Exception), repr(outcome)
        assert (outcome.read, outcome.inserted) == (8, 2)
        assert await _insert(gateway, _row(101)) == outcome.next_id > 8
    finally:
        for conn in (source, gateway, watcher):
            await conn.close()
        if carrying is not None:
            await asyncio.gather(carrying, return_exceptions=True)


# -- the metric BackupStale reads, and the nightly schedule (RUN-P5) -----------------------------


def _metric(path: Path, name: str) -> float:
    [line] = [one for one in path.read_text().splitlines() if one.startswith(name + " ")]
    return float(line.split()[1])


def test_a_good_backup_records_its_time_and_size_and_a_failed_one_leaves_them_as_they_were(tmp_path):
    good = _fake_tools(tmp_path / "good", pg_dump=_WRITE_HALF_A_DUMP, pg_restore=_LISTS_THE_BILL)
    bad = _fake_tools(tmp_path / "bad", pg_dump=f"{_WRITE_HALF_A_DUMP}; exit 1", pg_restore=_LISTS_THE_BILL)
    metrics = tmp_path / "metrics" / "backup.prom"
    env = {"PATH": os.environ.get("PATH", ""), "BACKUP_DSN": "postgresql://x@db/x",
           "BACKUP_DIR": str(tmp_path / "backups"), "BACKUP_METRICS_FILE": str(metrics)}
    before = int(time.time())
    first = subprocess.run(["bash", str(BACKUP)], env={**env, "PG_BIN": good}, capture_output=True, text=True,
                           timeout=60)
    assert first.returncode == 0, first.stderr
    assert before <= _metric(metrics, "inferroute_backup_last_success_timestamp_seconds") <= time.time()
    assert _metric(metrics, "inferroute_backup_last_size_bytes") == len("PGDMP half")
    assert metrics.stat().st_mode & 0o777 == 0o644 and [one.name for one in metrics.parent.iterdir()] == ["backup.prom"]

    said = metrics.read_text()
    second = subprocess.run(["bash", str(BACKUP)], env={**env, "PG_BIN": bad}, capture_output=True, timeout=60)
    assert second.returncode != 0 and metrics.read_text() == said


def test_what_a_killed_backup_left_goes_with_the_next_run_and_nothing_else_does(tmp_path):
    """SIGKILL, or a lost host: its temporary file, a whole dump's size, stayed for good (RUN-R4-7)."""
    tools = _fake_tools(tmp_path / "bin", pg_dump=f"kill -9 $PPID; {_WRITE_HALF_A_DUMP}", pg_restore=_LISTS_THE_BILL)
    backups = tmp_path / "backups"
    env = {"PATH": os.environ.get("PATH", ""), "BACKUP_DSN": "postgresql://x@db/x", "BACKUP_DIR": str(backups)}
    killed = subprocess.run(["bash", str(BACKUP)], env={**env, "PG_BIN": tools}, capture_output=True, timeout=60)
    deadline = time.monotonic() + 30
    while not (left := list(backups.glob(".inferroute-*.dump.partial"))) and time.monotonic() < deadline:
        time.sleep(0.01)  # the fake pg_dump outlives the script it killed
    assert killed.returncode == -9 and len(left) == 1
    two_days_ago = (time.time() - 2 * DAY_S,) * 2
    os.utime(left[0], two_days_ago)
    others = [backups / name for name in (".inferroute-20990101T000000Z.dump.partial", "notes.partial",
                                          "inferroute-20260101T000000Z.dump.partial")]
    for path in others:
        path.write_text("x")
    for path in others[1:]:  # the first is of a run that goes on now
        os.utime(path, two_days_ago)
    good = _fake_tools(tmp_path / "good", pg_dump=_WRITE_HALF_A_DUMP, pg_restore=_LISTS_THE_BILL)
    # It went before the dump was written, which needs the room.
    bad = _fake_tools(tmp_path / "bad", pg_dump="exit 1", pg_restore=_LISTS_THE_BILL)
    assert subprocess.run(["bash", str(BACKUP)], env={**env, "PG_BIN": bad}, timeout=60).returncode != 0
    assert not left[0].exists() and all(path.exists() for path in others)
    assert subprocess.run(["bash", str(BACKUP)], env={**env, "PG_BIN": good}, timeout=60).returncode == 0
    assert all(path.exists() for path in others)


def _unwritable(tmp_path: Path) -> str:
    """A metrics file nobody can write, root included: its folder's place is taken by a file."""
    (tmp_path / "taken").write_text("")
    return str(tmp_path / "taken" / "backup.prom")


def test_a_metric_that_cannot_be_written_fails_no_backup_and_old_dumps_still_go(tmp_path):
    """It ended the script before the retention, as a failure: nightly.sh then dumped again every 15 minutes."""
    tools = _fake_tools(tmp_path / "bin", pg_dump=_WRITE_HALF_A_DUMP, pg_restore=_LISTS_THE_BILL)
    backups = tmp_path / "backups"
    backups.mkdir()
    old = backups / "inferroute-20260101T000000Z.dump"
    old.write_text("x")
    os.utime(old, (time.time() - 40 * DAY_S,) * 2)
    result = subprocess.run(["bash", str(BACKUP)], capture_output=True, text=True, timeout=60,
                            env={"PATH": os.environ.get("PATH", ""), "BACKUP_DSN": "postgresql://x@db/x",
                                 "BACKUP_DIR": str(backups), "PG_BIN": tools,
                                 "BACKUP_METRICS_FILE": _unwritable(tmp_path)})
    assert result.returncode == 0 and "BackupStale" in result.stderr, result.stderr
    assert not old.exists() and len(list(backups.glob("inferroute-*.dump"))) == 1


def test_old_dumps_that_cannot_be_removed_fail_no_backup_either(tmp_path):
    tools = _fake_tools(tmp_path / "bin", pg_dump=_WRITE_HALF_A_DUMP, pg_restore=_LISTS_THE_BILL)
    (tmp_path / "bin" / "find").write_text("#!/bin/sh\nexit 1\n")
    (tmp_path / "bin" / "find").chmod(0o755)
    metrics = tmp_path / "backup.prom"
    result = subprocess.run(["bash", str(BACKUP)], capture_output=True, text=True, timeout=60,
                            env={"PATH": f"{tools}:{os.environ.get('PATH', '')}", "BACKUP_DSN": "postgresql://x@db/x",
                                 "BACKUP_DIR": str(tmp_path / "backups"), "PG_BIN": tools,
                                 "BACKUP_METRICS_FILE": str(metrics)})
    assert result.returncode == 0 and "could not remove" in result.stderr
    assert _metric(metrics, "inferroute_backup_last_success_timestamp_seconds") > 0


NIGHTLY = REPO / "ops" / "backup" / "nightly.sh"


class _Nightly:
    """nightly.sh with a `sleep` that records how long it was asked to wait, and returns `sleeps` times."""

    def __init__(self, folder: Path, *, pg_dump: str, sleeps: int, now: str | None = None):
        self.backups, self.log = folder / "backups", folder / "slept"
        self.backups.mkdir()
        tools = _fake_tools(folder / "bin", pg_dump=pg_dump, pg_restore=_LISTS_THE_BILL)
        self.log.write_text("")
        sleep = Path(tools) / "sleep"
        sleep.write_text(f'#!/usr/bin/env bash\necho "$1" >> "{self.log}"\n'
                         f'[ "$(wc -l < "{self.log}")" -le {sleeps} ] || exec {shutil.which("sleep")} 60\n')
        sleep.chmod(0o755)
        if now is not None:  # `date -u +%s` as the schedule asks it; every other use of date is the real one
            date = Path(tools) / "date"
            date.write_text(f'#!/usr/bin/env bash\n[ "$*" = "-u +%s" ] && echo {now} || exec {shutil.which("date")} "$@"\n')
            date.chmod(0o755)
        self.env = {"PATH": f"{tools}:{os.environ.get('PATH', '')}", "BACKUP_DSN": "postgresql://x@db/x",
                    "BACKUP_DIR": str(self.backups), "PG_BIN": tools}

    def run_until_it_waits(self, waits: int, **env: str) -> tuple[list[int], str]:
        """The seconds of its first `waits` waits, and what it printed; it is then stopped as a container is."""
        process = subprocess.Popen(["bash", str(NIGHTLY)], env={**self.env, **env}, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True)
        deadline = time.monotonic() + 60
        while len(self.log.read_text().split()) < waits and time.monotonic() < deadline:
            assert process.poll() is None, process.communicate()[0]
            time.sleep(0.05)
        process.terminate()
        output, _ = process.communicate(timeout=30)
        assert process.returncode == 0, f"SIGTERM must end it, or a deploy waits for SIGKILL: {output}"
        return [int(seconds) for seconds in self.log.read_text().split()][:waits], output

    def dumps(self) -> int:
        return len(list(self.backups.glob("inferroute-*.dump")))


def test_with_no_backup_it_makes_one_at_once_then_waits_for_the_hour(tmp_path):
    ten_past_one = 86400 * 100 + 70 * 60  # 01:10 UTC
    nightly = _Nightly(tmp_path, pg_dump=_WRITE_HALF_A_DUMP, sleeps=0, now=str(ten_past_one))
    waits, _ = nightly.run_until_it_waits(1)
    assert nightly.dumps() == 1 and waits == [50 * 60]


@pytest.mark.parametrize("clock, hour, wait", [("02:00:00", 2, 24 * 3600), ("01:59:59", 2, 1), ("23:00:00", 0, 3600),
                                               ("02:00:01", 2, 24 * 3600 - 1)])
def test_a_fresh_backup_is_not_repeated_and_the_wait_ends_at_the_hour(tmp_path, clock, hour, wait):
    hours, minutes, seconds = (int(part) for part in clock.split(":"))
    nightly = _Nightly(tmp_path, pg_dump="exit 1", sleeps=0,
                       now=str(86400 * 100 + hours * 3600 + minutes * 60 + seconds))
    (nightly.backups / "inferroute-20261226T020000Z.dump").write_text("x")
    waits, _ = nightly.run_until_it_waits(1, BACKUP_HOUR_UTC=str(hour))
    assert waits == [wait] and nightly.dumps() == 1


@pytest.mark.parametrize("clock, last_dump, made", [
    ("02:10", "1 02:30", 1),  # 23 h 40 min old, but the host was off at 02:00: the next would be 47.5 h after it
    ("02:10", "0 02:00", 0),  # tonight's
    ("01:00", "1 20:00", 0),  # a first deploy last evening: 02:00 is still to come
    ("01:00", "1 01:30", 1),  # off at 02:00 yesterday, and ever since
    ("23:59", "0 02:00", 0),
])
def test_a_start_makes_the_backup_that_the_last_hour_missed(tmp_path, clock, last_dump, made):
    midnight = 86400 * 100
    days_ago, at = last_dump.split()

    def seconds(clock: str) -> int:
        hours, minutes = clock.split(":")
        return int(hours) * 3600 + int(minutes) * 60

    nightly = _Nightly(tmp_path, pg_dump=_WRITE_HALF_A_DUMP, sleeps=0, now=str(midnight + seconds(clock)))
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime(midnight - int(days_ago) * DAY_S + seconds(at)))
    (nightly.backups / f"inferroute-{stamp}.dump").write_text("x")
    (nightly.backups / "inferroute-by-hand.dump").write_text("not one of the job's own")
    nightly.run_until_it_waits(1)
    assert nightly.dumps() - 2 == made


def test_a_metric_that_cannot_be_written_does_not_make_it_dump_all_day(tmp_path):
    nightly = _Nightly(tmp_path, pg_dump=_WRITE_HALF_A_DUMP, sleeps=0)
    waits, output = nightly.run_until_it_waits(1, BACKUP_RETRY_S="7", BACKUP_METRICS_FILE=_unwritable(tmp_path))
    assert waits != [7] and nightly.dumps() == 1 and "the backup failed" not in output


def test_a_failed_backup_is_tried_again_until_one_succeeds(tmp_path):
    failures = tmp_path / "failures"
    fail_twice = (f'echo x >> "{failures}"; [ "$(wc -l < "{failures}")" -gt 2 ] || '
                  f'{{ echo "disk full" >&2; exit 1; }}; {_WRITE_HALF_A_DUMP}')
    nightly = _Nightly(tmp_path, pg_dump=fail_twice, sleeps=2)
    waits, output = nightly.run_until_it_waits(3, BACKUP_RETRY_S="7")
    assert waits[:2] == [7, 7] and waits[2] > 0 and nightly.dumps() == 1
    assert output.count("the backup failed") == 2 and "disk full" in output


def test_an_hour_that_is_not_one_is_refused(tmp_path):
    result = subprocess.run(["bash", str(NIGHTLY)], capture_output=True, text=True, timeout=30,
                            env={"PATH": os.environ.get("PATH", ""), "BACKUP_DIR": str(tmp_path),
                                 "BACKUP_HOUR_UTC": "24"})
    assert result.returncode == 2 and "BACKUP_HOUR_UTC" in result.stderr
