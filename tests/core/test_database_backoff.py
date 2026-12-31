"""get_pool() must not retry a dead Postgres on every request."""
import asyncio
import logging
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from app.core import database
from app.core.database import Database, DatabaseUnavailable


@pytest.fixture
def failing_connect(monkeypatch):
    calls = {"n": 0}

    async def create_pool(**kwargs):
        calls["n"] += 1
        await asyncio.sleep(0)  # so that the callers after the first come to wait for it
        raise OSError("connection refused")

    monkeypatch.setattr(database.asyncpg, "create_pool", create_pool)
    return calls


@pytest.mark.asyncio
async def test_failed_connect_starts_backoff(failing_connect):
    db = Database(reconnect_backoff_s=60)
    with pytest.raises(OSError):
        await db.get_pool()
    for _ in range(100):
        with pytest.raises(DatabaseUnavailable):
            await db.get_pool()
    assert failing_connect["n"] == 1


@pytest.mark.asyncio
async def test_failed_startup_init_also_backs_off(failing_connect):
    db = Database(reconnect_backoff_s=60)
    with pytest.raises(OSError):
        await db.init()  # what app startup calls
    with pytest.raises(DatabaseUnavailable):
        await db.get_pool()
    assert failing_connect["n"] == 1


@pytest.mark.asyncio
async def test_retries_after_backoff_expires(failing_connect):
    db = Database(reconnect_backoff_s=0.05)
    with pytest.raises(OSError):
        await db.get_pool()
    await asyncio.sleep(0.06)
    with pytest.raises(OSError):
        await db.get_pool()
    assert failing_connect["n"] == 2


@pytest.mark.asyncio
async def test_concurrent_callers_share_one_attempt(failing_connect):
    db = Database(reconnect_backoff_s=60)
    results = await asyncio.gather(*(db.get_pool() for _ in range(20)),
                                   return_exceptions=True)
    assert failing_connect["n"] == 1
    assert all(isinstance(r, Exception) for r in results)


class RecordingPool:
    """A pool whose one connection records every statement it runs.

    fail_on: statements containing it raise (that many times, then succeed).
    gate: when given, every statement waits for it, like DDL queued on a lock.
    """

    def __init__(self, fail_on: str | None = None, *, failures: int = 1_000_000, gate: asyncio.Event | None = None):
        self.statements: list[str] = []
        self._fail_on, self._failures, self._gate = fail_on, failures, gate
        pool = self

        class Conn:
            async def execute(self, sql, *args, **kwargs):
                await pool._run(sql)

            async def fetchval(self, sql, *args):
                await pool._run(sql)
                return True if "pg_try_advisory_lock" in sql else None

            async def fetchrow(self, sql, *args):
                await pool._run(sql)
                # The RAG table's primary key, as this release creates it: nothing to re-key.
                return {"conname": "rag_documents_pkey", "columns": list(database.RAG_KEY_COLUMNS)}

            async def fetch(self, sql, *args):
                await pool._run(sql)
                return []  # schema_migrations records no version: every migration is applied

            def transaction(self):
                @asynccontextmanager
                async def transaction():
                    yield
                return transaction()

        self._conn = Conn()

    async def _run(self, sql: str) -> None:
        if self._gate is not None:
            await self._gate.wait()
        self.statements.append(sql)
        if self._fail_on and self._fail_on in sql and self._failures > 0:
            self._failures -= 1
            raise RuntimeError(f"refused: {self._fail_on}")

    def acquire(self):
        @asynccontextmanager
        async def conn():
            yield self._conn
        return conn()

    async def close(self):
        self.closed = True


def serve(monkeypatch, *pools_or_errors):
    """create_pool returns (or raises) these in turn."""
    queue = list(pools_or_errors)

    async def create_pool(**kwargs):
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(database.asyncpg, "create_pool", create_pool)


@pytest.mark.asyncio
async def test_a_reconnect_on_a_requests_path_does_not_wait_for_the_migration(monkeypatch):
    # The startup migration used to run again inside get_pool() when Postgres
    # came back: the request that reconnected waited on DDL, and on the locks
    # the DDL queued behind, for up to the 30 s command timeout.
    gate = asyncio.Event()
    pool = RecordingPool(gate=gate)
    serve(monkeypatch, OSError("connection refused"), pool)
    db = Database(reconnect_backoff_s=0.01)
    with pytest.raises(OSError):
        await db.init()  # Postgres was down at startup
    await asyncio.sleep(0.02)
    assert await asyncio.wait_for(db.get_pool(), timeout=1) is pool  # the DDL is still held up
    assert db.migration["schema"] == "pending"
    gate.set()
    await db.wait_for_background()  # the migration it missed ran off the request path
    assert database.CORE_SCHEMA_SQL in pool.statements
    assert db.migration == {"schema": "ok", "rag": "ok", "indexes": "ok"}


@pytest.mark.asyncio
async def test_a_core_schema_that_fails_at_startup_is_retried_in_the_background(monkeypatch):
    pool = RecordingPool(fail_on="CREATE TABLE IF NOT EXISTS usage_log", failures=2)
    serve(monkeypatch, pool)
    db = Database(reconnect_backoff_s=0.01)
    with pytest.raises(RuntimeError):
        await db.init()  # e.g. a table held locked past lock_timeout
    assert await db.get_pool() is pool  # still serving: the tables may be in place already
    await asyncio.wait_for(db.wait_for_background(), timeout=1)
    assert db.migration == {"schema": "ok", "rag": "ok", "indexes": "ok"}
    assert pool.statements.count(database.CORE_SCHEMA_SQL) == 3


@pytest.mark.asyncio
async def test_without_pgvector_the_gateway_still_gets_its_tables(monkeypatch):
    pool = RecordingPool(fail_on="CREATE EXTENSION IF NOT EXISTS vector")
    serve(monkeypatch, pool)
    db = Database()
    await db.init()  # does not raise: only the RAG step failed
    await db.wait_for_background()
    assert db.migration == {"schema": "ok", "rag": "failed: RuntimeError", "indexes": "ok"}


@pytest.mark.asyncio
async def test_large_table_indexes_are_built_concurrently_one_statement_at_a_time(monkeypatch):
    pool = RecordingPool()
    serve(monkeypatch, pool)
    db = Database()
    await db.init()
    await db.wait_for_background()
    builds = [sql for sql in pool.statements if sql.startswith(("CREATE INDEX", "CREATE UNIQUE INDEX"))]
    assert builds == [index.create_sql(name) for name, index in database.ONLINE_INDEXES.items()]
    assert all(" CONCURRENTLY IF NOT EXISTS " in sql for sql in builds)


@pytest.mark.asyncio
async def test_the_connected_log_line_names_no_credential(monkeypatch, caplog):
    # A made-up DSN: asyncpg takes the password from the query string as well as the user part.
    serve(monkeypatch, RecordingPool())
    caplog.set_level(logging.INFO, logger="inferroute")
    await Database().connect("postgresql://ir@db.internal:5432/inferroute?password=made-up-secret-7f3a")
    assert "Postgres connected: postgresql://db.internal:5432/inferroute" in caplog.text
    assert "made-up-secret-7f3a" not in caplog.text


@pytest.mark.asyncio
async def test_a_pool_smaller_than_the_least_asked_for_is_opened_at_its_size(monkeypatch):
    asked = {}

    async def create_pool(**kwargs):
        asked.update(kwargs)
        return RecordingPool()

    monkeypatch.setattr(database.asyncpg, "create_pool", create_pool)
    await Database().connect("postgresql://db/x", min_size=2, max_size=1)
    assert (asked["min_size"], asked["max_size"]) == (1, 1)  # asyncpg refuses a least above the most


@pytest.mark.asyncio
async def test_a_failed_migration_is_not_tried_again_before_the_backoff_is_over(monkeypatch):
    pool = RecordingPool(fail_on="CREATE TABLE IF NOT EXISTS usage_log")
    serve(monkeypatch, pool)
    db = Database(reconnect_backoff_s=60)
    with pytest.raises(RuntimeError):
        await db.init()
    for _ in range(100):
        await asyncio.sleep(0)
    assert pool.statements.count(database.CORE_SCHEMA_SQL) == 1
    await db.close()


@pytest.mark.asyncio
async def test_one_piece_of_background_work_at_a_time_and_its_failure_is_nobody_else_s():
    db, go_on, ran = Database(), asyncio.Event(), []

    async def work(name: str) -> None:
        ran.append(name)
        await go_on.wait()
        raise OSError(name)

    db._run_in_background(work("first"))
    second = work("second")
    db._run_in_background(second)  # the first is still at it
    assert second.cr_frame is None  # and this one is closed, not left to be collected unawaited
    go_on.set()
    await db.wait_for_background()  # does not raise
    db._run_in_background(work("third"))
    await db.wait_for_background()
    assert ran == ["first", "third"]


@pytest.mark.asyncio
async def test_an_instance_waiting_for_the_index_lock_asks_now_and_then_and_not_without_end():
    asked = []

    class Conn:
        async def fetchval(self, sql, *args):
            asked.append(sql)
            return False

    waiting = asyncio.create_task(Database._wait_for_index_lock(Conn()))
    for _ in range(100):
        await asyncio.sleep(0)
    waiting.cancel()
    assert len(asked) == 1


@pytest.mark.asyncio
async def test_the_rag_key_moves_first_and_an_index_that_fails_is_reported_and_holds_none_back(monkeypatch):
    names = list(database.ONLINE_INDEXES)
    pool = RecordingPool(fail_on=f"IF NOT EXISTS {names[0]} ")
    fetchval = pool._conn.fetchval

    async def with_a_rag_table(sql, *args):
        found = await fetchval(sql, *args)
        return True if "to_regclass('rag_documents')" in sql else found

    pool._conn.fetchval = with_a_rag_table
    serve(monkeypatch, pool)
    db = Database()
    await db.init()
    await db.wait_for_background()
    assert db.migration == {"schema": "ok", "rag": "ok", "indexes": "failed: RuntimeError"}
    steps = [sql for sql in pool.statements if sql == database._RAG_PRIMARY_KEY_SQL or " CONCURRENTLY IF NOT EXISTS " in sql]
    assert steps == [database._RAG_PRIMARY_KEY_SQL,
                     *(database.ONLINE_INDEXES[name].create_sql(name) for name in names)]


@pytest.mark.asyncio
@pytest.mark.parametrize("valid, statements", [
    (True, []), (None, ["CREATE"]), (False, ["DROP", "CREATE"]),  # None: there is no such index
])
async def test_an_index_a_build_left_invalid_is_dropped_and_built_again(valid, statements):
    ran = []

    class Conn:
        async def fetchval(self, sql, *args):
            return valid

        async def execute(self, sql, **options):
            ran.append(sql.split()[0])

    await Database._build_index(Conn(), "idx_x", database.OnlineIndex("usage_log(x)"))
    assert ran == statements


def test_the_name_a_migration_is_recorded_under_fits_its_column():
    assert len(database._applied_by("x" * 300)) == 256
    assert database._applied_by("python -m app.migrate").startswith("python -m app.migrate on ")


@pytest.mark.asyncio
async def test_the_backoff_lasts_as_long_as_it_says_and_no_longer(failing_connect, monkeypatch):
    now = [100.0]
    monkeypatch.setattr(database, "time", SimpleNamespace(monotonic=lambda: now[0]))
    db = Database(reconnect_backoff_s=30.0)
    with pytest.raises(OSError):
        await db.get_pool()
    now[0] = 129.5
    with pytest.raises(DatabaseUnavailable, match="next reconnect attempt in"):
        await db.get_pool()
    now[0] = 130.0
    with pytest.raises(OSError):
        await db.get_pool()
    assert failing_connect["n"] == 2


@pytest.mark.asyncio
async def test_closing_ends_the_work_in_the_background_and_the_pool(monkeypatch):
    pool = RecordingPool(gate=asyncio.Event())  # an index build that never ends
    db = Database()
    db._pool = pool
    db._run_in_background(db._build_online_indexes())
    await asyncio.sleep(0)
    await asyncio.wait_for(db.close(), timeout=5)
    assert db._background.cancelled() and pool.closed and db._pool is None


@pytest.mark.asyncio
@pytest.mark.parametrize("current, drop_old", [
    ({"conname": "rag_documents_pkey", "columns": ["id"]}, 'DROP CONSTRAINT "rag_documents_pkey", '), (None, "")])
async def test_an_earlier_rag_key_is_swapped_for_the_index_and_waits_five_seconds_at_most_for_the_table(current, drop_old):
    pool = RecordingPool()

    async def fetchrow(sql, *args):
        return current

    pool._conn.fetchrow = fetchrow
    await Database()._move_rag_key(pool._conn)
    built, *swapped = pool.statements[1:]  # after the look whether the index is there
    assert built == database._RAG_KEY.create_sql(database._RAG_KEY_INDEX) and built.startswith("CREATE UNIQUE INDEX")
    assert swapped == ["SET LOCAL lock_timeout = '5s'",
                       f"ALTER TABLE rag_documents {drop_old}ADD CONSTRAINT rag_documents_pkey "
                       f"PRIMARY KEY USING INDEX {database._RAG_KEY_INDEX}"]
