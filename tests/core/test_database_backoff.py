"""get_pool() must not retry a dead Postgres on every request."""
import asyncio
import logging
from contextlib import asynccontextmanager

import pytest

from app.core import database
from app.core.database import Database, DatabaseUnavailable


@pytest.fixture
def failing_connect(monkeypatch):
    calls = {"n": 0}

    async def create_pool(**kwargs):
        calls["n"] += 1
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
        pass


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
