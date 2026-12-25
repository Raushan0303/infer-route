import asyncio
import logging
import time
from urllib.parse import urlsplit, urlunsplit

import asyncpg
from app.core.config import settings

logger = logging.getLogger("inferroute")


# The startup migration runs in three steps, so that a slow or failing step
# cannot take the gateway's billing record down with it:
#
# 1. SCHEMA_SQL, one transaction: every table and column the gateway writes
#    to. Only DDL that is instant on a table of any size (CREATE ... IF NOT
#    EXISTS, ADD COLUMN with no default or a constant one). A statement that
#    rewrites a table (ALTER COLUMN ... TYPE) would hold an exclusive lock
#    for as long as the rewrite takes, blocking every insert, and on a large
#    usage_log outlast the 30 s command timeout, rolling the whole step back
#    on every start. lock_timeout bounds the wait for a busy table's lock.
# 2. ONLINE_INDEXES: indexes added to tables that may already be large,
#    built in the background after startup with CREATE INDEX CONCURRENTLY
#    (no write lock), one statement at a time outside any transaction. A
#    failure is logged and retried at the next start.
# 3. RAG_SCHEMA_SQL: pgvector and the RAG table. A Postgres without the
#    extension skips this step; everything else keeps working.
#
# Each instance migrates once, at startup. A reconnect later (Postgres came
# back) only reconnects: DDL never runs on a request's path.

SCHEMA_SQL = """
-- One instance migrates at a time: several starting together would race on
-- CREATE TABLE IF NOT EXISTS. The lock ends with this script's transaction.
SELECT pg_advisory_xact_lock(7349001);
-- A table another session holds locked fails this step after 5 s (retried
-- at the next start) instead of queueing every query behind it.
SET LOCAL lock_timeout = '5s';

-- Feedback table
CREATE TABLE IF NOT EXISTS feedback (
    id SERIAL PRIMARY KEY,
    trace_id VARCHAR(64) NOT NULL,
    thumbs VARCHAR(10) NOT NULL,
    comment TEXT DEFAULT '',
    model VARCHAR(128) DEFAULT '',
    provider VARCHAR(64) DEFAULT '',
    variant VARCHAR(10) DEFAULT '',
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Usage tracking table. `model` is the model that served the call.
CREATE TABLE IF NOT EXISTS usage_log (
    id SERIAL PRIMARY KEY,
    tenant_id VARCHAR(128) NOT NULL,
    provider VARCHAR(64) NOT NULL,
    model VARCHAR(128) NOT NULL,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd DECIMAL(10, 6) DEFAULT 0,
    cache_hit BOOLEAN DEFAULT FALSE,
    routing_decision VARCHAR(128) DEFAULT '',
    trace_id VARCHAR(64) DEFAULT '',
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Attribution columns, added in place: the table may already hold rows.
-- ADD COLUMN IF NOT EXISTS with a constant default or none is instant (no
-- rewrite) and safe to run on every start.
ALTER TABLE usage_log ADD COLUMN IF NOT EXISTS request_id VARCHAR(64);
ALTER TABLE usage_log ADD COLUMN IF NOT EXISTS key_id VARCHAR(64);
ALTER TABLE usage_log ADD COLUMN IF NOT EXISTS requested_model VARCHAR(256);
ALTER TABLE usage_log ADD COLUMN IF NOT EXISTS cache_read_tokens INTEGER NOT NULL DEFAULT 0;
ALTER TABLE usage_log ADD COLUMN IF NOT EXISTS cache_write_tokens INTEGER NOT NULL DEFAULT 0;
ALTER TABLE usage_log ADD COLUMN IF NOT EXISTS finish_reason VARCHAR(32);
ALTER TABLE usage_log ADD COLUMN IF NOT EXISTS metadata JSONB NOT NULL DEFAULT '{}'::jsonb;

-- Six decimals rounds a short Haiku call ($0.0000035) by 14%, and per-campaign
-- totals add those errors up. Changing cost_usd's type would rewrite the
-- table; a new column is instant. Rows write both, and readers take
-- COALESCE(cost_usd_exact, cost_usd): exact where it exists.
ALTER TABLE usage_log ADD COLUMN IF NOT EXISTS cost_usd_exact NUMERIC(20, 10);

-- API keys (app/auth): hashes only, never a key.
CREATE TABLE IF NOT EXISTS api_keys (
    key_id VARCHAR(32) PRIMARY KEY,
    key_hash CHAR(64) NOT NULL UNIQUE,
    tenant VARCHAR(64) NOT NULL,
    name VARCHAR(128) NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    revoked_at TIMESTAMPTZ,
    limits JSONB NOT NULL DEFAULT '{}'::jsonb,
    allowed_models TEXT[] NOT NULL DEFAULT '{}'
);

-- Per-tenant limits shared by all of a tenant's keys (its plan).
CREATE TABLE IF NOT EXISTS tenant_limits (
    tenant VARCHAR(64) PRIMARY KEY,
    limits JSONB NOT NULL DEFAULT '{}'::jsonb,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- Routing configs table (Portkey-style per-tenant config)
CREATE TABLE IF NOT EXISTS routing_configs (
    id SERIAL PRIMARY KEY,
    config_id VARCHAR(128) NOT NULL,
    tenant_id VARCHAR(128) NOT NULL,
    name VARCHAR(256) DEFAULT '',
    targets JSONB NOT NULL DEFAULT '[]',
    latency_budget_ms INTEGER DEFAULT NULL,
    cost_ceiling DECIMAL(10, 6) DEFAULT NULL,
    fallback_targets JSONB DEFAULT '[]',
    retry_attempts INTEGER DEFAULT 3,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW(),
    UNIQUE(tenant_id, config_id)
);

-- Indexes for performance
CREATE INDEX IF NOT EXISTS idx_feedback_trace_id ON feedback(trace_id);
CREATE INDEX IF NOT EXISTS idx_feedback_created_at ON feedback(created_at);
CREATE INDEX IF NOT EXISTS idx_usage_log_tenant_id ON usage_log(tenant_id);
CREATE INDEX IF NOT EXISTS idx_usage_log_created_at ON usage_log(created_at);
CREATE INDEX IF NOT EXISTS idx_api_keys_tenant ON api_keys(tenant);
CREATE INDEX IF NOT EXISTS idx_routing_configs_tenant ON routing_configs(tenant_id);
CREATE UNIQUE INDEX IF NOT EXISTS idx_routing_configs_lookup ON routing_configs(tenant_id, config_id);
"""

# name -> what it indexes. Added after usage_log may already hold millions of rows.
ONLINE_INDEXES = {
    "idx_usage_log_tenant_created": "usage_log(tenant_id, created_at)",
    "idx_usage_log_request_id": "usage_log(request_id)",
}
_INDEX_LOCK = 7349002  # a session advisory lock: one instance builds indexes at a time
_INDEX_BUILD_TIMEOUT_S = 6 * 3600  # a concurrent build of a large table's index takes minutes, not 30 s

RAG_SCHEMA_SQL = """
SELECT pg_advisory_xact_lock(7349001);
SET LOCAL lock_timeout = '5s';
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS rag_documents (
    id VARCHAR(128) PRIMARY KEY,
    tenant_id VARCHAR(128) NOT NULL,
    namespace VARCHAR(256) NOT NULL DEFAULT '',
    content TEXT NOT NULL,
    embedding vector(1536),
    metadata JSONB DEFAULT '{}',
    created_at TIMESTAMPTZ DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_rag_documents_tenant_namespace ON rag_documents(tenant_id, namespace);
"""

# Whether a migration step is in place: "ok", "pending" (not run yet) or "failed: <why>".
MigrationState = dict[str, str]



def _without_password(dsn: str) -> str:
    """The DSN fit for a log line: postgresql://user:secret@host/db -> postgresql://user:***@host/db."""
    parts = urlsplit(dsn)
    if not parts.password:
        return dsn
    netloc = parts.netloc.replace(f":{parts.password}@", ":***@", 1)
    return urlunsplit(parts._replace(netloc=netloc))


class DatabaseUnavailable(RuntimeError):
    """Postgres is down and the reconnect backoff has not expired yet."""


class Database:
    """Async Postgres connection pool with schema auto-initialization.

    If Postgres is unreachable, a failed connect starts a backoff window.
    Inside that window get_pool() raises DatabaseUnavailable immediately
    instead of reconnecting, so a missing database costs each request
    microseconds rather than a full connect attempt.
    """

    def __init__(self, reconnect_backoff_s: float = 30.0):
        self._pool: asyncpg.Pool | None = None
        self._lock: asyncio.Lock | None = None
        self._next_attempt_at = 0.0
        self.reconnect_backoff_s = reconnect_backoff_s
        self.migration: MigrationState = {"schema": "pending", "indexes": "pending", "rag": "pending"}
        self._background: asyncio.Task | None = None  # the index build, or a migration after a late connect

    async def init(self, dsn: str = None, min_size: int = 2, max_size: int = 10):
        """Connect and migrate: the startup path.

        Raises when Postgres cannot be reached, or when the core schema fails;
        the pool then stays open (the tables may well be in place from an
        earlier start) and the migration is retried in the background.
        """
        await self.connect(dsn, min_size, max_size)
        try:
            await self.migrate()
        except Exception:
            self._run_in_background(self._migrate_late(delay_s=self.reconnect_backoff_s))
            raise

    async def connect(self, dsn: str = None, min_size: int = 2, max_size: int = 10):
        """Open the pool and nothing else. A failure starts the reconnect backoff."""
        dsn = dsn or settings.postgres_dsn
        try:
            pool = await asyncpg.create_pool(
                dsn=dsn,
                min_size=min_size,
                max_size=max_size,
                command_timeout=30,
            )
        except Exception:
            self._next_attempt_at = time.monotonic() + self.reconnect_backoff_s
            raise
        self._pool = pool
        self._next_attempt_at = 0.0
        logger.info("Postgres connected: %s", _without_password(dsn))

    async def migrate(self) -> MigrationState:
        """The core schema and the RAG step now; the index build in the background.

        Raises only when the core schema fails.
        """
        await self._migrate_tables()
        self._run_in_background(self._build_online_indexes())
        return self.migration

    async def _migrate_tables(self) -> None:
        async with self._pool.acquire() as conn:
            try:
                await conn.execute(SCHEMA_SQL)
            except Exception as e:
                self.migration["schema"] = f"failed: {type(e).__name__}"
                raise
            self.migration["schema"] = "ok"
            self.migration["rag"] = await self._step(conn, RAG_SCHEMA_SQL, "RAG tables (pgvector)")

    async def wait_for_background(self) -> None:
        """Until the background index build (or late migration) is over. For shutdown and tests."""
        if self._background is not None:
            await asyncio.gather(self._background, return_exceptions=True)

    def _run_in_background(self, work) -> None:
        if self._background is not None and not self._background.done():
            work.close()  # one at a time; the next start retries what this one skips
            return
        self._background = asyncio.get_running_loop().create_task(work)

    async def _migrate_late(self, delay_s: float = 0.0) -> None:
        """The migration startup could not finish, retried off the request path until it is in place.

        Runs as the background task itself, so it builds the indexes here
        rather than scheduling them as a second one.
        """
        while True:
            await asyncio.sleep(delay_s)
            try:
                await self._migrate_tables()
                break
            except Exception as e:
                delay_s = self.reconnect_backoff_s
                logger.warning("Postgres migration failed, retried in %.0f s: %s", delay_s, e)
        await self._build_online_indexes()

    async def _step(self, conn, sql: str, what: str) -> str:
        try:
            await conn.execute(sql)
            return "ok"
        except Exception as e:
            logger.warning("Postgres migration step skipped, the gateway runs without it: %s (%s: %s)",
                           what, type(e).__name__, e)
            return f"failed: {type(e).__name__}"

    async def _build_online_indexes(self) -> None:
        try:
            async with self._pool.acquire() as conn:
                if not await conn.fetchval("SELECT pg_try_advisory_lock($1)", _INDEX_LOCK):
                    self.migration["indexes"] = "ok"  # another instance is building them now
                    return
                try:
                    for name, target in ONLINE_INDEXES.items():
                        await self._build_index(conn, name, target)
                finally:
                    await conn.execute("SELECT pg_advisory_unlock($1)", _INDEX_LOCK)
            self.migration["indexes"] = "ok"
        except Exception as e:
            logger.warning("Postgres index build failed, retried at the next start (%s: %s)", type(e).__name__, e)
            self.migration["indexes"] = f"failed: {type(e).__name__}"

    @staticmethod
    async def _build_index(conn, name: str, target: str) -> None:
        valid = await conn.fetchval(
            "SELECT i.indisvalid FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid "
            "WHERE c.relname = $1 AND c.relnamespace = current_schema()::regnamespace", name)
        if valid:
            return
        if valid is False:  # a concurrent build that failed half-way leaves an invalid index: rebuild it
            await conn.execute(f"DROP INDEX CONCURRENTLY IF EXISTS {name}", timeout=_INDEX_BUILD_TIMEOUT_S)
        await conn.execute(f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {name} ON {target}",
                           timeout=_INDEX_BUILD_TIMEOUT_S)

    async def get_pool(self) -> asyncpg.Pool:
        if self._pool is not None:
            return self._pool
        self._raise_if_backing_off()
        if self._lock is None:
            self._lock = asyncio.Lock()
        async with self._lock:
            # Another request may have connected, or failed, while we waited.
            if self._pool is not None:
                return self._pool
            self._raise_if_backing_off()
            # Only a reconnect: a migration on a request's path would make
            # that request (and every one queued behind its locks) wait on DDL.
            await self.connect()
            if self.migration["schema"] != "ok":
                self._run_in_background(self._migrate_late())
        return self._pool

    def _raise_if_backing_off(self) -> None:
        remaining = self._next_attempt_at - time.monotonic()
        if remaining > 0:
            raise DatabaseUnavailable(
                f"Postgres unavailable; next reconnect attempt in {remaining:.0f}s"
            )

    async def close(self):
        if self._background is not None and not self._background.done():
            self._background.cancel()
            await asyncio.gather(self._background, return_exceptions=True)
        if self._pool:
            await self._pool.close()
            self._pool = None
            logger.info("Postgres connection pool closed")


db = Database()
