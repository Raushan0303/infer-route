import asyncio
import functools
import logging
import re
import time
from dataclasses import dataclass
from urllib.parse import urlsplit, urlunsplit

import asyncpg
from app.core.config import settings
from app.observability.logs import start_outside_request

logger = logging.getLogger("inferroute")

# The longest a tenant-data write (a RAG upsert, feedback, a routing config)
# waits for a pooled connection. asyncpg's default is to wait for ever, so a
# busy pool held a write past any bound; past this the write takes its
# Postgres-unavailable path. Its request's deadline
# (app/gateway/write_deadline.py) bounds the whole write in any case.
POOL_ACQUIRE_TIMEOUT_S = 5.0


# The startup migration runs in three steps, so that a slow or failing step
# cannot take the gateway's billing record down with it:
#
# 1. SCHEMA_SQL, one transaction: every table and column the gateway writes
#    to. Only DDL that is instant on a table of any size (CREATE ... IF NOT
#    EXISTS, ADD COLUMN with no default or a constant one). A statement that
#    rewrites a table (ALTER COLUMN ... TYPE) would hold an exclusive lock
#    for as long as the rewrite takes, blocking every insert, and on a large
#    usage_log outlast the 30 s command timeout, rolling the whole step back
#    on every start. lock_timeout bounds the wait for a busy table's lock,
#    and a start with nothing to add waits for none (_when_missing).
# 2. ONLINE_INDEXES: indexes added to tables that may already be large,
#    built in the background after startup with CREATE INDEX CONCURRENTLY
#    (no write lock), one statement at a time outside any transaction. A
#    failure is logged and retried at the next start; each index on its own,
#    so one busy table holds no other step back.
# 3. RAG_SCHEMA_SQL: pgvector and the RAG table. A Postgres without the
#    extension skips this step; everything else keeps working. A RAG table
#    made by an earlier release is re-keyed in step 2's background work
#    (see RAG_KEY_COLUMNS).
#
# Each instance migrates once, at startup. A reconnect later (Postgres came
# back) only reconnects: DDL never runs on a request's path.

# ALTER TABLE takes its table's ACCESS EXCLUSIVE lock, and CREATE INDEX its
# SHARE lock, before either looks for what it would add. Even with nothing to
# add, each queues behind a long lock on the table (another instance's
# CREATE INDEX CONCURRENTLY holds one for minutes on a large usage_log), and
# every INSERT queues behind the queued statement, for up to lock_timeout, on
# every start. So the scripts run each ADD COLUMN and CREATE INDEX only when
# the catalog, which a lookup does not lock, says its column or index is missing.
_ADD_COLUMN = re.compile(r"^ALTER TABLE (\w+) ADD COLUMN IF NOT EXISTS (\w+) .*;$", re.MULTILINE)
_CREATE_INDEX = re.compile(r"^CREATE (?:UNIQUE )?INDEX IF NOT EXISTS (\w+) ON .*;$", re.MULTILINE)


def _when_missing(script: str) -> str:
    """`script` with each ADD COLUMN and CREATE INDEX statement run only when what it adds is missing."""
    script = _ADD_COLUMN.sub(lambda m: _only_if(
        f"NOT EXISTS (SELECT FROM pg_attribute WHERE attrelid = '{m[1]}'::regclass AND attname = '{m[2]}' "
        f"AND NOT attisdropped)", m[0]), script)
    return _CREATE_INDEX.sub(lambda m: _only_if(f"to_regclass('{m[1]}') IS NULL", m[0]), script)


def _only_if(condition: str, statement: str) -> str:
    return f"DO $$ BEGIN IF {condition} THEN {statement} END IF; END $$;"


SCHEMA_SQL = _when_missing("""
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

-- The tenant that gave the feedback: a tenant's stats count only its own
-- rows (GET /v1/feedback/stats). NULL on rows written before it, which only
-- the admin token's every-tenant count includes.
ALTER TABLE feedback ADD COLUMN IF NOT EXISTS tenant_id VARCHAR(128);

-- Usage tracking table. `model` is the model that served the call. A 64-bit
-- id: a 32-bit one runs out at 2,147,483,647 rows, and every row after that
-- is refused. A table made before keeps its id until it is converted by hand
-- (_warn_if_usage_id_is_32_bit), since the change rewrites the table.
CREATE TABLE IF NOT EXISTS usage_log (
    id BIGSERIAL PRIMARY KEY,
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
-- rewrite) and safe to run on every start; it runs only when the column is
-- missing (_when_missing).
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

-- True for a row Postgres refused as written, stored with its text made
-- storable (app/gateway/usage_row.py): a label may be shortened, the counts
-- and the cost are as billed. A constant default: instant, no rewrite.
ALTER TABLE usage_log ADD COLUMN IF NOT EXISTS sanitized BOOLEAN NOT NULL DEFAULT FALSE;

-- Each row's own id, fixed when the gateway makes the row (before its first
-- INSERT, and kept with it in the outbox). One request can bill more than
-- one row, so request_id is not the key. NULL on rows made before it.
ALTER TABLE usage_log ADD COLUMN IF NOT EXISTS row_id UUID;

-- How cost_usd was arrived at, as in x_routing.cost_status: priced,
-- estimated (the provider never reported the usage), unknown (cost_usd is
-- NULL: no price, or an attempt that got no answer) or not_billed. NULL on
-- rows written before it.
ALTER TABLE usage_log ADD COLUMN IF NOT EXISTS cost_status VARCHAR(16);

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

-- When a key stops working (set when it is issued, or by a rotation's grace
-- period), and the scopes it may use (NULL = all, as for every key made
-- before). No default: instant on a table of any size.
ALTER TABLE api_keys ADD COLUMN IF NOT EXISTS expires_at TIMESTAMPTZ;
ALTER TABLE api_keys ADD COLUMN IF NOT EXISTS scopes TEXT[];

-- Operator tokens for the admin API (app/auth/keys.py ProvisioningToken):
-- hashes only, and each limited to the tenants whose names start with its prefix.
CREATE TABLE IF NOT EXISTS provisioning_tokens (
    token_id VARCHAR(32) PRIMARY KEY,
    token_hash CHAR(64) NOT NULL UNIQUE,
    name VARCHAR(128) NOT NULL,
    tenant_prefix VARCHAR(64) NOT NULL,
    scopes TEXT[] NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    expires_at TIMESTAMPTZ,
    revoked_at TIMESTAMPTZ
);

-- Every change to the tables above, written in the change's own transaction
-- (app/auth/store.py). Public handles only: never a key, a token or a hash.
CREATE TABLE IF NOT EXISTS audit_log (
    id BIGSERIAL PRIMARY KEY,
    at TIMESTAMPTZ NOT NULL,
    actor VARCHAR(128) NOT NULL,
    action VARCHAR(64) NOT NULL,
    tenant VARCHAR(64),
    subject VARCHAR(64),
    request_id VARCHAR(64),
    detail JSONB NOT NULL DEFAULT '{}'::jsonb
);

-- The names of deleted tenants (DELETE /v1/admin/tenants/{tenant}), never
-- reused: a tenant's id is derived from its name, and its usage_log rows
-- outlive it, so a new tenant under the name would read the old one's.
CREATE TABLE IF NOT EXISTS deleted_tenants (
    tenant VARCHAR(64) PRIMARY KEY,
    deleted_at TIMESTAMPTZ NOT NULL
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
CREATE INDEX IF NOT EXISTS idx_audit_log_tenant ON audit_log(tenant, id);
CREATE INDEX IF NOT EXISTS idx_routing_configs_tenant ON routing_configs(tenant_id);
CREATE UNIQUE INDEX IF NOT EXISTS idx_routing_configs_lookup ON routing_configs(tenant_id, config_id);

-- The bill of record (package 11, MON-05): everything an invoice needs is on
-- the row, and a billing period can be closed. Kept together here, in one
-- block, for package 13's versioned migrations.
-- purpose: 'tenant' for the tenant's own calls, 'gateway_internal' for a
-- call the gateway made for itself because of the tenant's request (the
-- classifier, the semantic cache's embeddings, shadow traffic). part: the
-- models that billed for one call, one row each, 0 first. unit_prices: USD
-- per 1M tokens of each kind, as billed (region and long-context tier
-- applied); price_version: the price table's fingerprint; region: where the
-- provider ran the call (usage.inference_geo). Constant defaults or none:
-- each is instant on a table of any size.
ALTER TABLE usage_log ADD COLUMN IF NOT EXISTS purpose VARCHAR(32) NOT NULL DEFAULT 'tenant';
ALTER TABLE usage_log ADD COLUMN IF NOT EXISTS part SMALLINT NOT NULL DEFAULT 0;
ALTER TABLE usage_log ADD COLUMN IF NOT EXISTS cache_write_1h_tokens INTEGER NOT NULL DEFAULT 0;
ALTER TABLE usage_log ADD COLUMN IF NOT EXISTS unit_prices JSONB;
ALTER TABLE usage_log ADD COLUMN IF NOT EXISTS price_version VARCHAR(32);
ALTER TABLE usage_log ADD COLUMN IF NOT EXISTS region VARCHAR(32);
-- The period (a UTC calendar month, 'YYYY-MM') a row is billed in, set by
-- the trigger below: the month it was made, or, when that month is closed
-- (a row replayed late from an outbox), the first open month after it, with
-- belongs_to_period saying which month it was made in. NULL on rows written
-- before: their period is their created_at's month.
ALTER TABLE usage_log ADD COLUMN IF NOT EXISTS billing_period CHAR(7);
ALTER TABLE usage_log ADD COLUMN IF NOT EXISTS belongs_to_period CHAR(7);

-- Closed periods (POST /v1/admin/usage/periods/{period}/close), with what
-- they held when they were closed. A closed period takes no new row and its
-- rows cannot be changed.
CREATE TABLE IF NOT EXISTS usage_periods (
    period CHAR(7) PRIMARY KEY,
    closed_at TIMESTAMPTZ NOT NULL,
    closed_by VARCHAR(128) NOT NULL,
    row_count BIGINT NOT NULL,
    cost_usd NUMERIC(20, 10) NOT NULL
);

CREATE OR REPLACE FUNCTION usage_log_billing_period() RETURNS trigger LANGUAGE plpgsql AS $fn$
DECLARE
    made_in CHAR(7);
    billed_in CHAR(7);
BEGIN
    IF TG_OP = 'UPDATE' THEN
        IF EXISTS (SELECT 1 FROM usage_periods WHERE period = COALESCE(
                OLD.billing_period, to_char(OLD.created_at AT TIME ZONE 'UTC', 'YYYY-MM'))) THEN
            RAISE EXCEPTION 'usage_log row % is billed in a closed period', OLD.id
                USING ERRCODE = 'object_not_in_prerequisite_state';
        END IF;
        RETURN NEW;
    END IF;
    made_in := to_char(COALESCE(NEW.created_at, NOW()) AT TIME ZONE 'UTC', 'YYYY-MM');
    billed_in := made_in;
    WHILE EXISTS (SELECT 1 FROM usage_periods WHERE period = billed_in) LOOP
        billed_in := to_char(to_date(billed_in, 'YYYY-MM') + INTERVAL '1 month', 'YYYY-MM');
    END LOOP;
    NEW.billing_period := billed_in;
    NEW.belongs_to_period := CASE WHEN billed_in <> made_in THEN made_in END;
    RETURN NEW;
END
$fn$;

DO $$ BEGIN
    IF NOT EXISTS (SELECT FROM pg_trigger WHERE tgrelid = 'usage_log'::regclass
                   AND tgname = 'usage_log_billing_period') THEN
        CREATE TRIGGER usage_log_billing_period BEFORE INSERT OR UPDATE ON usage_log
            FOR EACH ROW EXECUTE FUNCTION usage_log_billing_period();
    END IF;
END $$;
""")


@dataclass(frozen=True)
class OnlineIndex:
    target: str  # "table(columns)"
    unique: bool = False
    # For a unique index: deletes the rows a build found duplicated, when a
    # duplicate can only be the same row written twice.
    remove_duplicates_sql: str | None = None

    def create_sql(self, name: str) -> str:
        kind = "UNIQUE INDEX" if self.unique else "INDEX"
        return f"CREATE {kind} CONCURRENTLY IF NOT EXISTS {name} ON {self.target}"


# Effectively-once usage rows: this index refuses a row_id usage_log has
# (app/gateway/routes.py _insert_usage reads that refusal as "written before"),
# so an outbox replay cut off after its INSERT does not bill twice. Until it
# is in place, such a replay can write a row twice; a row_id names one billed
# attempt, so the build removes the later copies and runs again. First among
# the online indexes, to keep that window short.
USAGE_ROW_ID_INDEX = "idx_usage_log_row_id"

# name -> what it indexes. Added after usage_log may already hold millions of rows.
ONLINE_INDEXES = {
    USAGE_ROW_ID_INDEX: OnlineIndex(
        "usage_log(row_id)", unique=True,
        remove_duplicates_sql="DELETE FROM usage_log later USING usage_log earlier "
                              "WHERE later.row_id = earlier.row_id AND later.id > earlier.id"),
    "idx_usage_log_tenant_created": OnlineIndex("usage_log(tenant_id, created_at)"),
    "idx_usage_log_request_id": OnlineIndex("usage_log(request_id)"),
    # The admin export reads one tenant's period (app/gateway/usage_export.py).
    "idx_usage_log_tenant_period": OnlineIndex("usage_log(tenant_id, billing_period)"),
}
_INDEX_LOCK = 7349002  # a session advisory lock: one instance builds indexes at a time
_INDEX_BUILD_TIMEOUT_S = 6 * 3600  # a concurrent build of a large table's index takes minutes, not 30 s

# A RAG document belongs to one tenant and namespace. Clients choose the ids
# ("faq-1"), so a key on id alone let one tenant's upsert overwrite another
# tenant's document, which the other tenant's next query then put in its
# prompt. A table made before this key keeps its old one until the
# background step moves it, without a long lock: the new unique index is
# built CONCURRENTLY, then the primary key is swapped onto it in a short
# transaction, which is catalog-only (the index exists and every key column
# is NOT NULL). lock_timeout bounds its wait; a busy table is retried at the
# next start. Until the swap, upserts still go in, since the store's write
# names no key (app/rag/store.py), except one whose id another tenant or
# namespace holds: the old key would let it only overwrite, so it is refused
# (DocumentIdTaken, a 503 that asks for a retry). A gateway of the release
# before this one upserts with ON CONFLICT (id), which needs the old key: once
# the key moves, its RAG writes reach memory only, so upgrade every instance
# together, or stop the old ones first.
RAG_KEY_COLUMNS = ("tenant_id", "namespace", "id")
_RAG_KEY_INDEX = "rag_documents_tenant_namespace_id_key"
_RAG_KEY = OnlineIndex("rag_documents(tenant_id, namespace, id)", unique=True)

RAG_SCHEMA_SQL = _when_missing("""
SELECT pg_advisory_xact_lock(7349001);
SET LOCAL lock_timeout = '5s';
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS rag_documents (
    id VARCHAR(128) NOT NULL,
    tenant_id VARCHAR(128) NOT NULL,
    namespace VARCHAR(256) NOT NULL DEFAULT '',
    content TEXT NOT NULL,
    embedding vector(1536),
    metadata JSONB DEFAULT '{}',
    created_at TIMESTAMPTZ DEFAULT NOW(),
    PRIMARY KEY (tenant_id, namespace, id)
);
CREATE INDEX IF NOT EXISTS idx_rag_documents_tenant_namespace ON rag_documents(tenant_id, namespace);
""")

_RAG_PRIMARY_KEY_SQL = """
SELECT c.conname, array_agg(a.attname::text ORDER BY k.position) AS columns
FROM pg_constraint c
CROSS JOIN LATERAL unnest(c.conkey) WITH ORDINALITY AS k(attnum, position)
JOIN pg_attribute a ON a.attrelid = c.conrelid AND a.attnum = k.attnum
WHERE c.conrelid = 'rag_documents'::regclass AND c.contype = 'p'
GROUP BY c.conname
"""

# Whether a migration step is in place: "ok", "pending" (not run yet) or "failed: <why>".
MigrationState = dict[str, str]

_INT4_MAX = 2**31 - 1
_USAGE_ID_SQL = """
SELECT format_type(a.atttypid, a.atttypmod) AS type,
       (SELECT last_value FROM usage_log_id_seq) AS last_id
FROM pg_attribute a
WHERE a.attrelid = 'usage_log'::regclass AND a.attname = 'id' AND NOT a.attisdropped
"""



def _identifier(name: str) -> str:
    """`name` quoted as an SQL identifier."""
    return '"' + name.replace('"', '""') + '"'


def loggable_dsn(dsn: str) -> str:
    """Where `dsn` points, fit for a log line: its scheme, host(s), port and database, nothing else.

    postgresql://user:secret@db:5432/app?sslpassword=x -> postgresql://db:5432/app. A credential
    can sit in the user part or in the query string (asyncpg reads ?password= and ?sslpassword=
    there too), so neither is kept.
    """
    parts = urlsplit(dsn)
    if not parts.scheme:
        return "(a DSN that is not a URL)"
    hosts = parts.netloc.rpartition("@")[2]  # rpartition: a password may hold an unescaped "@"
    return urlunsplit((parts.scheme, hosts, parts.path, "", ""))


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
        """Open the pool and nothing else. A failure starts the reconnect backoff.

        So does a connect cancelled part way: a caller's deadline (the usage
        insert's, MON-03) cut a connect that hangs (a host that drops packets).
        Without the backoff each next request would wait out its whole
        deadline on a fresh connect.
        """
        dsn = dsn or settings.postgres_dsn
        try:
            pool = await asyncpg.create_pool(
                dsn=dsn,
                min_size=min_size,
                max_size=max_size,
                command_timeout=30,
            )
        except BaseException:
            self._next_attempt_at = time.monotonic() + self.reconnect_backoff_s
            raise
        self._pool = pool
        self._next_attempt_at = 0.0
        logger.info("Postgres connected: %s", loggable_dsn(dsn))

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
            await self._warn_if_usage_id_is_32_bit(conn)

    @staticmethod
    async def _warn_if_usage_id_is_32_bit(conn) -> None:
        """Say so at every start while usage_log, made by an earlier release, still has a 32-bit id.

        The startup migration never rewrites a table (see the top of this
        module), and changing the id's type does: on a large table it holds
        an exclusive lock for minutes. So it is left to the operator, in a
        quiet hour; until then each start logs how many ids are left.
        """
        try:
            found = await conn.fetchrow(_USAGE_ID_SQL)
            if found is None or found["type"] != "integer":
                return
            left = _INT4_MAX - (found["last_id"] or 0)
        except Exception as e:  # a sequence named otherwise: nothing to say, and nothing to fail
            logger.debug("Could not read usage_log's id type: %s", e)
            return
        logger.warning("usage_log.id is a 32-bit integer: %d ids are left, and once they run out every usage "
                       "row is refused. Convert it when the table can be locked for a rewrite: ALTER TABLE "
                       "usage_log ALTER COLUMN id TYPE BIGINT; ALTER SEQUENCE usage_log_id_seq AS BIGINT;", left)

    async def wait_for_background(self) -> None:
        """Until the background index build (or late migration) is over. For shutdown and tests."""
        if self._background is not None:
            await asyncio.gather(self._background, return_exceptions=True)

    def _run_in_background(self, work) -> None:
        if self._background is not None and not self._background.done():
            work.close()  # one at a time; the next start retries what this one skips
            return
        self._background = start_outside_request(work)  # get_pool() can start it from a request's path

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
                    failures = await self._run_background_steps(conn)
                finally:
                    await conn.execute("SELECT pg_advisory_unlock($1)", _INDEX_LOCK)
        except Exception as e:
            logger.warning("Postgres index build failed, retried at the next start (%s: %s)", type(e).__name__, e)
            failures = [e]
        self.migration["indexes"] = f"failed: {type(failures[0]).__name__}" if failures else "ok"

    async def _run_background_steps(self, conn) -> list[Exception]:
        """Each background step on its own, so one that fails (a busy table) holds none of the others back.

        The RAG re-key first: it closes a hole between tenants, and its table
        is small next to usage_log. Returns the failures, each logged.
        """
        steps = [(f"index {name}", functools.partial(self._build_index, conn, name, index))
                 for name, index in ONLINE_INDEXES.items()]
        if self.migration["rag"] == "ok":
            steps.insert(0, ("the RAG documents' key", functools.partial(self._move_rag_key, conn)))
        failures = []
        for what, step in steps:
            try:
                await step()
            except Exception as e:
                logger.warning("Postgres migration step %s failed, retried at the next start (%s: %s)",
                               what, type(e).__name__, e)
                failures.append(e)
        return failures

    @staticmethod
    async def _build_index(conn, name: str, index: OnlineIndex) -> None:
        valid = await conn.fetchval(
            "SELECT i.indisvalid FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid "
            "WHERE c.relname = $1 AND c.relnamespace = current_schema()::regnamespace", name)
        if valid:
            return
        drop = f"DROP INDEX CONCURRENTLY IF EXISTS {name}"
        if valid is False:  # a concurrent build that failed half-way leaves an invalid index: rebuild it
            await conn.execute(drop, timeout=_INDEX_BUILD_TIMEOUT_S)
        try:
            await conn.execute(index.create_sql(name), timeout=_INDEX_BUILD_TIMEOUT_S)
        except asyncpg.UniqueViolationError:
            if index.remove_duplicates_sql is None:
                raise
            await conn.execute(drop, timeout=_INDEX_BUILD_TIMEOUT_S)  # the failed build left it invalid
            removed = await conn.execute(index.remove_duplicates_sql, timeout=_INDEX_BUILD_TIMEOUT_S)
            logger.warning("Removed rows written twice before %s existed (%s); building it again", name, removed)
            await conn.execute(index.create_sql(name), timeout=_INDEX_BUILD_TIMEOUT_S)

    async def _move_rag_key(self, conn) -> None:
        """Key an earlier rag_documents on RAG_KEY_COLUMNS, holding its exclusive lock only for the swap."""
        current = await conn.fetchrow(_RAG_PRIMARY_KEY_SQL)
        if current is not None and tuple(current["columns"]) == RAG_KEY_COLUMNS:
            return
        await self._build_index(conn, _RAG_KEY_INDEX, _RAG_KEY)
        drop_old = f"DROP CONSTRAINT {_identifier(current['conname'])}, " if current is not None else ""
        async with conn.transaction():
            await conn.execute("SET LOCAL lock_timeout = '5s'")
            await conn.execute(f"ALTER TABLE rag_documents {drop_old}"
                               f"ADD CONSTRAINT rag_documents_pkey PRIMARY KEY USING INDEX {_RAG_KEY_INDEX}")
        logger.info("rag_documents is now keyed by (tenant_id, namespace, id)")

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
