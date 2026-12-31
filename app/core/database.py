import asyncio
import functools
import logging
import os
import re
import socket
import time
from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import urlsplit, urlunsplit

import asyncpg
from app.core.config import settings
from app.core.open_files import out_of_files
from app.observability.log_words import told
from app.observability.logs import start_outside_request

logger = logging.getLogger("inferroute")

# The longest a tenant-data write (a RAG upsert, feedback, a routing config)
# waits for a pooled connection. asyncpg's default is to wait for ever, so a
# busy pool held a write past any bound; past this the write takes its
# Postgres-unavailable path. Its request's deadline
# (app/gateway/write_deadline.py) bounds the whole write in any case.
POOL_ACQUIRE_TIMEOUT_S = 5.0

# What a reader catches when a migration has not run yet. Re-exported so the
# stores that only catch these need not import asyncpg, which ships no types.
UndefinedTableError = asyncpg.UndefinedTableError
UndefinedColumnError = asyncpg.UndefinedColumnError
# What a wait for a lock that outlasted its lock_timeout raises (app/core/tenant_storage.py).
LockNotAvailableError = asyncpg.LockNotAvailableError
# What a value that Postgres cannot keep raises, SQLSTATE class 22: it says so again however often it is sent.
DataError = asyncpg.DataError
# What a statement that outlasted its statement_timeout raises (app/budget/rebuild.py).
QueryCanceledError = asyncpg.QueryCanceledError


# The schema is a list of numbered migrations (MIGRATIONS), each applied
# once, in order, and recorded in schema_migrations (OP-07). Who applies
# them: the one-off job `python -m app.migrate` (app/migrate.py), and each
# gateway's startup unless INFERROUTE_MIGRATE_ON_START=0; with it off, a
# start that finds the schema behind this build refuses to serve. The admin
# CLI and every other bare pool never migrate. A migration is applied in two
# kinds of step, so that a slow or failing one cannot take the gateway's
# billing record down with it:
#
# 1. Each migration's script, in one transaction with its row in
#    schema_migrations. Only DDL that is instant on a table of any size
#    (CREATE ... IF NOT EXISTS, ADD COLUMN with no default or a constant
#    one). A statement that rewrites a table (ALTER COLUMN ... TYPE) would
#    hold an exclusive lock for as long as the rewrite takes, blocking every
#    insert, and on a large usage_log outlast the 30 s command timeout,
#    rolling the step back on every start. lock_timeout bounds the wait for a
#    busy table's lock. A start that finds every version recorded runs no
#    script at all, so it waits for no lock.
# 2. ONLINE_INDEXES: indexes added to tables that may already be large,
#    built in the background after the scripts with CREATE INDEX
#    CONCURRENTLY (no write lock), one statement at a time outside any
#    transaction. A failure is logged and retried at the next start; each
#    index on its own, so one busy table holds no other step back.
#
# The RAG migrations need pgvector. A Postgres without it skips them (and
# they are tried again at the next run); everything else keeps working. A
# RAG table made by an earlier release is re-keyed in step 2's background
# work (see RAG_KEY_COLUMNS).
#
# The rule that lets a release roll out one instance at a time (expand, then
# contract): a migration only adds (a table, a nullable column or one with a
# constant default, an index), so the release before it runs on the new
# schema unchanged. A column or table is dropped, renamed or narrowed only in
# a later release than the one that stopped using it.
# tests/core/check_previous_release.py runs the previous release against
# this schema (CI's previous-release job).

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


# Migration 1: the tables the release before versioned migrations made.
CORE_SCHEMA_SQL = _when_missing("""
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
""")

# Migration 2: the bill of record (package 11, MON-05).
BILL_OF_RECORD_SQL = _when_missing("""
-- Everything an invoice needs is on the row, and a billing period can be closed.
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

# Migration 3: the MCP servers the operator registered (POST /v1/mcp/servers/register,
# /v1/mcp/tools/{tool}/register): each instance loads them at start, so a
# restart forgets none (app/mcp/registry.py). An endpoint may name an
# internal host and carry its credentials: only the admin reads it back.
MCP_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS mcp_replicas (
    tool_name TEXT NOT NULL,
    replica_id TEXT NOT NULL,
    endpoint TEXT NOT NULL,
    registered_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (tool_name, replica_id)
);
"""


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
    # A tenant's feedback is counted (app/evals/feedback.py), and deleted with the tenant.
    "idx_feedback_tenant_id": OnlineIndex("feedback(tenant_id)"),
}
_INDEX_LOCK = 7349002  # a session advisory lock: one instance builds indexes at a time
_INDEX_BUILD_TIMEOUT_S = 6 * 3600  # a concurrent build of a large table's index takes minutes, not 30 s
_INDEX_LOCK_POLL_S = 1.0  # how often an instance asks for the index lock another instance holds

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

# Migration 4 (needs pgvector).
RAG_SCHEMA_SQL = _when_missing("""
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



def rag_embedding_model_sql() -> str:
    """Migration 5 (needs pgvector): the model each RAG document's vector was made with (X-RAG-EMBED-MODEL).

    Two models' vectors cannot be compared, even of one size (ada-002 and
    text-embedding-3-small both make 1,536 numbers), and nothing said which
    model made a row. Its default is the model configured when the column
    is added, a constant, so the column is instant on a table of any size:
    the documents already stored read as made with it, and so does each row
    the release before this one writes during a rolling deploy.
    """
    model = settings.rag_embedding_model  # its pattern (app/core/config.py) admits no quote
    return _when_missing(f"ALTER TABLE rag_documents ADD COLUMN IF NOT EXISTS embedding_model VARCHAR(128) "
                         f"DEFAULT '{model}';")


# Package 18's columns, a migration of their own: migration 1 is never run again on a database that has it.
MCP_GRANTS_SQL = _when_missing("""
-- The MCP tools a plan grants and a key narrows them to (app/mcp/grants.py),
-- beside "limits", not in it: a version that predates them refuses a limit
-- it does not know, and ignores a column. NULL = not set.
ALTER TABLE tenant_limits ADD COLUMN IF NOT EXISTS mcp_tools TEXT[];
ALTER TABLE api_keys ADD COLUMN IF NOT EXISTS mcp_tools TEXT[];
""")


# Migration 7: what each call was charged to the budget ledger (MONEY-N4).
CHARGED_USD_SQL = _when_missing("""
-- Not the cost where a capped tenant's cost was unknown or estimated: the
-- ledger was charged the attempt's bound or the whole hold, and a ledger
-- Redis lost is rebuilt from this. NULL (every row from before): the cost.
ALTER TABLE usage_log ADD COLUMN IF NOT EXISTS charged_usd NUMERIC(20, 10);
""")


# Migration 8: whether a plan turns the semantic cache on (PERF-04).
PLAN_SEMANTIC_CACHE_SQL = _when_missing("""
-- Beside "limits", for the same reason as mcp_tools: a version that predates
-- it refuses a limit it does not know, and ignores a column. NULL = off.
ALTER TABLE tenant_limits ADD COLUMN IF NOT EXISTS semantic_cache BOOLEAN;
""")


# Migration 9: what each tenant has stored, and a plan's limit on its documents (SEC-T1).
TENANT_STORAGE_SQL = _when_missing("""
-- Beside "limits", as the two before it. NULL = the gateway's default.
ALTER TABLE tenant_limits ADD COLUMN IF NOT EXISTS rag_storage_bytes BIGINT;
-- A row per tenant and store ('rag', 'feedback'), made at its first write
-- (app/core/tenant_storage.py). bytes: what it holds, NULL until counted.
-- written: what it has written lately, as of written_at.
CREATE TABLE IF NOT EXISTS tenant_storage (
    tenant_id VARCHAR(128) NOT NULL,
    store VARCHAR(16) NOT NULL,
    bytes BIGINT,
    counted_at TIMESTAMPTZ,
    written BIGINT NOT NULL DEFAULT 0,
    written_at TIMESTAMPTZ,
    PRIMARY KEY (tenant_id, store)
);
""")


# Migration 10: when a tenant last deleted documents, for the instances that have one in memory only.
TENANT_DELETIONS_SQL = _when_missing("""
-- {"namespace": seconds since 1970, by this server's clock} (app/core/tenant_storage.py note_deletion).
ALTER TABLE tenant_storage ADD COLUMN IF NOT EXISTS deletions JSONB;
""")


@dataclass(frozen=True)
class Migration:
    version: int
    name: str
    sql: str | Callable[[], str]  # a script, or what builds it when the migration is applied
    needs_pgvector: bool = False  # skipped, and tried again at the next run, by a Postgres without it

    def script(self) -> str:
        return self.sql if isinstance(self.sql, str) else self.sql()


# Append only: a version, once released, is never changed or reused.
MIGRATIONS: tuple[Migration, ...] = (
    Migration(1, "core tables", CORE_SCHEMA_SQL),
    Migration(2, "bill of record", BILL_OF_RECORD_SQL),
    Migration(3, "MCP registrations", MCP_SCHEMA_SQL),
    Migration(4, "RAG documents", RAG_SCHEMA_SQL, needs_pgvector=True),
    Migration(5, "RAG embedding model", rag_embedding_model_sql, needs_pgvector=True),
    Migration(6, "MCP grants", MCP_GRANTS_SQL),
    Migration(7, "charged amount", CHARGED_USD_SQL),
    Migration(8, "plan semantic cache", PLAN_SEMANTIC_CACHE_SQL),
    Migration(9, "tenant storage", TENANT_STORAGE_SQL),
    Migration(10, "tenant deletions", TENANT_DELETIONS_SQL),
)

# Each migration's transaction takes this lock first: instances starting
# together would race on CREATE TABLE IF NOT EXISTS. Every earlier release's
# startup migration took it too, so an older instance starting during a
# rolling deploy waits for it as well.
MIGRATION_LOCK = 7349001
_VERSIONS_TABLE_SQL = """CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    name VARCHAR(128) NOT NULL,
    applied_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    applied_by VARCHAR(256) NOT NULL
)"""
# How long schema_status() waits for Postgres: a readiness probe must answer quickly.
SCHEMA_CHECK_TIMEOUT_S = 2.0


class SchemaBehind(RuntimeError):
    """INFERROUTE_MIGRATE_ON_START is off and Postgres lacks a migration this build needs."""


@dataclass(frozen=True)
class SchemaStatus:
    """What this build needs of the schema, against what schema_migrations records."""

    missing: tuple[str, ...] = ()  # migrations this build needs and Postgres lacks ("2 bill of record")
    rag_missing: tuple[str, ...] = ()  # the pgvector ones: without them RAG keeps its documents in memory only
    # Versions a later release applied. This build runs on them: a migration only adds (expand, then contract).
    newer: tuple[int, ...] = ()
    error: str | None = None  # the versions could not be read (Postgres away): not known to be current

    @property
    def current(self) -> bool:
        return self.error is None and not self.missing


def _status_of(applied: set[int]) -> SchemaStatus:
    def named(migrations) -> tuple[str, ...]:
        return tuple(f"{m.version} {m.name}" for m in migrations if m.version not in applied)
    return SchemaStatus(missing=named(m for m in MIGRATIONS if not m.needs_pgvector),
                        rag_missing=named(m for m in MIGRATIONS if m.needs_pgvector),
                        newer=tuple(sorted(applied - {m.version for m in MIGRATIONS})))


async def _applied_versions(conn) -> set[int]:
    """The versions schema_migrations records; none before the first versioned migration made it."""
    try:
        rows = await conn.fetch("SELECT version FROM schema_migrations")
    except asyncpg.UndefinedTableError:
        return set()
    return {row["version"] for row in rows}


async def schema_status(database: "Database | None" = None, *,
                        timeout_s: float = SCHEMA_CHECK_TIMEOUT_S) -> SchemaStatus:
    """Whether Postgres has every migration this build needs: one read, bounded, never a migration.

    For `python -m app.migrate` (readiness asks refuse_schema_behind(), app/gateway/readiness.py):
    an instance whose schema is behind, or whose Postgres cannot be asked,
    is not current.
    """
    database = database or db
    try:
        async with asyncio.timeout(timeout_s):
            return await _status_in(await database.get_pool())
    except Exception as e:
        return SchemaStatus(error=f"{type(e).__name__}: {told(e)}".removesuffix(": "))


async def _status_in(pool: asyncpg.Pool) -> SchemaStatus:
    async with pool.acquire() as conn:
        return _status_of(await _applied_versions(conn))


async def refuse_schema_behind(conn: asyncpg.Connection) -> None:
    """Raise SchemaBehind when the database `conn` is connected to lacks a migration this build needs."""
    status = _status_of(await _applied_versions(conn))
    if not status.current:
        raise SchemaBehind("Postgres lacks migrations " + ", ".join(status.missing))


async def schema_is_current(database: "Database | None" = None) -> bool:
    """True when Postgres answers and has every migration this build needs (schema_status)."""
    return (await schema_status(database)).current


def _applied_by(source: str) -> str:
    return f"{source} on {socket.gethostname()} (pid {os.getpid()})"[:256]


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

    def __init__(self, reconnect_backoff_s: float = 30.0, *, migrated_by: str = "gateway startup"):
        self._pool: asyncpg.Pool | None = None
        self._lock: asyncio.Lock | None = None
        self._next_attempt_at = 0.0
        self.reconnect_backoff_s = reconnect_backoff_s
        self.migration: MigrationState = {"schema": "pending", "indexes": "pending", "rag": "pending"}
        self._background: asyncio.Task | None = None  # the index build, or a migration after a late connect
        # Only init() with migrations on sets this. A bare pool (the admin CLI's)
        # never migrates: it took the index lock and cut its own build off at exit.
        self._migrates = False
        # Only init() with migrations off sets this: then a reconnect checks the
        # schema before it serves on it (_open_checked).
        self._checks_schema = False
        self._migrated_by = migrated_by  # recorded in schema_migrations.applied_by

    async def init(self, dsn: str = None, min_size: int = 2, max_size: int | None = None, *, migrate: bool | None = None):
        """Connect, and migrate (`migrate`, default INFERROUTE_MIGRATE_ON_START): the startup path.

        Raises when Postgres cannot be reached, or when a migration fails;
        the pool then stays open (the tables may well be in place from an
        earlier start) and the migration is retried in the background. With
        migrations off, raises SchemaBehind when Postgres lacks one this
        build needs, and changes nothing.
        """
        self._migrates = settings.migrate_on_start if migrate is None else migrate
        self._checks_schema = not self._migrates
        await self.connect(dsn, min_size, max_size)
        if not self._migrates:
            await self._refuse_a_schema_behind()
            return
        try:
            await self.migrate()
        except Exception:
            self._run_in_background(self._migrate_late(delay_s=self.reconnect_backoff_s))
            raise

    async def _refuse_a_schema_behind(self) -> None:
        """With migrations off: record the schema's state, and raise SchemaBehind when this build cannot run on it."""
        status = await schema_status(self)
        if status.error is not None:
            raise SchemaBehind(f"the schema's version could not be read ({status.error})")
        if status.missing:
            self.migration["schema"] = "behind: " + ", ".join(status.missing)
            raise SchemaBehind(
                f"Postgres lacks migrations this build needs ({', '.join(status.missing)}), and "
                "INFERROUTE_MIGRATE_ON_START is off: run `python -m app.migrate` with this build first")
        self.migration["schema"] = "ok"
        self.migration["rag"] = "ok" if not status.rag_missing else "behind: " + ", ".join(status.rag_missing)
        self.migration["indexes"] = await self._index_state(self._pool)
        if status.rag_missing:
            logger.warning("Postgres lacks the RAG migrations (%s): RAG keeps its documents in this process's "
                           "memory only until `python -m app.migrate` applies them", ", ".join(status.rag_missing))

    async def _index_state(self, pool: asyncpg.Pool | None) -> str:
        """"ok" when every online index is built and valid, else which are not (read only, never built here)."""
        if pool is None:  # init sets the pool before it asks
            return "unknown: no pool"
        async with pool.acquire() as conn:
            valid = {row["relname"] for row in await conn.fetch(
                "SELECT c.relname FROM pg_index i JOIN pg_class c ON c.oid = i.indexrelid "
                "WHERE i.indisvalid AND c.relname = ANY($1::text[])", list(ONLINE_INDEXES))}
        missing = [name for name in ONLINE_INDEXES if name not in valid]
        return "ok" if not missing else "missing: " + ", ".join(missing)

    async def connect(self, dsn: str = None, min_size: int = 2, max_size: int | None = None):
        """Open the pool and nothing else. A failure starts the reconnect backoff.

        So does a connect cancelled part way: a caller's deadline (the usage
        insert's, MON-03) cut a connect that hangs (a host that drops packets).
        Without the backoff each next request would wait out its whole
        deadline on a fresh connect.
        """
        self._pool = await self._open(dsn, min_size, max_size)

    async def _open(self, dsn: str | None = None, min_size: int = 2, max_size: int | None = None) -> asyncpg.Pool:
        dsn = dsn or settings.postgres_dsn
        max_size = max_size or settings.postgres_pool_max_size
        try:
            pool = await asyncpg.create_pool(
                dsn=dsn,
                min_size=min(min_size, max_size),
                max_size=max_size,
                timeout=settings.postgres_connect_timeout_s,
                command_timeout=settings.postgres_command_timeout_s,
            )
        except BaseException as e:
            if not out_of_files(e):  # that costs no wait, and Postgres was not asked
                self._next_attempt_at = time.monotonic() + self.reconnect_backoff_s
            raise
        self._next_attempt_at = 0.0
        logger.info("Postgres connected: %s", loggable_dsn(dsn))
        return pool

    async def _open_checked(self) -> asyncpg.Pool:
        """A reconnect with migrations off: the pool, once its schema has what this build needs.

        Postgres away at start meant init() raised a connection error, not
        SchemaBehind, so the gateway started; the first reconnect then served
        on whatever schema it found, an empty one included, and every usage
        insert and key lookup failed on a missing table. Now a schema behind
        (or one whose version cannot be read) closes the pool and starts the
        backoff, as Postgres being down does: the next reconnect looks again,
        after `python -m app.migrate` has run. The pool is not handed out
        before the check, so no request reaches it meanwhile.
        """
        pool = await self._open()
        try:
            async with asyncio.timeout(SCHEMA_CHECK_TIMEOUT_S):
                status = await _status_in(pool)
                # Read here too, not only in init(): a process that met Postgres late otherwise
                # showed "indexes: pending" on /health for its whole life, valid indexes or not.
                indexes = await self._index_state(pool) if not status.missing else "pending"
        except BaseException as e:
            await self._discard(pool)
            if isinstance(e, Exception):
                raise SchemaBehind(f"the schema's version could not be read ({type(e).__name__}: {e})") from e
            raise
        if status.missing:
            await self._discard(pool)
            self.migration["schema"] = "behind: " + ", ".join(status.missing)
            raise SchemaBehind(f"Postgres lacks migrations this build needs ({', '.join(status.missing)}), and "
                               "INFERROUTE_MIGRATE_ON_START is off: not served on until `python -m app.migrate` "
                               "applies them")
        self.migration["schema"] = "ok"
        self.migration["rag"] = "ok" if not status.rag_missing else "behind: " + ", ".join(status.rag_missing)
        self.migration["indexes"] = indexes
        return pool

    async def _discard(self, pool: asyncpg.Pool) -> None:
        self._next_attempt_at = time.monotonic() + self.reconnect_backoff_s
        pool.terminate()

    async def migrate(self) -> MigrationState:
        """Every migration Postgres lacks now; the index build in the background.

        Raises only when a migration other than a pgvector one fails.
        """
        await self._migrate_tables()
        self._run_in_background(self._build_online_indexes())
        return self.migration

    async def _migrate_tables(self) -> None:
        async with self._pool.acquire() as conn:
            applied = await _applied_versions(conn)  # no lock: a start with nothing to add takes none
            rag_failure = None
            for migration in MIGRATIONS:
                if migration.version in applied or (migration.needs_pgvector and rag_failure):
                    continue
                try:
                    await self._apply(conn, migration)
                except Exception as e:
                    if not migration.needs_pgvector:
                        self.migration["schema"] = f"failed: {type(e).__name__}"
                        raise
                    logger.warning("Postgres migration %d (%s) skipped, the gateway runs without it: %s: %s",
                                   migration.version, migration.name, type(e).__name__, e)
                    rag_failure = f"failed: {type(e).__name__}"
            self.migration["schema"] = "ok"
            self.migration["rag"] = rag_failure or "ok"
            await self._warn_if_usage_id_is_32_bit(conn)

    async def _apply(self, conn, migration: Migration) -> None:
        """One migration and its schema_migrations row, in one transaction: both or neither."""
        async with conn.transaction():
            await conn.execute(f"SELECT pg_advisory_xact_lock({MIGRATION_LOCK})")
            # A table another session holds locked fails the migration after 5 s
            # (retried later) instead of queueing every query behind it.
            await conn.execute("SET LOCAL lock_timeout = '5s'")
            await conn.execute(_VERSIONS_TABLE_SQL)
            if await conn.fetchval("SELECT 1 FROM schema_migrations WHERE version = $1", migration.version):
                return  # another instance applied it while this one waited for the lock
            await conn.execute(migration.script())
            await conn.execute("INSERT INTO schema_migrations (version, name, applied_by) VALUES ($1, $2, $3)",
                               migration.version, migration.name, _applied_by(self._migrated_by))
        logger.info("Postgres migration %d (%s) applied", migration.version, migration.name)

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
            left = _INT4_MAX - found["last_id"]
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

    async def _build_online_indexes(self) -> None:
        try:
            async with self._pool.acquire() as conn:
                if not await conn.fetchval("SELECT pg_try_advisory_lock($1)", _INDEX_LOCK):
                    # Another instance builds them now. This used to say "ok" and
                    # never look again, though that build could fail or be cut off
                    # with its process: so wait for it, then check each index here
                    # (a valid one is passed over at once).
                    self.migration["indexes"] = "building elsewhere"
                    await self._wait_for_index_lock(conn)
                try:
                    failures = await self._run_background_steps(conn)
                finally:
                    await conn.execute("SELECT pg_advisory_unlock($1)", _INDEX_LOCK)
        except Exception as e:
            logger.warning("Postgres index build failed, retried at the next start (%s: %s)", type(e).__name__, e)
            failures = [e]
        self.migration["indexes"] = f"failed: {type(failures[0]).__name__}" if failures else "ok"

    @staticmethod
    async def _wait_for_index_lock(conn) -> None:
        """Take the index lock once the instance building now lets it go, asking again every second.

        Not pg_advisory_lock: a statement waiting for it holds a snapshot, and
        CREATE INDEX CONCURRENTLY waits for every snapshot to end, so the
        builder and its waiters deadlocked (Postgres then failed the build).
        """
        async with asyncio.timeout(_INDEX_BUILD_TIMEOUT_S):
            # Polled: another process holds the lock, and nothing in this one can signal its release.
            while not await conn.fetchval("SELECT pg_try_advisory_lock($1)", _INDEX_LOCK):  # noqa: ASYNC110
                await asyncio.sleep(_INDEX_LOCK_POLL_S)

    async def _run_background_steps(self, conn) -> list[Exception]:
        """Each background step on its own, so one that fails (a busy table) holds none of the others back.

        The RAG re-key first: it closes a hole between tenants, and its table
        is small next to usage_log. Returns the failures, each logged.
        """
        steps = [(f"index {name}", functools.partial(self._build_index, conn, name, index))
                 for name, index in ONLINE_INDEXES.items()]
        # Whenever the table is there, even when a later RAG migration was held off.
        if await conn.fetchval("SELECT to_regclass('rag_documents') IS NOT NULL"):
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
            if self._checks_schema and self.migration["schema"] != "ok":
                self._pool = await self._open_checked()
            else:
                await self.connect()
            if self._migrates and self.migration["schema"] != "ok":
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
