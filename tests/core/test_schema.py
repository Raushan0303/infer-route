"""The schema script: safe to run on every start against tables that already hold rows."""
import hashlib
import inspect
import re

from app.core import database
from app.core.config import Settings
from app.core.database import Database, MIGRATION_LOCK, MIGRATIONS, ONLINE_INDEXES, RAG_SCHEMA_SQL, loggable_dsn
from app.gateway.usage_writer import _USAGE_INSERT

# Changed on purpose: the schema is numbered migrations now (package 13). The
# ones every Postgres gets, and the pgvector ones.
SCHEMA_SQL = "\n".join(m.script() for m in MIGRATIONS if not m.needs_pgvector)
RAG_MIGRATIONS_SQL = "\n".join(m.script() for m in MIGRATIONS if m.needs_pgvector)

NEW_USAGE_COLUMNS = ("request_id", "key_id", "requested_model", "cache_read_tokens", "cache_write_tokens",
                     "finish_reason", "metadata", "cost_usd_exact", "sanitized", "row_id", "cost_status",
                     # The bill of record (package 11).
                     "purpose", "part", "cache_write_1h_tokens", "unit_prices", "price_version", "region",
                     "billing_period", "belongs_to_period",
                     "charged_usd")  # what the caps were charged (MONEY-N4)
NEW_FEEDBACK_COLUMNS = ("tenant_id",)


def test_instances_starting_together_migrate_one_at_a_time():
    # Each migration's transaction takes it first (tests/core/test_database_backoff.py), and every
    # earlier release's startup took the same lock, so an older instance starting with it waits too.
    assert MIGRATION_LOCK == 7349001


def test_migrations_are_numbered_in_order_and_only_add():
    assert [m.version for m in MIGRATIONS] == list(range(1, len(MIGRATIONS) + 1))
    assert len({m.name for m in MIGRATIONS}) == len(MIGRATIONS)
    # Expand and contract: what the release before reads is never dropped or renamed in the release that adds.
    for migration in MIGRATIONS:
        script = migration.script().upper()
        assert "DROP " not in script.replace("DROP INDEX CONCURRENTLY", "") and " RENAME " not in script, migration.name


# Each released migration's script, by its SHA-256. A database that recorded a
# version never runs it again, so an edit to a released migration reaches new
# databases only: package 18's ALTERs, merged into migration 1 rather than
# as migration 6, would have left api_keys.mcp_tools missing on every existing
# database, while schema_is_current() said true. A change to the schema is a new migration,
# appended to MIGRATIONS. A hash here changes only before its migration's
# first release.
RELEASED_MIGRATIONS = {
    1: "4521c12ed6c9b237d864ae6b71ff5137eaac24061b47184d4435e639426df448",
    2: "d2e55046eb7081dde5cbfb1992e9a4d13ccbb4fad2c9d894cd0db2a292a5aa75",
    3: "3155af89e9d2cf9241d8a7aa4017abd788baaf38ba38302d3f14bf3acdf47f5a",
    4: "c1bc1a83500e2ed6e61ab4e8955b60ea5f19a7704d379ce63d87b7cba55a39b1",
    5: "57ba97e9140583697c59780c4e4a17519c0248d7321073a4db09b5628e3b26e3",
    6: "389620fab8b22acec565cd1525bbed4dd8cc8f510194c97d723d57e14463caba",
    7: "68989a6db0de9d487a4dfec566571d5b0088be82bf2509901c89e5ab6c3bd355",
    8: "df14313fa7b6e25f7d613afd721c51a4003a74775eea52186a94f8e4bf3479bb",
}


def test_a_released_migration_is_never_edited(monkeypatch):
    # Migration 5's script names the configured embedding model: hashed with the default one.
    monkeypatch.setattr(database.settings, "rag_embedding_model",
                        Settings.model_fields["rag_embedding_model"].default)
    scripts = {m.version: m.script() for m in MIGRATIONS}
    for version, released in RELEASED_MIGRATIONS.items():
        assert hashlib.sha256(scripts[version].encode()).hexdigest() == released, (
            f"migration {version} was released and must not change: add a new migration instead")


def test_new_usage_columns_are_added_in_place():
    for column in NEW_USAGE_COLUMNS:
        assert re.search(rf"ALTER TABLE usage_log ADD COLUMN IF NOT EXISTS {column} ", SCHEMA_SQL), column
    # NOT NULL columns carry a constant default, so adding them never rewrites the table.
    for line in SCHEMA_SQL.splitlines():
        if "ADD COLUMN" in line and "NOT NULL" in line:
            assert "DEFAULT" in line, line


def test_new_feedback_columns_are_added_in_place():
    for column in NEW_FEEDBACK_COLUMNS:
        assert re.search(rf"ALTER TABLE feedback ADD COLUMN IF NOT EXISTS {column} ", SCHEMA_SQL), column


def test_every_inserted_column_exists_and_every_value_has_a_placeholder():
    columns = re.search(r"\((.*?)\)\s*VALUES", _USAGE_INSERT, re.S).group(1)
    names = [c.strip() for c in columns.split(",")]
    placeholders = re.findall(r"\$(\d+)", _USAGE_INSERT.split("VALUES")[1])
    assert [int(p) for p in placeholders] == list(range(1, len(names) + 1))
    create = SCHEMA_SQL[SCHEMA_SQL.index("CREATE TABLE IF NOT EXISTS usage_log"):]
    create = create[:create.index(");")]
    for name in names:
        assert re.search(rf"\b{name}\b", create) or f"ADD COLUMN IF NOT EXISTS {name} " in SCHEMA_SQL, name


def test_the_key_tables_hold_hashes():
    assert "CREATE TABLE IF NOT EXISTS api_keys" in SCHEMA_SQL and "key_hash CHAR(64) NOT NULL UNIQUE" in SCHEMA_SQL
    assert "CREATE TABLE IF NOT EXISTS tenant_limits" in SCHEMA_SQL
    assert ONLINE_INDEXES["idx_usage_log_tenant_created"].target == "usage_log(tenant_id, created_at)"


def test_the_startup_schema_never_rewrites_a_table():
    # Changed on purpose: it used to widen cost_usd with ALTER COLUMN ... TYPE,
    # a rewrite of all of usage_log under an exclusive lock that, on a large
    # table, outlasted the command timeout and rolled every start back.
    assert "ALTER COLUMN" not in SCHEMA_SQL and " TYPE " not in SCHEMA_SQL
    assert "ADD COLUMN IF NOT EXISTS cost_usd_exact NUMERIC(20, 10);" in SCHEMA_SQL
    # Each migration's transaction sets it (Database._apply), before its script.
    assert "SET LOCAL lock_timeout" in inspect.getsource(Database._apply)


def test_a_start_with_nothing_to_add_asks_for_no_lock_on_a_table():
    # ALTER TABLE and CREATE INDEX lock their table before they look for what
    # they add, so each runs only once the catalog says it is missing.
    statements = [line for script in (SCHEMA_SQL, RAG_MIGRATIONS_SQL) for line in script.splitlines()
                  if ("ADD COLUMN" in line or "INDEX IF NOT EXISTS" in line) and not line.startswith("--")]
    # 9 indexes (the audit log's is the ninth), api_keys' expires_at and scopes, the MCP grant beside
    # api_keys' and tenant_limits' limits, the plan's semantic cache and storage limit, tenant_storage's
    # deletions, and rag_documents' embedding_model.
    assert len(statements) == len(NEW_USAGE_COLUMNS) + len(NEW_FEEDBACK_COLUMNS) + 9 + 6 + 2
    for line in statements:
        assert line.startswith("DO $$ BEGIN IF ") and line.endswith(" END IF; END $$;"), line
        assert ("NOT EXISTS (SELECT FROM pg_attribute" in line) != ("to_regclass(" in line), line


def test_indexes_on_tables_that_may_be_large_are_not_built_in_the_startup_transaction():
    for name in ONLINE_INDEXES:
        assert name not in SCHEMA_SQL  # built CONCURRENTLY, later, one at a time


def test_pgvector_is_not_needed_for_the_tables_the_gateway_writes():
    assert "vector" not in SCHEMA_SQL.lower().replace("pgvector", "")
    assert "CREATE EXTENSION IF NOT EXISTS vector;" in RAG_SCHEMA_SQL


def test_the_dsn_brings_no_credential_into_a_log_line():
    # Changed on purpose: the user name is left out too, with the whole user part.
    assert loggable_dsn("postgresql://app:s3cr3t@db:5432/inferroute") == "postgresql://db:5432/inferroute"
    assert loggable_dsn("postgresql://db/inferroute") == "postgresql://db/inferroute"
    # asyncpg reads a password from the query string as well.
    assert loggable_dsn("postgresql://app@db:5432/inferroute?password=s3cr3t&sslpassword=k3y") == \
        "postgresql://db:5432/inferroute"
    assert loggable_dsn("postgresql://app:p@ss@db1:5432,db2:5433/inferroute") == \
        "postgresql://db1:5432,db2:5433/inferroute"
    assert "s3cr3t" not in loggable_dsn("host=db password=s3cr3t")
