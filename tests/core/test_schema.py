"""The schema script: safe to run on every start against tables that already hold rows."""
import re

from app.core.database import ONLINE_INDEXES, RAG_SCHEMA_SQL, SCHEMA_SQL, loggable_dsn
from app.gateway.routes import _USAGE_INSERT

NEW_USAGE_COLUMNS = ("request_id", "key_id", "requested_model", "cache_read_tokens", "cache_write_tokens",
                     "finish_reason", "metadata", "cost_usd_exact", "sanitized", "row_id", "cost_status",
                     # The bill of record (package 11).
                     "purpose", "part", "cache_write_1h_tokens", "unit_prices", "price_version", "region",
                     "billing_period", "belongs_to_period")
NEW_FEEDBACK_COLUMNS = ("tenant_id",)


def test_instances_starting_together_migrate_one_at_a_time():
    code = [line for line in SCHEMA_SQL.splitlines() if line.strip() and not line.strip().startswith("--")]
    assert code[0] == "SELECT pg_advisory_xact_lock(7349001);"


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
    assert "SET LOCAL lock_timeout" in SCHEMA_SQL


def test_a_start_with_nothing_to_add_asks_for_no_lock_on_a_table():
    # ALTER TABLE and CREATE INDEX lock their table before they look for what
    # they add, so each runs only once the catalog says it is missing.
    statements = [line for script in (SCHEMA_SQL, RAG_SCHEMA_SQL) for line in script.splitlines()
                  if ("ADD COLUMN" in line or "INDEX IF NOT EXISTS" in line) and not line.startswith("--")]
    # 9 indexes (the audit log's is the ninth) and api_keys' expires_at and scopes.
    assert len(statements) == len(NEW_USAGE_COLUMNS) + len(NEW_FEEDBACK_COLUMNS) + 9 + 2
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
