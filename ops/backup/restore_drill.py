"""The restore drill (OP-11): back a gateway database up with pg_dump, restore it into a new one, and compare.

    DRILL_SERVER_DSN=postgresql://user@host:5432/postgres python ops/backup/restore_drill.py [--rows 500]

It creates two databases on the server it is given (inferroute_drill_src_<id>
and inferroute_drill_dst_<id>) and drops both at the end, whatever happens.
Run it against a throwaway server or a staging one, never against the live
database: the drill makes its own data. The password, if any, is read from
the DSN or PGPASSWORD and handed to pg_dump and pg_restore in their
environment, never on their command line (where `ps` would show it), and the
report names databases, never a DSN.

What it proves:
1. The source is built as the gateway builds it (the same migration), and
   filled through the gateway's own code: tenants, plans and keys through
   the key registry, usage rows with the gateway's own INSERT.
2. `pg_dump --format=custom` of it restores with `pg_restore` into an empty
   database on the same server, pgvector's documents included.
3. Afterwards, every table holds as many rows as before, and each tenant's
   usage totals (the query GET /v1/usage runs) are the same to the last
   token and the last 10^-10 dollar.
4. The rollback's carry (OPERATIONS.md, "Upgrade and rollback", step 2):
   usage rows written to the source after the dump are carried into the
   restored copy with ops/backup/carry_usage_rows.py, from a time before the
   backup, so the backup's own rows are offered again too. Afterwards both
   databases hold the same rows and the same totals: each carried row went
   in once.
5. The gateway's migration runs on the restored database as on any start
   (nothing is left half-built), a key issued before the backup still
   authenticates, and a new usage row goes in after the carried ones: the
   id sequence came back with the data and stands past every carried row,
   so the next id does not clash with one.

The report (JSON on stdout) says how long the dump and the restore took and
how big the dump is: the restore time objective for a database this size.
Exit status 0 when every check holds, 1 otherwise.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import unquote, urlsplit, urlunsplit

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import asyncpg  # noqa: E402 - after the path, so the gateway's modules import from this checkout

from app.auth.keys import Limits, utc_now  # noqa: E402
from app.auth.registry import KeyRegistry  # noqa: E402
from app.auth.store import PostgresKeyStore  # noqa: E402
from app.core.database import Database  # noqa: E402
from app.gateway.usage_writer import _USAGE_INSERT  # noqa: E402
from app.gateway.usage import UsageQuery, summarize  # noqa: E402
from app.gateway.usage_row import UsageRow  # noqa: E402
from ops.backup.carry_usage_rows import carry_usage_rows  # noqa: E402

TENANTS = ("drill-acme", "drill-globex", "drill-initech")
MODELS = (("anthropic", "claude-sonnet-5-5"), ("openai", "gpt-4o-mini"), ("vllm", "llama-3-8b"))


@dataclass
class DrillReport:
    source: str
    target: str
    rows_written: int = 0
    dump_bytes: int = 0
    dump_seconds: float = 0.0
    restore_seconds: float = 0.0
    checks: dict[str, bool] = field(default_factory=dict)
    differences: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return bool(self.checks) and all(self.checks.values())


# -- connections -------------------------------------------------------------------


def _on_database(server_dsn: str, name: str) -> str:
    return urlunsplit(urlsplit(server_dsn)._replace(path=f"/{name}"))


def libpq_args(dsn: str) -> tuple[str, dict[str, str]]:
    """The DSN without its password, and the environment that carries the password to a libpq tool."""
    parts = urlsplit(dsn)
    env = dict(os.environ)
    if parts.password is not None:
        env["PGPASSWORD"] = unquote(parts.password)
        host = parts.netloc.rpartition("@")[2]
        user = parts.username or ""
        parts = parts._replace(netloc=f"{user}@{host}" if user else host)
    return urlunsplit(parts), env


async def _admin(server_dsn: str, sql: str) -> None:
    conn = await asyncpg.connect(server_dsn)
    try:
        await conn.execute(sql)
    finally:
        await conn.close()


# -- the source ------------------------------------------------------------------


async def seed(dsn: str, rows: int) -> tuple[str, int]:
    """Migrate `dsn` as the gateway does and fill it. Returns (an API key issued, usage rows written)."""
    db = Database()
    await db.init(dsn=dsn, min_size=1, max_size=2)
    await db.wait_for_background()
    try:
        registry = KeyRegistry(PostgresKeyStore(db))
        api_key = ""
        for index, tenant in enumerate(TENANTS):
            await registry.create_tenant(tenant)
            await registry.set_tenant_limits(tenant, Limits(monthly_usd=50.0 + index, requests_per_minute=600))
            key, _ = await registry.issue(tenant, "drill")
            api_key = api_key or key
        pool = await db.get_pool()
        async with pool.acquire() as conn:
            await write_usage(conn, range(rows))
            if db.migration["rag"] == "ok":
                await conn.execute(
                    "INSERT INTO rag_documents (id, tenant_id, namespace, content, embedding) "
                    "VALUES ('doc-1', $1, 'faq', 'refund policy', $2::vector)",
                    TENANTS[0], "[" + ",".join(["0.5"] * 1536) + "]")
        return api_key, rows
    finally:
        await db.close()


def _month_start() -> datetime:
    return datetime.now(timezone.utc).replace(day=1, hour=0, minute=0, second=0, microsecond=0)


async def write_usage(conn: asyncpg.Connection, numbers: range) -> None:
    """Usage rows numbered `numbers`, with the gateway's own INSERT, made a minute apart from the month's start."""
    for n in numbers:
        provider, model = MODELS[n % len(MODELS)]
        row = UsageRow(tenant_id=TENANTS[n % len(TENANTS)], provider=provider, model=model,
                       input_tokens=1000 + n, output_tokens=200 + n % 7, cost_usd=round(0.0000035 * (n + 1), 10),
                       request_id=f"req_drill_{n}", cache_read_tokens=n % 5, metadata={"campaign": f"c{n % 4}"},
                       cost_status="priced")
        await conn.execute(_USAGE_INSERT, *row.insert_args(), _month_start() + timedelta(minutes=n))


async def write_usage_after_the_backup(dsn: str, first: int, count: int) -> None:
    conn = await asyncpg.connect(dsn)
    try:
        await write_usage(conn, range(first, first + count))
    finally:
        await conn.close()


async def fingerprint(dsn: str) -> dict:
    """Every table's row count, and each tenant's usage totals as GET /v1/usage would report them."""
    conn = await asyncpg.connect(dsn)
    try:
        tables = [r["table_name"] for r in await conn.fetch(
            "SELECT table_name FROM information_schema.tables WHERE table_schema = 'public' "
            "AND table_type = 'BASE TABLE' ORDER BY table_name")]
        counts = {table: await conn.fetchval(f'SELECT count(*) FROM "{table}"') for table in tables}
        today = datetime.now(timezone.utc).date()
        usage = {}
        for tenant in await conn.fetch("SELECT DISTINCT tenant_id FROM usage_log ORDER BY 1"):
            query = UsageQuery(tenant_id=tenant["tenant_id"], start=today.replace(day=1) - timedelta(days=1),
                               end=today + timedelta(days=31), group_by="model")
            sql, args = query.sql()
            totals, groups = summarize(await conn.fetch(sql, *args))
            usage[tenant["tenant_id"]] = {"totals": totals, "groups": groups}
        return {"tables": counts, "usage": usage}
    finally:
        await conn.close()


# -- dump and restore --------------------------------------------------------------


def _tool(name: str, pg_bin: str | None) -> str:
    found = shutil.which(name, path=pg_bin) if pg_bin else shutil.which(name)
    if not found:
        raise FileNotFoundError(f"{name} not found (on PATH, or in --pg-bin / PG_BIN)")
    return found


def dump(dsn: str, path: Path, pg_bin: str | None) -> None:
    target, env = libpq_args(dsn)
    subprocess.run([_tool("pg_dump", pg_bin), "--format=custom", "--no-owner", "--file", str(path), target],
                   env=env, check=True, capture_output=True, text=True)


def restore(dsn: str, path: Path, pg_bin: str | None) -> None:
    target, env = libpq_args(dsn)
    subprocess.run([_tool("pg_restore", pg_bin), "--no-owner", "--exit-on-error", "--dbname", target, str(path)],
                   env=env, check=True, capture_output=True, text=True)


# -- after the restore ---------------------------------------------------------------


async def gateway_starts_on(dsn: str, api_key: str) -> dict[str, bool]:
    """The migration on the restored database, the key issued before the backup, and a new usage row."""
    db = Database()
    await db.init(dsn=dsn, min_size=1, max_size=2)
    await db.wait_for_background()
    try:
        record = await KeyRegistry(PostgresKeyStore(db)).verify(api_key)
        pool = await db.get_pool()
        async with pool.acquire() as conn:
            before = await conn.fetchval("SELECT max(id) FROM usage_log")
            row = UsageRow(tenant_id=TENANTS[0], provider="anthropic", model="claude-sonnet-5-5", input_tokens=1,
                           output_tokens=1, cost_usd=0.000001, request_id="req_drill_after_restore")
            try:
                new_id = await conn.fetchval(_USAGE_INSERT + " RETURNING id", *row.insert_args(), None)
            except asyncpg.UniqueViolationError:  # the id sequence is behind a carried or restored row
                new_id = None
        return {
            "migration_runs_on_the_restored_database": all(v == "ok" for v in db.migration.values()),
            "a_key_issued_before_the_backup_authenticates": record is not None and record.is_active(utc_now()),
            "a_new_usage_row_goes_in_after_the_restored_and_carried_ones": new_id is not None and new_id > (before or 0),
        }
    finally:
        await db.close()


def _differences(before: dict, after: dict) -> list[str]:
    found = []
    for table in sorted(set(before["tables"]) | set(after["tables"])):
        if before["tables"].get(table) != after["tables"].get(table):
            found.append(f"{table}: {before['tables'].get(table)} rows before, {after['tables'].get(table)} after")
    for tenant in sorted(set(before["usage"]) | set(after["usage"])):
        if before["usage"].get(tenant) != after["usage"].get(tenant):
            found.append(f"usage of {tenant}: {before['usage'].get(tenant)} before, {after['usage'].get(tenant)} after")
    return found


async def run_drill(server_dsn: str, *, rows: int = 500, after_backup: int = 25,
                    pg_bin: str | None = None) -> DrillReport:
    drill = uuid.uuid4().hex[:10]
    source_name, target_name = f"inferroute_drill_src_{drill}", f"inferroute_drill_dst_{drill}"
    source, target = _on_database(server_dsn, source_name), _on_database(server_dsn, target_name)
    report = DrillReport(source=source_name, target=target_name)
    created: list[str] = []
    try:
        for name in (source_name, target_name):
            await _admin(server_dsn, f'CREATE DATABASE "{name}"')
            created.append(name)
        api_key, report.rows_written = await seed(source, rows)
        before = await fingerprint(source)
        with tempfile.TemporaryDirectory(prefix="inferroute-drill-") as folder:
            path = Path(folder) / f"{source_name}.dump"
            started = time.monotonic()
            await asyncio.to_thread(dump, source, path, pg_bin)
            report.dump_seconds = round(time.monotonic() - started, 3)
            report.dump_bytes = path.stat().st_size
            # The gateway goes on writing after the backup: these rows are in the source, not the dump.
            await write_usage_after_the_backup(source, rows, after_backup)
            started = time.monotonic()
            await asyncio.to_thread(restore, target, path, pg_bin)
            report.restore_seconds = round(time.monotonic() - started, 3)
        after = await fingerprint(target)
        report.differences = _differences(before, after)
        report.checks["every_table_has_its_rows"] = before["tables"] == after["tables"]
        report.checks["every_tenants_usage_totals_match"] = before["usage"] == after["usage"]
        report.checks["the_source_had_usage_to_compare"] = before["tables"].get("usage_log", 0) == rows
        # The rollback's step 2, from a day before the backup: the backup's rows are offered again.
        carried = await carry_usage_rows(source, target, since=_month_start() - timedelta(days=1))
        source_now, target_now = await fingerprint(source), await fingerprint(target)
        report.differences += _differences(source_now, target_now)
        report.checks["rows_written_after_the_backup_are_carried_once"] = (
            source_now == target_now and carried.read == rows + after_backup and carried.inserted == after_backup)
        report.checks.update(await gateway_starts_on(target, api_key))
        return report
    finally:
        for name in created:
            await _admin(server_dsn, f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--server", default=os.environ.get("DRILL_SERVER_DSN"),
                        help="a DSN on the server to drill on (default: $DRILL_SERVER_DSN)")
    parser.add_argument("--rows", type=int, default=500, help="usage rows to write before the backup")
    parser.add_argument("--pg-bin", default=os.environ.get("PG_BIN"),
                        help="the folder with pg_dump and pg_restore, if not on PATH")
    args = parser.parse_args(argv)
    if not args.server:
        parser.error("--server or DRILL_SERVER_DSN is required")
    report = asyncio.run(run_drill(args.server, rows=args.rows, pg_bin=args.pg_bin))
    print(json.dumps({**asdict(report), "ok": report.ok}, indent=2))
    return 0 if report.ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
