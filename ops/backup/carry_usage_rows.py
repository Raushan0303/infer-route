"""Rollback by restore, step 2: carry the usage rows written since the backup into the restored database.

    CARRY_FROM_DSN=postgresql://ops@db:5432/inferroute_replaced \\
    CARRY_TO_DSN=postgresql://ops@db:5432/inferroute \\
    python ops/backup/carry_usage_rows.py --since 2026-12-25T02:00:00Z

Run it after pg_restore, before any gateway points at the restored
database, and again once every gateway does (OPERATIONS.md, "Upgrade and
rollback"): an instance not yet moved goes on writing to the database being
replaced, and the second run brings those rows over. `--since` is when the
backup was taken, less a day: a row an outbox kept while Postgres was away
carries the time its call was made, not the time it reached usage_log.
Carrying more than needed costs nothing (below), so running it again is safe,
with gateways writing to the restored database meanwhile.

Why not `COPY (SELECT * ...)` into the restored table: that carries each
row's `id`, the restored id sequence still stands where the backup left it,
and the gateway's next inserts take ids the carried rows already hold. Each
such row fails on usage_log's primary key, which the gateway treats as a row
Postgres refuses, and drops: billing rows lost after the rollback, one per
carried row. So:

- first, if the id sequence stands behind the largest id (someone already
  copied `id`s in), it is set to that id, so neither the carried rows nor a
  gateway's next ones take an id already used. That is done with gateway
  inserts held back (LOCK TABLE, for milliseconds): an id a gateway took
  between reading where the sequence stands and setting it would be handed
  out again, and the second row dropped on usage_log_pkey. A sequence that is
  not behind is not set at all, and nothing is locked. Gaps in the ids cost
  nothing;
- each row goes in without its `id` and takes the next one from the restored
  sequence;
- `ON CONFLICT (row_id) DO NOTHING`: a row the backup already holds (every
  row since `--since` is read, so some are) goes in once, whatever overlap;
  only rows with a row_id are carried, since only those can be told apart
  (every release since the row_id column writes one, and older rows are in
  any backup taken since);
- the columns carried are those both databases have, so an older schema
  restored under a newer release's rows takes what it knows.

The rows go in as one transaction on the restored database: every row or
none. The password, if any, belongs in PGPASSWORD or ~/.pgpass, not the DSN;
the report names row counts, never a DSN.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import asyncpg

_COLUMNS = ("SELECT attname FROM pg_attribute WHERE attrelid = 'usage_log'::regclass AND attnum > 0 "
            "AND NOT attisdropped ORDER BY attnum")


_SEQUENCE = "pg_get_serial_sequence('usage_log', 'id')::regclass"
# NULL until the sequence has handed out an id.
_LAST_VALUE = f"coalesce(pg_sequence_last_value({_SEQUENCE}), 0)"
_IS_BEHIND = f"SELECT max(id) > {_LAST_VALUE} FROM usage_log"  # NULL (no) for an empty table
_MOVE_FORWARD = f"SELECT setval({_SEQUENCE}, max(id)) FROM usage_log HAVING max(id) > {_LAST_VALUE}"
_NEXT_ID = f"SELECT {_LAST_VALUE} + 1"


@dataclass
class CarryReport:
    read: int = 0  # rows since --since in the database being replaced
    inserted: int = 0  # of those, rows the restored database did not hold
    next_id: int = 0  # the id the next gateway insert takes


async def _columns(conn: asyncpg.Connection) -> list[str]:
    return [row["attname"] for row in await conn.fetch(_COLUMNS)]


async def _move_sequence_past_every_id(conn: asyncpg.Connection) -> None:
    """Set the id sequence to the largest id if it stands behind it, with no gateway insert running.

    setval undoes any nextval made since the sequence was read, so the lock
    keeps gateways' inserts out while it is read and set. A transaction of its
    own: taken after the carry's INSERT, the lock could deadlock with a gateway
    insert waiting on a carried row_id. When it cannot be had in 5 s the carry
    fails with nothing carried, and can be run again.
    """
    if not await conn.fetchval(_IS_BEHIND):
        return
    async with conn.transaction():
        await conn.execute("SET LOCAL lock_timeout = '5s'")
        await conn.execute("LOCK TABLE usage_log IN EXCLUSIVE MODE")  # reads go on; inserts wait
        await conn.execute(_MOVE_FORWARD)


def _quoted(columns: list[str]) -> str:
    return ", ".join(f'"{name}"' for name in columns)


async def carry_usage_rows(source_dsn: str, target_dsn: str, *, since: datetime) -> CarryReport:
    report = CarryReport()
    source = await asyncpg.connect(source_dsn)
    target = await asyncpg.connect(target_dsn)
    try:
        target_columns = await _columns(target)
        shared = set(await _columns(source))
        columns = [name for name in target_columns if name in shared and name != "id"]
        cols = _quoted(columns)
        with tempfile.TemporaryDirectory(prefix="inferroute-carry-") as folder:
            rows_file = Path(folder) / "usage_rows.csv"
            status = await source.copy_from_query(
                f"SELECT {cols} FROM usage_log WHERE row_id IS NOT NULL AND created_at >= $1 ORDER BY id",
                since, output=str(rows_file), format="csv")
            report.read = int(status.split()[-1])
            await _move_sequence_past_every_id(target)
            async with target.transaction():
                # No defaults (LIKE ... INCLUDING DEFAULTS would give each staged row an id from the real sequence).
                await target.execute(f"CREATE TEMP TABLE carried ON COMMIT DROP AS SELECT {cols} FROM usage_log "
                                     "WITH NO DATA")
                await target.copy_to_table("carried", source=str(rows_file), columns=columns, format="csv")
                status = await target.execute(f"INSERT INTO usage_log ({cols}) SELECT {cols} FROM carried "
                                              "ORDER BY created_at ON CONFLICT (row_id) DO NOTHING")
                report.inserted = int(status.split()[-1])
        report.next_id = await target.fetchval(_NEXT_ID)
        return report
    finally:
        await source.close()
        await target.close()


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--from", dest="source", default=os.environ.get("CARRY_FROM_DSN"),
                        help="the database being replaced (default: $CARRY_FROM_DSN)")
    parser.add_argument("--to", dest="target", default=os.environ.get("CARRY_TO_DSN"),
                        help="the restored database (default: $CARRY_TO_DSN)")
    parser.add_argument("--since", required=True, type=datetime.fromisoformat,
                        help="when the backup was taken, less a day (ISO 8601, with its zone)")
    args = parser.parse_args(argv)
    if not args.source or not args.target:
        parser.error("--from and --to (or CARRY_FROM_DSN and CARRY_TO_DSN) are required")
    if args.since.tzinfo is None:
        parser.error("--since needs its time zone (2026-12-25T02:00:00Z)")
    report = asyncio.run(carry_usage_rows(args.source, args.target, since=args.since))
    print(json.dumps(asdict(report), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
