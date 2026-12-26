"""The schema migrations as a one-off job: `python -m app.migrate [--check]` (OP-07).

Run it with the release being deployed, before its gateways start, against
the database in INFERROUTE_POSTGRES_DSN (`docker run <image> python -m
app.migrate`). It applies every migration Postgres lacks
(app/core/database.py MIGRATIONS), then builds the online indexes and waits
for them, which on a large usage_log takes minutes. With
INFERROUTE_MIGRATE_ON_START=0 the gateways change no schema themselves, so
their database role needs no DDL rights.

    python -m app.migrate           apply; exit 0 once the schema is current and every index is built
    python -m app.migrate --check   change nothing; exit 0 when the schema is current, 1 when it is behind

Each line of output is one JSON object. Exit 1 on any failure (nothing half
applied: each migration is one transaction with its record), 2 on bad usage.
"""
from __future__ import annotations

import asyncio
import json
import sys
from typing import TextIO

from app.core.config import UnknownSettings, check_setting_names, settings
from app.core.database import Database, loggable_dsn, schema_status

USAGE = "usage: python -m app.migrate [--check]"


async def _check(out: TextIO) -> int:
    database = Database()
    try:
        status = await schema_status(database, timeout_s=settings.postgres_connect_timeout_s + 5)
    finally:
        await database.close()
    _print(out, {"database": loggable_dsn(settings.postgres_dsn), "current": status.current,
                 "missing": list(status.missing), "rag_missing": list(status.rag_missing),
                 "newer": list(status.newer), "error": status.error})
    return 0 if status.current else 1


async def _apply(out: TextIO) -> int:
    database = Database(migrated_by="python -m app.migrate")
    try:
        try:
            await database.init(min_size=1, max_size=2, migrate=True)
        except Exception as e:
            _print(out, {"database": loggable_dsn(settings.postgres_dsn), "failed": f"{type(e).__name__}: {e}"})
            return 1
        await database.wait_for_background()  # the online indexes: the job waits, a gateway does not
        status = await schema_status(database)
    finally:
        await database.close()
    _print(out, {"database": loggable_dsn(settings.postgres_dsn), "current": status.current,
                 "steps": dict(database.migration), "rag_missing": list(status.rag_missing)})
    # Without pgvector the RAG step fails, and the gateway runs without it: not this job's failure.
    return 0 if status.current and database.migration["indexes"] == "ok" else 1


def _print(out: TextIO, value: dict) -> None:
    out.write(json.dumps(value) + "\n")


def main(argv: list[str], out: TextIO = sys.stdout) -> int:
    if argv not in ([], ["--check"]):
        print(USAGE, file=sys.stderr)
        return 2
    try:
        # A misspelt INFERROUTE_POSTGRES_DSN would otherwise migrate the default database.
        check_setting_names(settings)
    except UnknownSettings as e:
        _print(out, {"failed": str(e)})
        return 1
    return asyncio.run(_check(out) if argv else _apply(out))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
