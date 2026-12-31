"""A throwaway Postgres database per test, for the suites that need a real server.

Skipped unless INFERROUTE_TEST_POSTGRES_DSN names a throwaway server with
pgvector (each test creates, and drops, a database of its own). Set
INFERROUTE_TEST_POSTGRES_PLAIN_DSN to a server without pgvector for the
case where the extension is missing. For example:

    docker run -d --name pg-vector -e POSTGRES_PASSWORD=test -p 127.0.0.1:55433:5432 pgvector/pgvector:pg16
    INFERROUTE_TEST_POSTGRES_DSN=postgresql://postgres:test@127.0.0.1:55433/postgres pytest tests/core

tests/conftest.py registers this module as a plugin (pytest_plugins), so any
test module can ask for `fresh_dsn` or `plain_dsn` without importing them;
`migrated` is a plain function, imported where it is used.
"""
import os
import uuid
from urllib.parse import urlsplit, urlunsplit

import asyncpg
import pytest
import pytest_asyncio

from app.core.database import Database


def server_dsn(variable: str) -> str:
    dsn = os.environ.get(variable)
    if not dsn:
        pytest.skip(f"{variable} is not set: no Postgres server to test against")
    return dsn


async def create_database(server: str) -> str:
    name = f"inferroute_test_{uuid.uuid4().hex[:12]}"
    admin = await asyncpg.connect(server)
    try:
        await admin.execute(f'CREATE DATABASE "{name}"')
    finally:
        await admin.close()
    return urlunsplit(urlsplit(server)._replace(path=f"/{name}"))


async def drop_database(server: str, dsn: str) -> None:
    admin = await asyncpg.connect(server)
    try:
        await admin.execute(f'DROP DATABASE IF EXISTS "{urlsplit(dsn).path[1:]}" WITH (FORCE)')
    finally:
        await admin.close()


@pytest_asyncio.fixture
async def fresh_dsn():
    server = server_dsn("INFERROUTE_TEST_POSTGRES_DSN")
    dsn = await create_database(server)
    yield dsn
    await drop_database(server, dsn)


@pytest_asyncio.fixture
async def plain_dsn():
    server = server_dsn("INFERROUTE_TEST_POSTGRES_PLAIN_DSN")
    dsn = await create_database(server)
    yield dsn
    await drop_database(server, dsn)


async def migrated(dsn: str, **kwargs) -> Database:
    """A Database connected to `dsn` with every migration step finished, background ones included."""
    db = Database(**kwargs)
    await db.init(dsn=dsn, min_size=1, max_size=4)
    await db.wait_for_background()
    return db
