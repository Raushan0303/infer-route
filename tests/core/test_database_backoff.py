"""get_pool() must not retry a dead Postgres on every request."""
import asyncio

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
