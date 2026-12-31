import contextlib

import asyncpg
import pytest

from app.core.tenant_storage import DataRefused, WrittenTooMuch
from app.evals import feedback
from app.evals.feedback import FeedbackStore


@pytest.mark.asyncio
async def test_record_feedback():
    store = FeedbackStore()
    await store.record(trace_id="trace_1", thumbs="up", comment="Great")
    entries = store.get_entries()
    assert len(entries) == 1
    assert entries[0].trace_id == "trace_1"
    assert entries[0].thumbs == "up"
    assert entries[0].comment == "Great"


@pytest.mark.asyncio
async def test_feedback_stats():
    store = FeedbackStore()
    await store.record(trace_id="t1", thumbs="up")
    await store.record(trace_id="t2", thumbs="up")
    await store.record(trace_id="t3", thumbs="down")

    stats = await store.get_stats()
    assert stats["total"] == 3
    assert stats["thumbs_up"] == 2
    assert stats["thumbs_down"] == 1
    assert abs(stats["up_rate"] - 2/3) < 0.01


@pytest.mark.asyncio
async def test_feedback_stats_empty():
    store = FeedbackStore()
    stats = await store.get_stats()
    assert stats["total"] == 0
    assert stats["up_rate"] == 0.0


class _Database:
    async def get_pool(self):
        return self

    @contextlib.asynccontextmanager
    async def acquire(self, timeout=None):  # noqa: ASYNC109 - asyncpg's Pool.acquire names it
        yield self


@pytest.mark.asyncio
@pytest.mark.parametrize("error, raised", [
    (asyncpg.CharacterNotInRepertoireError("invalid byte sequence"), DataRefused),
    (WrittenTooMuch(feedback.FEEDBACK_STORE, 1000, 60), WrittenTooMuch),
], ids=["what Postgres cannot keep", "more than an hour may take"])
async def test_a_rating_postgres_refuses_is_not_recorded(monkeypatch, error, raised):
    @contextlib.asynccontextmanager
    async def refused(*_):
        raise error
        yield  # never reached: what makes this an async generator

    monkeypatch.setattr(feedback.tenant_storage, "counted", refused)
    store = FeedbackStore()
    store._db = _Database()

    with pytest.raises(raised):
        await store.record(trace_id="t1", thumbs="up", comment="Great")

    assert store.get_entries() == []  # an answer of 200 would have said it is counted
