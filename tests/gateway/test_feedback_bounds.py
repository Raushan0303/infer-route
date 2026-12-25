"""Feedback cannot grow the gateway's memory without limit (SEC-G3).

Postgres keeps every entry. The process keeps only the newest ones, for
stats while Postgres is away, and each entry is short.
"""
import pytest

from app.core.config import settings
from app.evals.feedback import FeedbackStore


@pytest.mark.asyncio
async def test_memory_keeps_only_the_newest_entries():
    store = FeedbackStore(max_entries=3)
    for i in range(5):
        await store.record(trace_id=f"t{i}", thumbs="up" if i % 2 else "down")
    assert [e.trace_id for e in store.get_entries()] == ["t2", "t3", "t4"]
    stats = await store.get_stats()  # no Postgres in this test: from memory
    assert (stats["total"], stats["thumbs_up"], stats["thumbs_down"]) == (3, 1, 2)


def test_the_cap_defaults_to_the_setting(monkeypatch):
    # A literal, not settings itself, in the assert: a failing assert prints
    # what it compared, and Settings' repr holds the keys it was given.
    monkeypatch.setattr(settings, "feedback_memory_max_entries", 7)
    assert FeedbackStore()._entries.maxlen == 7


@pytest.fixture
def feedback(harness):
    harness.open_mode()
    store = FeedbackStore()
    harness.set_state(feedback_store=store)
    return store


async def _submit(harness, **body):
    return await harness.request("POST", "/v1/feedback", json={"trace_id": "a" * 32, "thumbs": "up", **body})


@pytest.mark.asyncio
async def test_a_comment_up_to_the_limit_is_kept(harness, feedback):
    r = await _submit(harness, comment="x" * settings.feedback_max_comment_chars)
    assert r.status_code == 200 and len(feedback.get_entries()) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("body, param", [
    ({"comment": "x" * (settings.feedback_max_comment_chars + 1)}, "comment"),
    ({"comment": {"nested": "object"}}, "comment"),
    ({"trace_id": "a" * 65}, "trace_id"),
    ({"trace_id": ["a"]}, "trace_id"),
], ids=["long-comment", "object-comment", "long-trace-id", "list-trace-id"])
async def test_a_long_or_malformed_field_is_a_400_and_nothing_is_kept(harness, feedback, body, param):
    r = await _submit(harness, **body)
    assert r.status_code == 400
    assert (r.json()["error"]["code"], r.json()["error"]["param"]) == ("invalid_value", param)
    assert feedback.get_entries() == []


@pytest.mark.asyncio
@pytest.mark.parametrize("body, param", [
    ('{"trace_id": "t\\ud800", "thumbs": "up"}', "trace_id"),
    ('{"trace_id": "t1", "thumbs": "up", "comment": "c\\ud800"}', "comment"),
], ids=["trace-id", "comment"])
async def test_a_lone_surrogate_is_a_400_and_nothing_is_kept(harness, feedback, body, param):
    # Valid JSON and no text: Postgres cannot store it, and the reply echoing
    # the trace id failed on it, a 500 after the entry was kept, so each of
    # meshloop's retries kept it again (SKM-2).
    r = await harness.request("POST", "/v1/feedback", content=body.encode(),
                              headers={"content-type": "application/json"})
    assert r.status_code == 400, r.text
    assert (r.json()["error"]["code"], r.json()["error"]["param"]) == ("invalid_value", param)
    assert feedback.get_entries() == []
