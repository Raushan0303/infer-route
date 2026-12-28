"""Feedback cannot grow the gateway's memory without limit (SEC-G3).

Postgres keeps every entry. The process keeps only the newest ones, for
stats while Postgres is away, and each entry is short.
"""
import pytest

from app.core.config import settings
from app.evals.feedback import FeedbackStore
from app.gateway.tenancy import tenant_id_for_name
from tests.gateway.app_harness import ADMIN_TOKEN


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
async def test_a_trace_id_as_long_as_its_column_is_kept(harness, feedback):
    assert (await _submit(harness, trace_id="a" * 64)).status_code == 200
    assert [entry.trace_id for entry in feedback.get_entries()] == ["a" * 64]


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [{"thumbs": "sideways"}, {"thumbs": None}, {"trace_id": ""}])
async def test_feedback_that_names_no_trace_or_no_verdict_is_a_400_and_nothing_is_kept(harness, feedback, body):
    assert (await _submit(harness, **body)).status_code == 400
    assert feedback.get_entries() == []


@pytest.mark.asyncio
async def test_a_tenant_reads_its_own_feedback_and_the_operator_everyones_or_one_tenants(harness):
    harness.keys_mode()
    harness.set_state(feedback_store=FeedbackStore())
    acme, beta = await harness.issue("acme"), await harness.issue("beta")
    for key, thumbs in ((acme, "up"), (acme, "down"), (beta, "up")):
        body = {"trace_id": "t1", "thumbs": thumbs}
        assert (await harness.request("POST", "/v1/feedback", key=key, json=body)).status_code == 200
    seen = {}
    for who, key, query in (("acme", acme, ""), ("the operator", ADMIN_TOKEN, ""),
                            ("the operator, of beta", ADMIN_TOKEN, "?tenant=beta"),
                            ("the operator, of beta by id", ADMIN_TOKEN, f"?tenant_id={tenant_id_for_name('beta')}")):
        seen[who] = (await harness.request("GET", f"/v1/feedback/stats{query}", key=key)).json()["total"]
    assert seen == {"acme": 2, "the operator": 3, "the operator, of beta": 1, "the operator, of beta by id": 1}
    others = await harness.request("GET", "/v1/feedback/stats?tenant=beta", key=acme)
    assert others.status_code == 403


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


@pytest.mark.asyncio
async def test_a_gateway_that_keeps_no_feedback_counts_none_and_takes_none(harness):
    harness.open_mode()
    harness.set_state(feedback_store=None)
    assert (await harness.request("GET", "/v1/feedback/stats")).json() == {"total": 0}
    assert (await _submit(harness)).status_code == 503
