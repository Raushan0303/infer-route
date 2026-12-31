"""What a tenant hears when it has stored as much as it may, and how it makes room, on a real Postgres (SEC-T1, SEC-T2).

Skipped without INFERROUTE_TEST_POSTGRES_DSN (tests/postgres_server.py), bar the last tests.
"""
import asyncpg
import fakeredis
import pytest
import pytest_asyncio

from app.auth.keys import Limits
from app.core.config import settings
from app.evals import feedback as feedback_module
from app.evals.feedback import FEEDBACK_STORE, FeedbackStore
from app.gateway import routes, usage
from app.gateway.tenancy import tenant_id_for_name
from app.observability.metrics import storage_refused_total
from app.rag.rag_service import RAGService
from app.rag.retriever import HybridRetriever
from app.rag.store import VectorStore
from tests.gateway.app_harness import ADMIN_TOKEN
from tests.postgres_server import migrated

ACME = tenant_id_for_name("acme")


class Embedder:
    model = "text-embedding-3-small"

    def __init__(self):
        self.calls = 0

    async def embed_with_usage(self, texts, **_):
        self.calls += 1
        return [[0.1] * 1536 for _ in texts], len(texts)


@pytest_asyncio.fixture
async def rag(fresh_dsn, harness, monkeypatch):
    db = await migrated(fresh_dsn)
    monkeypatch.setattr(usage, "db", db)
    embedder, store = Embedder(), VectorStore(db)
    harness.set_state(rag_embedding=embedder, rag_service=RAGService(
        store, HybridRetriever(store, embedder), fakeredis.FakeAsyncRedis(decode_responses=True)))
    harness.keys_mode()
    harness.embedder, harness.store, harness.db = embedder, store, db
    yield harness
    await db.close()


def _documents(*ids: str, text: str = "refund policy") -> list[dict]:
    return [{"id": doc_id, "content": text} for doc_id in ids]


async def _upsert(harness, key: str, *ids: str, text: str = "refund policy"):
    return await harness.request("POST", "/v1/rag/upsert", key=key, json={"namespace": "faq",
                                                                         "documents": _documents(*ids, text=text)})


async def _found(harness, key: str) -> list[str]:
    r = await harness.request("POST", "/v1/rag/query", key=key, json={"namespace": "faq", "query": "refund"})
    assert r.status_code == 200, r.text
    return sorted(result["doc_id"] for result in r.json()["results"])


def _refused(store: str) -> float:
    return storage_refused_total.labels(store=store, tenant_id=ACME)._value.get()


async def _storage(harness, key: str) -> dict:
    return (await harness.request("GET", "/v1/usage", key=key)).json()["storage"]["rag"]


@pytest.mark.asyncio
async def test_a_full_tenant_is_refused_before_its_embeddings_are_paid_for_and_makes_room_itself(rag):
    key, other = await rag.issue("acme"), await rag.issue("globex")
    r = await rag.request("PUT", "/v1/admin/tenants/acme", key=ADMIN_TOKEN, json={"limits": {"rag_storage_bytes": 20_000}})
    assert r.status_code == 200 and r.json()["effective_limits"]["rag_storage_bytes"] == 20_000
    assert await _storage(rag, key) == {"used_bytes": 0, "limit_bytes": 20_000}
    assert (await _upsert(rag, key, "1", "2")).status_code == 200
    used = (await _storage(rag, key))["used_bytes"]
    assert 2 * 8192 < used < 20_000

    rows, calls, refused = len(rag.usage_rows), rag.embedder.calls, _refused("rag")
    r = await _upsert(rag, key, "3")
    error = r.json()["error"]
    assert (r.status_code, error["type"], error["code"]) == (403, "permission_error", "storage_full"), r.text
    assert (error["limit_bytes"], error["used_bytes"], error["needed_bytes"]) == (20_000, used, used // 2)
    assert "20000 bytes" in error["message"] and "POST /v1/rag/delete" in error["message"]
    assert r.headers["x-inferroute-billed"] == "no" and "retry-after" not in r.headers
    assert (len(rag.usage_rows), rag.embedder.calls, _refused("rag")) == (rows, calls, refused + 1)

    assert (await _upsert(rag, other, "1", "2", "3")).status_code == 200  # another tenant's limit is its own

    r = await rag.request("POST", "/v1/rag/delete", key=key, json={"namespace": "faq", "ids": ["1"]})
    assert (r.status_code, r.json()) == (200, {"status": "deleted", "count": 1, "namespace": "faq"})
    assert await _storage(rag, key) == {"used_bytes": used // 2, "limit_bytes": 20_000}
    assert await _found(rag, other) == ["1", "2", "3"]


@pytest.mark.asyncio
async def test_a_tenant_that_replaces_its_documents_without_end_is_told_when_to_go_on(rag):
    await rag.keys.set_tenant_limits("acme", Limits(rag_storage_bytes=20_000))
    key = await rag.issue("acme")
    assert (await _upsert(rag, key, "1", "2")).status_code == 200
    calls = rag.embedder.calls
    r = await _upsert(rag, key, "1")
    error = r.json()["error"]
    assert (r.status_code, error["type"], error["code"]) == (429, "rate_limit_error", "storage_write_limit"), r.text
    # 8 KB too much of 20 KB an hour.
    assert 1000 < int(r.headers["retry-after"]) == error["retry_after"] < 1800
    assert rag.embedder.calls == calls


@pytest.mark.asyncio
async def test_an_upsert_that_finds_the_room_gone_says_its_embeddings_were_billed(rag, monkeypatch):
    await rag.keys.set_tenant_limits("acme", Limits(rag_storage_bytes=20_000))
    key = await rag.issue("acme")
    assert (await _upsert(rag, key, "1", "2")).status_code == 200

    async def room(*args, **kwargs):
        """There was, when it was asked: another process's upsert has taken it since."""

    monkeypatch.setattr(rag.store, "refuse_past_limit", room)
    r = await _upsert(rag, key, "3")
    assert (r.status_code, r.json()["error"]["code"], r.headers["x-inferroute-billed"]) == (403, "storage_full", "yes")
    assert await _found(rag, key) == ["1", "2"]


@pytest.mark.asyncio
async def test_a_deleted_document_is_in_no_cached_answer(rag):
    key = await rag.issue("acme")
    await _upsert(rag, key, "1", "2")
    assert await _found(rag, key) == ["1", "2"]
    calls = rag.embedder.calls
    assert await _found(rag, key) == ["1", "2"] and rag.embedder.calls == calls  # from the cache
    most = ["1", *(f"never-stored-{i}" for i in range(settings.embedding_max_inputs - 1))]  # in one request
    r = await rag.request("POST", "/v1/rag/delete", key=key, json={"namespace": "faq", "ids": most})
    assert (r.status_code, r.json()["count"]) == (200, 1)
    assert await _found(rag, key) == ["2"]
    await rag.request("POST", "/v1/rag/delete", key=key, json={"namespace": "faq", "all": True})
    assert await _found(rag, key) == []


@pytest.mark.asyncio
async def test_feedback_stops_at_its_limit_and_is_not_kept_in_memory_past_it(rag, monkeypatch):
    monkeypatch.setattr(feedback_module, "db", rag.db)
    store = FeedbackStore()
    rag.set_state(feedback_store=store)
    monkeypatch.setattr(settings, "feedback_max_bytes_per_tenant", 5000)
    keys = await rag.issue("acme"), await rag.issue("globex")
    refused = _refused("feedback")
    statuses = {}
    for key in keys:
        for n in range(5):
            r = await rag.request("POST", "/v1/feedback", key=key, json={
                "trace_id": f"{n:032}", "thumbs": "up", "comment": "é" * 500})  # two bytes a letter
            statuses.setdefault(key, []).append(r.status_code)
    assert statuses == {key: [200, 200, 200, 403, 403] for key in keys}
    assert r.json()["error"]["code"] == "storage_full"
    assert "INFERROUTE_FEEDBACK_MAX_BYTES_PER_TENANT" in r.json()["error"]["message"]
    assert _refused("feedback") == refused + 2 and len(store.get_entries()) == 6
    async with (await rag.db.get_pool()).acquire() as conn:
        counts = await conn.fetch("SELECT tenant_id, bytes FROM tenant_storage WHERE store = 'feedback'")
        assert [row["bytes"] for row in counts] == [3 * (350 + 2 * 32 + 1000)] * 2
        for row in counts:
            assert await conn.fetchval(FEEDBACK_STORE.count_sql, row["tenant_id"]) == row["bytes"]


@pytest.mark.asyncio
async def test_feedback_without_a_comment_is_counted_again_too(rag, monkeypatch):
    """The sum left such rows out, so the daily count began at nothing and the limit with it."""
    monkeypatch.setattr(feedback_module, "db", rag.db)
    rag.set_state(feedback_store=FeedbackStore())
    monkeypatch.setattr(settings, "feedback_max_bytes_per_tenant", 3 * (350 + 2 * 32))
    key, statuses = await rag.issue("acme"), []
    for n in range(5):
        r = await rag.request("POST", "/v1/feedback", key=key, json={"trace_id": f"{n:032}", "thumbs": "up", "comment": None})
        statuses.append(r.status_code)
        async with (await rag.db.get_pool()).acquire() as conn:
            await conn.execute("UPDATE tenant_storage SET counted_at = counted_at - interval '1 day'")
    assert statuses == [200, 200, 200, 403, 403]


@pytest.mark.asyncio
async def test_an_entry_of_feedback_counts_for_no_less_than_the_table_grows_by(rag, monkeypatch):
    monkeypatch.setattr(feedback_module, "db", rag.db)
    store = FeedbackStore()
    async with (await rag.db.get_pool()).acquire() as conn:
        before = await conn.fetchval("SELECT pg_total_relation_size('feedback')")
        for n in range(2000):
            await store.record(trace_id=f"{n:032}", thumbs="up", tenant_id=ACME)
        grown = await conn.fetchval("SELECT pg_total_relation_size('feedback')") - before
        assert await conn.fetchval("SELECT bytes FROM tenant_storage WHERE store = 'feedback'") >= grown


@pytest.mark.asyncio
async def test_what_postgres_refuses_as_data_is_a_400_and_nothing_is_kept_of_it(rag, monkeypatch):
    """Should the gateway's own checks let something through: a 200 hid it, and a 503 asked for a retry without end."""
    monkeypatch.setattr(feedback_module, "db", rag.db)
    monkeypatch.setattr(routes, "refuse_unstorable", lambda *args: None)
    feedback = FeedbackStore()
    rag.set_state(feedback_store=feedback)
    key = await rag.issue("acme")
    assert (await _upsert(rag, key, "1")).status_code == 200
    for path, body, billed in (
            ("/v1/rag/upsert", {"documents": _documents("2", "3", text="a\0b"), "namespace": "faq"}, "yes"),
            ("/v1/rag/upsert", {"documents": [{**_documents("2")[0], "metadata": {"a": "\0"}}], "namespace": "faq"}, "yes"),
            ("/v1/rag/delete", {"ids": ["1", "a\0"], "namespace": "faq"}, "no"),
            ("/v1/feedback", {"trace_id": "t1", "thumbs": "up", "comment": "a\0b"}, "no")):
        r = await rag.request("POST", path, key=key, json=body)
        assert (r.status_code, r.json()["error"]["code"], r.headers["x-inferroute-billed"]) == (400, "invalid_value", billed)
        assert "SQLSTATE 22" in r.json()["error"]["message"] and "retry-after" not in r.headers
    assert await _found(rag, key) == ["1"] and [set(held) for held in rag.store._store.values()] == [{"1"}]
    assert feedback.get_entries() == []


@pytest.mark.asyncio
async def test_a_vector_of_the_wrong_size_is_not_the_caller_s_mistake(rag, monkeypatch):
    """The embeddings model's: the documents are kept in memory, as when Postgres is away."""
    async def short(texts, **_):
        return [[0.1] * 3 for _ in texts], len(texts)

    monkeypatch.setattr(rag.embedder, "embed_with_usage", short)
    r = await _upsert(rag, await rag.issue("acme"), "1")
    assert (r.status_code, r.json()["persisted"]) == (200, False)


# --- No Postgres needed ------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("body, param", [
    ({}, "ids"), ({"ids": []}, "ids"), ({"ids": "faq-1"}, "ids"), ({"ids": [""]}, "ids[0]"),
    ({"ids": ["a", 7]}, "ids[1]"), ({"ids": ["x" * 129]}, "ids[0]"), ({"ids": ["a"] * 2049}, "ids"),
    ({"ids": ["a"], "all": True}, "ids"), ({"all": False}, "ids"), ({"all": "yes"}, "ids"),
    ({"ids": ["a"], "document": "b"}, "document"), ({"all": True, "namespace": 3}, "namespace")])
async def test_a_deletion_that_does_not_say_what_is_refused_and_deletes_nothing(harness, body, param):
    class Untouched:
        async def delete(self, *args, **kwargs):
            raise AssertionError("it deleted")

    harness.set_state(rag_service=Untouched())
    harness.open_mode()
    r = await harness.request("POST", "/v1/rag/delete", json=body)
    assert (r.status_code, r.json()["error"]["param"]) == (400, param), r.text


@pytest.mark.asyncio
async def test_a_deletion_postgres_does_not_answer_is_a_503_and_not_a_deletion(harness):
    from tests.rag.test_store import _UnreachableDatabase

    store = VectorStore(_UnreachableDatabase())
    harness.set_state(rag_service=RAGService(store, HybridRetriever(store, None)), rag_embedding=None)
    harness.open_mode()
    assert (await harness.request("POST", "/v1/rag/upsert", json={"documents": _documents("1")})).status_code == 200
    r = await harness.request("POST", "/v1/rag/delete", json={"all": True})
    assert (r.status_code, r.json()["error"]["code"], r.headers["retry-after"]) == (503, "rag_store_unavailable", "5")
    assert [len(held) for held in store._store.values()] == [1]


@pytest.mark.asyncio
@pytest.mark.parametrize("path, body", [("/v1/rag/upsert", {"documents": _documents("1")}), ("/v1/rag/delete", {"all": True})])
async def test_data_postgres_refuses_is_a_400_that_no_client_repeats(harness, path, body):
    from tests.rag.test_store import _RefusingTable

    store = VectorStore(_RefusingTable(asyncpg.CharacterNotInRepertoireError("invalid byte sequence")))
    harness.set_state(rag_service=RAGService(store, HybridRetriever(store, None)), rag_embedding=None)
    harness.open_mode()
    r = await harness.request("POST", path, json=body)
    assert (r.status_code, r.json()["error"]["code"], r.json()["error"]["message"]) == (400, "invalid_value", (
        "Postgres cannot store the text of this request (SQLSTATE 22021). Nothing was stored, and it would be refused again"))


@pytest.mark.asyncio
async def test_the_storage_limit_is_a_plan_s_and_not_a_key_s(harness):
    with pytest.raises(ValueError, match="rag_storage_bytes is set on a tenant's plan"):
        await harness.issue("acme", limits=Limits(rag_storage_bytes=10 ** 12))
    with pytest.raises(ValueError, match="whole number"):
        Limits.from_dict({"rag_storage_bytes": 0})
    policy = await harness.keys.set_tenant_limits("acme", Limits(rag_storage_bytes=5, daily_tokens=9))
    # Beside "limits", where an earlier release does not look: it refuses a limit it does not know.
    stored = policy.to_stored()
    assert stored["limits"] == {"daily_tokens": 9} and stored["rag_storage_bytes"] == 5
    assert type(policy).from_dict(stored) == policy
