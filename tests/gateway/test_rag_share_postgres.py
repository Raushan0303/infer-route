"""One tenant's RAG upserts on a real Postgres: the other tenants' documents are stored, searched and in time (SEC-S1).

They took every connection of the pool, so another tenant's upsert got none in
its five seconds and was answered 200 with `persisted: false`: its documents
were in one process's memory only, and gone at its next restart.

Skipped without INFERROUTE_TEST_POSTGRES_DSN (tests/postgres_server.py).
"""
import asyncio

import pytest
import pytest_asyncio

from app.auth.registry import KeyRegistry
from app.auth.store import PostgresKeyStore
from app.core import connection_share
from app.core.config import settings
from app.core.database import Database
from app.rag.rag_service import RAGService
from app.rag.retriever import HybridRetriever
from app.rag.store import Document, VectorStore
from tests.gateway.app_harness import reply
from tests.postgres_server import migrated

BATCH = [{"id": str(i), "content": "a"} for i in range(2000)]


class Embedder:
    model = "text-embedding-3-small"

    async def embed_with_usage(self, texts, **_):
        await asyncio.sleep(0.05)
        return [[0.1234567] * 1536 for _ in texts], len(texts)


@pytest_asyncio.fixture
async def pool(fresh_dsn, harness, monkeypatch):
    """A pool of 10, as the app has, for the keys and the documents. The memory of so many upserts is not what is tested."""
    monkeypatch.setattr(settings, "max_body_bytes_in_flight_per_tenant", 4 * 1024 ** 3)
    monkeypatch.setattr(settings, "max_body_bytes_in_flight", 4 * 1024 ** 3)
    await (await migrated(fresh_dsn)).close()
    db = Database()
    await db.connect(fresh_dsn, 2, 10)
    harness.keys = KeyRegistry(PostgresKeyStore(db))
    embedder, store = Embedder(), VectorStore(db)
    harness.sonnet(reply())
    harness.set_state(key_registry=harness.keys, rag_embedding=embedder,
                      rag_service=RAGService(store, HybridRetriever(store, embedder), None))
    harness.keys_mode()
    harness.store = store
    yield await db.get_pool()
    await db.close()


def _upsert(harness, key: str, namespace: str, documents: list[dict]):
    return harness.request("POST", "/v1/rag/upsert", key=key, json={"namespace": namespace, "documents": documents})


@pytest.mark.asyncio
async def test_many_upserts_of_one_tenant_leave_the_others_their_documents_and_their_keys(harness, pool):
    noisy, quiet = await harness.issue("noisy"), await harness.issue("quiet")
    new_keys = [await harness.issue(f"new{i}") for i in range(3)]
    upserts = [asyncio.create_task(_upsert(harness, noisy, f"n{i}", BATCH)) for i in range(20)]
    await asyncio.sleep(1)
    went_before = []
    for i, new_key in enumerate(new_keys):
        done_before = sum(task.done() for task in upserts)
        answer = await _upsert(harness, quiet, "faq", [{"id": f"q{i}", "content": "refund policy"}])
        assert (answer.status_code, answer.json()["persisted"]) == (200, True), answer.text
        found = await harness.request("POST", "/v1/rag/query", key=quiet, json={"namespace": "faq", "query": "refund"})
        assert found.status_code == 200 and len(found.json()["results"]) == i + 1
        assert (await harness.chat(new_key)).status_code == 200  # its lookup takes a connection
        went_before.append(sum(task.done() for task in upserts) - done_before)
    assert not all(task.done() for task in upserts), "the noisy tenant was done before the quiet one asked"
    # Counted and not timed, so that a busy machine changes nothing. One write of the noisy tenant is ever before the
    # quiet one's, and a few more end while the rest of the round is served; ten at once were before it.
    assert max(went_before) <= 4, went_before
    # Late, and not refused. The first few show it: all twenty can pass their own deadline on a busy machine.
    for done in list(asyncio.as_completed(upserts))[:3]:
        answer = await done
        assert (answer.status_code, answer.json().get("persisted")) == (200, True), answer.text
    for upsert in upserts:
        upsert.cancel()
    await asyncio.gather(*upserts, return_exceptions=True)
    async with pool.acquire() as conn:
        assert await conn.fetchval("SELECT count(*) FROM rag_documents WHERE namespace = 'faq'") == 3
        assert await conn.fetchval("SELECT count(*) FROM rag_documents WHERE namespace <> 'faq'") >= 3 * len(BATCH)


@pytest.mark.asyncio
async def test_an_upsert_that_gets_no_connection_is_a_503_and_kept_nowhere(harness, pool, monkeypatch):
    """Postgres is well and only busy: `persisted: false` would lose the documents at the next restart."""
    monkeypatch.setattr(connection_share, "WRITE_PLACE_WAIT_S", 0.3)
    key, other = await harness.issue("acme"), await harness.issue("globex")
    async with pool.acquire() as conn, conn.transaction():
        # Reads go on. Upserts read before they take a place, and shut out too, all three waited there for 30 s and
        # then raced for the two places.
        await conn.execute("LOCK TABLE rag_documents IN EXCLUSIVE MODE")
        writes = [asyncio.create_task(_upsert(harness, await harness.issue(f"t{i}"), "faq", BATCH[:1]))
                  for i in range(2)]  # every place for writes is taken
        for _ in range(2_000):
            if await conn.fetchval("SELECT count(*) FROM pg_locks WHERE NOT granted AND "
                                   "relation = 'rag_documents'::regclass") == 2:
                break
            await asyncio.sleep(0.01)
        refused = await _upsert(harness, key, "faq", [{"id": "d1", "content": "refund policy"}])
        assert (await harness.chat(other)).status_code == 200  # its key's lookup gets a connection all the same
    assert refused.status_code == 503 and refused.json()["error"]["code"] == "gateway_overloaded", refused.text
    assert refused.headers["Retry-After"] == "1"
    assert {(await write).json()["persisted"] for write in writes} == {True}
    found = await harness.request("POST", "/v1/rag/query", key=key, json={"namespace": "faq", "query": "refund"})
    assert found.json()["results"] == []


@pytest.mark.asyncio
async def test_a_full_batch_does_not_hold_the_loop(pool, harness, steps):
    store = harness.store
    words = " ".join(f"w{number:x}" for number in range(800))
    documents = [Document(id=str(i), content=words, embedding=[0.1234567] * 1536) for i in range(2048)]
    await steps.begin()
    for _ in range(2):  # new, then replaced
        assert (await store.upsert("t_a", "kb", documents)).persisted
    assert await steps.longest_s() < 0.08  # it was 0.3 s and more, for the keyword index in one step
