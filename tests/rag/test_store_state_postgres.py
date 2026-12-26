"""What rag_documents keeps beyond one process: the keyword index's start (OP-04) and each vector's model (X-RAG-EMBED-MODEL).

Skipped unless INFERROUTE_TEST_POSTGRES_DSN names a throwaway server with pgvector (tests/postgres_server.py).
"""
import asyncpg
import pytest

from app.rag.store import Document, VectorStore, _keyword_entry, _memory_cost
from tests.postgres_server import migrated
from tests.rag.test_store_postgres import EARLIER_RAG_DOCUMENTS, _axis


async def _hits(store: VectorStore, tenant: str, namespace: str, query: str) -> set[str]:
    return {doc_id for doc_id, _ in await store.query_bm25(tenant, namespace, query)}


@pytest.mark.asyncio
async def test_keyword_search_finds_what_postgres_holds_after_a_restart(fresh_dsn):
    db = await migrated(fresh_dsn)
    try:
        await VectorStore(db).upsert("t_a", "kb", [Document(id="a1", content="refunds take five days")])
        await VectorStore(db).upsert("t_b", "kb", [Document(id="b1", content="refunds are never given")])
        restarted = VectorStore(db)  # the next process: its memory, and so its keyword index, starts empty
        assert await _hits(restarted, "t_a", "kb", "refunds") == set()
        assert await restarted.warm() == 2
        assert await _hits(restarted, "t_a", "kb", "refunds") == {"a1"}  # each tenant its own, as before
        assert await _hits(restarted, "t_b", "kb", "refunds") == {"b1"}
        assert (await restarted.get_document("t_a", "kb", "a1")).content == "refunds take five days"
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_the_start_loads_each_tenant_s_newest_documents_up_to_its_cap(fresh_dsn):
    db = await migrated(fresh_dsn)
    try:
        for i in range(3):  # three transactions: three created_at, oldest first
            await VectorStore(db).upsert("t_a", "kb", [Document(id=f"d{i}", content=f"policy text {i}")])
        restarted = VectorStore(db, max_documents=2)
        assert await restarted.warm() == 2
        assert await _hits(restarted, "t_a", "kb", "policy") == {"d1", "d2"}
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_the_start_never_replaces_a_document_upserted_since(fresh_dsn):
    db = await migrated(fresh_dsn)
    try:
        await VectorStore(db).upsert("t_a", "kb", [Document(id="d1", content="the old text")])
        restarted = VectorStore(db)
        # An upsert that reached this process's memory while the start was loading.
        restarted._remember("t_a", "kb", [Document(id="d1", content="the newer text")])
        assert await restarted.warm() == 0
        assert await _hits(restarted, "t_a", "kb", "newer") == {"d1"}
        assert await _hits(restarted, "t_a", "kb", "old") == set()
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_dense_search_compares_a_query_only_with_vectors_of_its_own_model(fresh_dsn):
    # text-embedding-ada-002 and text-embedding-3-small both make 1,536 numbers: a store whose model
    # changed compared its queries with the other model's vectors, and no error showed it.
    db = await migrated(fresh_dsn)
    try:
        await VectorStore(db, embedding_model="text-embedding-ada-002").upsert(
            "t_a", "kb", [Document(id="old", content="made by ada", embedding=_axis(0))])
        await VectorStore(db, embedding_model="text-embedding-3-small").upsert(
            "t_a", "kb", [Document(id="new", content="made by 3-small", embedding=_axis(0))])
        pool = await db.get_pool()
        async with pool.acquire() as conn:
            models = {r["id"]: r["embedding_model"] for r in await conn.fetch(
                "SELECT id, embedding_model FROM rag_documents")}
        assert models == {"old": "text-embedding-ada-002", "new": "text-embedding-3-small"}
        current = VectorStore(db, embedding_model="text-embedding-3-small")
        assert [doc_id for doc_id, _ in await current.query_dense("t_a", "kb", _axis(0), top_k=5)] == ["new"]
        assert await current.other_embedding_models() == {"text-embedding-ada-002": 1}
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_documents_stored_before_the_column_read_as_the_model_configured_at_upgrade(fresh_dsn):
    conn = await asyncpg.connect(fresh_dsn)
    await conn.execute(EARLIER_RAG_DOCUMENTS)
    await conn.execute("INSERT INTO rag_documents (id, tenant_id, namespace, content, embedding) "
                       "VALUES ('kept', 't_a', 'kb', 'stored before', $1::vector)",
                       f"[{','.join(map(str, _axis(0)))}]")
    await conn.close()
    db = await migrated(fresh_dsn)  # the configured model: text-embedding-3-small (the default)
    try:
        pool = await db.get_pool()
        async with pool.acquire() as conn:
            assert await conn.fetchval("SELECT embedding_model FROM rag_documents") == "text-embedding-3-small"
        store = VectorStore(db)
        assert [doc_id for doc_id, _ in await store.query_dense("t_a", "kb", _axis(0), top_k=5)] == ["kept"]
        assert await store.other_embedding_models() == {}
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_the_start_stops_at_its_budget_for_all_tenants_newest_first(fresh_dsn):
    # Every tenant up to its own cap, all at once: 60 tenants of 400 documents took 2.3 GiB at each start.
    db = await migrated(fresh_dsn)
    try:
        for tenant in ("t_old", "t_mid", "t_new"):  # written in this order: t_new's are the newest
            for i in range(3):
                await VectorStore(db).upsert(tenant, "kb", [Document(id=f"d{i}", content=f"policy text {i}")])
        one = _memory_cost(Document(id="d0", content="policy text 0"),
                           _keyword_entry(Document(id="d0", content="policy text 0")))
        restarted = VectorStore(db)
        assert await restarted.warm(max_bytes=4 * one) == 4
        assert sum(restarted._remembered_bytes.values()) <= 4 * one
        assert await _hits(restarted, "t_new", "kb", "policy") == {"d0", "d1", "d2"}
        assert await _hits(restarted, "t_mid", "kb", "policy") == {"d2"}
        assert await _hits(restarted, "t_old", "kb", "policy") == set()
        assert await VectorStore(db).warm(max_bytes=0) == 0  # 0: the start loads none
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_what_the_start_loads_leaves_memory_before_what_was_upserted_since(fresh_dsn):
    db = await migrated(fresh_dsn)
    try:
        for i in range(3):
            await VectorStore(db).upsert("t_a", "kb", [Document(id=f"d{i}", content=f"policy text {i}")])
        restarted = VectorStore(db, max_documents=2)
        restarted._remember("t_a", "kb", [Document(id="new", content="policy upserted since")])
        assert await restarted.warm() == 1  # the cap's one place left, for the newest stored one
        assert await _hits(restarted, "t_a", "kb", "policy") == {"new", "d2"}
        await restarted.upsert("t_a", "kb", [Document(id="newer", content="policy upserted later")])
        assert await _hits(restarted, "t_a", "kb", "policy") == {"new", "newer"}  # d2 was the oldest
    finally:
        await db.close()
