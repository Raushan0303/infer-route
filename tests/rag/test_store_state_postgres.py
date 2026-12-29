"""What rag_documents keeps beyond one process: the keyword index's start (OP-04) and each vector's model (X-RAG-EMBED-MODEL).

Skipped unless INFERROUTE_TEST_POSTGRES_DSN names a throwaway server with pgvector (tests/postgres_server.py).
"""
import asyncio
import random

import asyncpg
import pytest

from app.core.connection_share import PoolBusy
from app.core.config import settings
from app.rag.degraded import watching_searches
from app.rag.store import Document, VectorStore, _as_remembered, _keyword_entry, _memory_cost, _Pauses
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
        assert await _hits(restarted, "t_a", "kb", "refunds") == {"a1"}  # before the start has loaded anything
        restarted = VectorStore(db)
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
        await restarted._remember("t_a", "kb", [Document(id="d1", content="the newer text")])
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
        doc = Document(id="d0", content="policy text 0")
        _as_remembered(doc)
        one = _memory_cost(doc, _keyword_entry(doc))
        restarted = VectorStore(db)
        assert await restarted.warm(max_bytes=4 * one) == 4
        assert sum(restarted._remembered_bytes.values()) <= 4 * one
        assert set(restarted._store["t_new:kb"]) == {"d0", "d1", "d2"} and set(restarted._store["t_mid:kb"]) == {"d2"}
        for tenant in ("t_new", "t_mid", "t_old"):  # what the budget left out is loaded when its tenant searches
            assert await _hits(restarted, tenant, "kb", "policy") == {"d0", "d1", "d2"}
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
        await restarted._remember("t_a", "kb", [Document(id="new", content="policy upserted since")])
        assert await restarted.warm() == 1  # the cap's one place left, for the newest stored one
        assert await _hits(restarted, "t_a", "kb", "policy") == {"new", "d2"}
        await restarted.upsert("t_a", "kb", [Document(id="newer", content="policy upserted later")])
        assert await _hits(restarted, "t_a", "kb", "policy") == {"new", "newer"}  # d2 was the oldest
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_a_tenant_whose_documents_were_pushed_out_is_answered_as_before(fresh_dsn, caplog):
    """More tenants than memory has room for: each finds, by the words too, what it found with room for all."""
    db = await migrated(fresh_dsn)
    try:
        ample, small = VectorStore(db), VectorStore(db, max_total_bytes=64 * 1024)
        tenants = [f"t_{i}" for i in range(12)]
        for tenant in tenants:
            batch = [Document(id=f"d{i}", content=f"policy {tenant} " + "refund " * (i % 5 + 1)) for i in range(10)]
            for store in (ample, small):
                assert (await store.upsert(tenant, "kb", batch)).persisted
        assert small._total_bytes <= 64 * 1024 < ample._total_bytes / 1.5
        assert len(small._store.get("t_0:kb", {})) < 10
        for tenant in tenants:
            several = await asyncio.gather(*(small.query_bm25(tenant, "kb", "refund policy") for _ in range(3)))
            assert several == [await ample.query_bm25(tenant, "kb", "refund policy")] * 3
            assert (await small.get_document(tenant, "kb", "d1")).content == f"policy {tenant} refund refund "
            assert small._total_bytes <= 64 * 1024
        assert "0 of them held nowhere else" in caplog.text
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_a_tenant_s_documents_are_loaded_once_and_within_its_caps(fresh_dsn, monkeypatch):
    db = await migrated(fresh_dsn)
    try:
        # Of one size, so that the cap in bytes has room for three of them.
        await VectorStore(db).upsert("t_a", "kb", [Document(id=f"d{i}", content="policy") for i in range(5)])
        doc = Document(id="d0", content="policy")
        _as_remembered(doc)
        store = VectorStore(db, max_bytes=3 * _memory_cost(doc, _keyword_entry(doc)))
        loads, points, load = [], 0, store._load

        async def counted(*args, **kwargs):
            loads.append(args)
            return await load(*args, **kwargs)

        async def point(self):
            nonlocal points
            points += 1

        monkeypatch.setattr(store, "_load", counted)
        monkeypatch.setattr(_Pauses, "point", point)
        assert await _hits(store, "t_a", "kb", "nothing") == set()
        # A pause for each document read (the fourth finds no room, and the load ends), noted from memory, and scored.
        assert points == 4 + 3 + 3
        assert len(store._store["t_a:kb"]) == 3
        assert await _hits(store, "t_a", "kb", "policy") == set(store._store["t_a:kb"])
        assert len(loads) == 1 and store._loads == []
        # The start loads every tenant's, and of each no more than its cap has room for.
        assert await VectorStore(db, max_bytes=store._max_bytes).warm() == 3
        # The room for the start's load is what is free of a full memory's nine tenths, and with none it asks nobody.
        full = VectorStore(None, max_total_bytes=1000)
        full._total_bytes = 900
        assert await full.warm() == 0
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_what_leaves_while_it_is_loaded_is_loaded_again(fresh_dsn, monkeypatch):
    db = await migrated(fresh_dsn)
    try:
        await VectorStore(db).upsert("t_a", "kb", [Document(id=f"d{i}", content="policy") for i in range(5)])
        store = VectorStore(db)
        load = store._load

        async def then_pushed_out(*args, **kwargs):
            found = await load(*args, **kwargs)
            store._max_total_bytes, limit = 1, store._max_total_bytes
            store._push_out_past_the_total()
            store._max_total_bytes = limit
            return found

        monkeypatch.setattr(store, "_load", then_pushed_out)
        everything = {f"d{i}" for i in range(5)}
        assert await _hits(store, "t_a", "kb", "policy") == everything  # the search noted them as they came by
        assert not store._store
        monkeypatch.setattr(store, "_load", load)
        assert await _hits(store, "t_a", "kb", "policy") == everything and len(store._store["t_a:kb"]) == 5
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_tenants_that_search_at_once_and_do_not_fit_together_each_find_all_of_theirs(fresh_dsn):
    """Eight tenants whose documents are four times what memory holds: 27 of 32 answers were a part, and none said so."""
    db = await migrated(fresh_dsn)
    try:
        ample, tenants = VectorStore(db), [f"t_{i}" for i in range(8)]
        for tenant in tenants:
            await ample.upsert(tenant, "kb", [Document(id=f"d{i}", content=f"refund {tenant} " + "word " * (i % 7) + "text" * 100)
                                              for i in range(120)])
        small = VectorStore(db, max_total_bytes=ample._total_bytes // 4)  # room for any two of them, nearly
        expected = [await ample.query_bm25(tenant, "kb", "refund word", top_k=1000) for tenant in tenants]
        assert {len(found) for found in expected} == {120}
        for _ in range(3):
            with watching_searches() as search:
                found = await asyncio.gather(*(small.query_bm25(tenant, "kb", "refund word", top_k=1000) for tenant in tenants))
            assert found == expected and not search.degraded
            assert small._total_bytes <= small._max_total_bytes
    finally:
        await db.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("cut", ["in the commit", "while memory takes them"])
async def test_an_upsert_cut_off_after_its_commit_is_found_whole_by_the_next_search(fresh_dsn, monkeypatch, cut):
    """Its deadline ended it: memory had the first of its documents, was held to have all, and was never put right.

    Whether an upsert cut off in its COMMIT was stored is not known, so a document that only memory has stays then."""
    db = await migrated(fresh_dsn)
    try:
        store = VectorStore(db)
        await store.upsert("t_a", "kb", [Document(id=f"d{i}", content="the older policy") for i in range(3)])
        assert await _hits(store, "t_a", "kb", "older") == {"d0", "d1", "d2"}  # all here, from now on
        store._store["t_a:kb"]["d2"].persisted = False  # as one that Postgres did not take
        persist, remember = store._persist, store._remember

        async def persisted_and_cut(*args):
            await persist(*args)
            raise asyncio.CancelledError

        async def remembered_and_cut(tenant, namespace, documents):
            await remember(tenant, namespace, documents[:1])
            raise asyncio.CancelledError

        monkeypatch.setattr(store, *(("_persist", persisted_and_cut) if cut == "in the commit"
                                     else ("_remember", remembered_and_cut)))
        with pytest.raises(asyncio.CancelledError):
            await store.upsert("t_a", "kb", [Document(id=f"d{i}", content="the newer policy") for i in range(1, 5)])
        only_here = {"d2"} if cut == "in the commit" else set()
        assert await _hits(store, "t_a", "kb", "newer") == {"d1", "d2", "d3", "d4"} - only_here
        assert await _hits(store, "t_a", "kb", "older") == {"d0"} | only_here
        assert store._total_bytes == sum(sum(costs.values()) for costs in store._remembered.values())
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_after_any_mix_of_upserts_searches_and_cuts_a_search_finds_what_postgres_has(fresh_dsn):
    """A few seeds of the review's random run. What is cut, and where, is the machine's; what must hold after it is not."""
    db = await migrated(fresh_dsn)
    try:
        for seed in range(6):
            rng = random.Random(seed)
            store = VectorStore(db, max_total_bytes=600_000)
            tenants = [f"s{seed}-{i}" for i in range(4)]

            async def one_call(rng=rng, store=store, tenants=tenants):
                tenant = rng.choice(tenants)
                try:
                    async with asyncio.timeout(rng.choice((0.001, 0.004, 0.02, 60, 60))):
                        if rng.random() < 0.6:
                            await store.query_bm25(tenant, "kb", "common")
                        else:
                            await store.upsert(tenant, "kb", [
                                Document(id=str(rng.randrange(40)), content=f"common {rng.random()} " + "word " * 300)
                                for _ in range(rng.randrange(1, 30))])
                except (TimeoutError, PoolBusy):
                    pass

            calls = []
            for _ in range(80):
                calls.append(asyncio.create_task(one_call()))
                await asyncio.sleep(rng.choice((0, 0, 0.002)))
            await asyncio.gather(*calls)
            async with (await db.get_pool()).acquire() as conn:
                rows = {tenant: {row["id"]: row["content"] for row in await conn.fetch(
                    "SELECT id, content FROM rag_documents WHERE tenant_id = $1", tenant)} for tenant in tenants}
            found = await asyncio.gather(*(store.query_bm25(tenant, "kb", "common", top_k=100) for tenant in tenants))
            assert [{doc_id for doc_id, _ in hits} for hits in found] == [rows[tenant].keys() for tenant in tenants]
            for tenant in tenants:
                held = store._store.get(f"{tenant}:kb", {})
                assert {doc_id: doc.content for doc_id, doc in held.items()}.items() <= rows[tenant].items()
            assert store._total_bytes == sum(sum(costs.values()) for costs in store._remembered.values())
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_the_namespaces_of_a_tenant_come_from_postgres_and_from_memory_while_it_is_away(fresh_dsn):
    db = await migrated(fresh_dsn)
    try:
        here, elsewhere = VectorStore(db), VectorStore(db)
        await here.upsert("t_a", "faq", [Document(id="1", content="here")])
        await elsewhere.upsert("t_a", "team:kb", [Document(id="1", content="on another instance")])
        await elsewhere.upsert("t_b", "other", [Document(id="1", content="another tenant's")])
        assert sorted(await here.list_namespaces("t_a")) == ["faq", "team:kb"]
    finally:
        await db.close()
    assert await here.list_namespaces("t_a") == ["faq"]
    assert await elsewhere.list_namespaces("t_a") == ["team:kb"]


@pytest.mark.asyncio
async def test_dense_search_in_postgres_gives_the_nearest_and_as_many_as_asked_for(fresh_dsn):
    db = await migrated(fresh_dsn)
    try:
        store = VectorStore(db)
        documents = [Document(id=f"d{i}", content="x", embedding=[1.0, i / 10] + [0.0] * (settings.rag_embedding_dim - 2))
                     for i in range(settings.rag_top_k + 1)]
        await store.upsert("t_a", "kb", documents[::-1])
        nearest = [doc.id for doc in documents]
        assert [doc_id for doc_id, _ in await store.query_dense("t_a", "kb", _axis(0), top_k=2)] == nearest[:2]
        assert [doc_id for doc_id, _ in await store.query_dense("t_a", "kb", _axis(0))] == nearest[:settings.rag_top_k]
    finally:
        await db.close()
