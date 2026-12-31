"""The in-memory RAG store holds a bounded share of the process per tenant (SEC-G3).

Every upsert is also kept in memory, where keyword search reads it. With
no cap, one tenant's upserts grew the process until it was killed, which
took every tenant down. Past its cap a tenant's oldest documents leave
memory; Postgres keeps them.
"""
import itertools
import string
import tracemalloc

import pytest
from prometheus_client import REGISTRY

from app.core.config import settings
from app.rag import store as store_module
from app.rag.store import Document, UpsertResult, VectorStore
from tests.rag.fake_postgres import DocumentTable
from tests.rag.test_store import _EarlierKeyTable, _UnreachableDatabase


def doc(doc_id: str, text: str = "refunds take five days", embedding=()) -> Document:
    return Document(id=doc_id, content=text, embedding=list(embedding))


async def keyword_hits(store: VectorStore, tenant: str, namespace: str = "faq") -> set[str]:
    return {doc_id for doc_id, _ in await store.query_bm25(tenant, namespace, "refunds", top_k=100)}


def forgotten(tenant: str) -> float:
    return REGISTRY.get_sample_value("inferroute_rag_documents_forgotten_total", {"tenant_id": tenant}) or 0.0


@pytest.mark.asyncio
async def test_past_its_document_cap_a_tenant_s_oldest_documents_leave_memory():
    store = VectorStore(_UnreachableDatabase(), max_documents=3)
    before = forgotten("tenant-cap-docs")
    for i in range(5):
        await store.upsert("tenant-cap-docs", "faq", [doc(f"d{i}")])
    assert await keyword_hits(store, "tenant-cap-docs") == {"d2", "d3", "d4"}
    assert await store.get_document("tenant-cap-docs", "faq", "d0") is None
    assert forgotten("tenant-cap-docs") - before == 2


async def remembered_bytes(document: Document) -> int:
    """What one document counts against its tenant's byte cap, alone in a store."""
    store = VectorStore(_UnreachableDatabase())
    await store.upsert("tenant-sizing", "faq", [document])
    return store._remembered_bytes["tenant-sizing"]


@pytest.mark.asyncio
async def test_the_byte_cap_counts_text_and_embeddings_across_namespaces():
    one = doc("x", "refunds " * 100, embedding=[0.1] * 100)
    cost = await remembered_bytes(doc("x", one.content, one.embedding))
    store = VectorStore(_UnreachableDatabase(), max_bytes=2 * cost + cost // 2)  # room for two
    await store.upsert("tenant-cap-bytes", "faq", [doc("a", one.content, one.embedding)])
    await store.upsert("tenant-cap-bytes", "kb", [doc("b", one.content, one.embedding)])
    await store.upsert("tenant-cap-bytes", "kb", [doc("c", one.content, one.embedding)])
    assert await keyword_hits(store, "tenant-cap-bytes", "faq") == set()
    assert await keyword_hits(store, "tenant-cap-bytes", "kb") == {"b", "c"}
    # A namespace left empty is gone, not an empty entry kept for good.
    assert await store.list_namespaces("tenant-cap-bytes") == ["kb"]


@pytest.mark.asyncio
async def test_one_tenant_s_upserts_never_push_out_another_s_documents():
    store = VectorStore(_UnreachableDatabase(), max_documents=2)
    await store.upsert("quiet", "faq", [doc("q1")])
    await store.upsert("noisy", "faq", [doc(f"n{i}") for i in range(50)])
    assert await keyword_hits(store, "quiet") == {"q1"}
    assert len(await keyword_hits(store, "noisy")) == 2


@pytest.mark.asyncio
async def test_upserting_an_id_again_counts_it_once_and_makes_it_the_newest():
    store = VectorStore(_UnreachableDatabase(), max_documents=2)
    await store.upsert("tenant-cap-again", "faq", [doc("a"), doc("b")])
    await store.upsert("tenant-cap-again", "faq", [doc("a", "refunds take six days")])
    assert await keyword_hits(store, "tenant-cap-again") == {"a", "b"}
    await store.upsert("tenant-cap-again", "faq", [doc("c")])
    assert await keyword_hits(store, "tenant-cap-again") == {"a", "c"}  # b was the oldest
    order = store._remembered["tenant-cap-again"]
    assert sum(order.values()) == store._remembered_bytes["tenant-cap-again"] == store._total_bytes


@pytest.mark.asyncio
async def test_a_tenant_may_fill_its_caps_to_the_last_byte_and_the_process_too():
    cost = await remembered_bytes(doc("a"))
    store = VectorStore(_UnreachableDatabase(), max_bytes=3 * cost, max_documents=3)
    await store.upsert("t", "faq", [doc("a"), doc("b"), doc("c")])
    assert await keyword_hits(store, "t") == {"a", "b", "c"}
    store._max_total_bytes = 3 * cost
    store._push_out_past_the_total()
    assert await keyword_hits(store, "t") == {"a", "b", "c"}
    store._max_total_bytes -= 1  # now it is cut back to nine tenths: one of the three leaves
    store._push_out_past_the_total()
    assert await keyword_hits(store, "t") == {"b", "c"}


@pytest.mark.asyncio
@pytest.mark.parametrize("short_by, left", [(0, 9), (1, 8)])
async def test_a_full_memory_lets_go_of_no_more_than_it_must(short_by, left, caplog):
    cost = await remembered_bytes(doc("a"))
    store = VectorStore(_UnreachableDatabase(), max_total_bytes=10 * cost - short_by)  # nine tenths are nine, or not quite
    await store.upsert("t", "faq", [doc(name) for name in "abcdef"])
    await store.upsert("u", "faq", [doc(name) for name in "ghijk"])
    assert len(store._store["t:faq"]) + len(store._store["u:faq"]) == left
    assert f"{11 - left} documents of 1 tenants left it, {11 - left} of them held nowhere else" in caplog.text


@pytest.mark.asyncio
async def test_an_upsert_is_a_use_of_the_tenant_s_documents():
    store = VectorStore(_UnreachableDatabase(), max_total_bytes=await remembered_bytes(doc("a")) * 7 // 2)
    for tenant, doc_id in (("t-a", "a"), ("t-b", "b"), ("t-a", "a"), ("t-c", "c"), ("t-d", "d")):
        await store.upsert(tenant, "faq", [doc(doc_id)])
    assert "t-b" not in store._remembered and "t-a" in store._remembered


def test_the_caps_default_to_the_settings(monkeypatch):
    # Literals, not settings itself, in the assert: a failing assert prints
    # what it compared, and Settings' repr holds the keys it was given.
    monkeypatch.setattr(settings, "rag_memory_max_documents_per_tenant", 7)
    monkeypatch.setattr(settings, "rag_memory_max_bytes_per_tenant", 7000)
    store = VectorStore(_UnreachableDatabase())
    assert (store._max_documents, store._max_bytes) == (7, 7000)


# Each shape is 32 documents of about 64 KiB to 1 MiB of what one field
# holds, against a 2 MiB cap: everything a caller sends that the store keeps
# must count, whatever field it is in.
_CAP = 2 * 1024 * 1024
_SHORT_WORDS = " ".join("".join(letters) for letters in itertools.product(string.ascii_lowercase, repeat=3))
_SHAPES = {
    "large-metadata": lambda i: Document(id=f"d{i}", content="refunds", metadata={"blob": f"{i}" + "m" * 2**17}),
    "many-small-metadata-objects": lambda i: Document(id=f"d{i}", content="refunds",
                                                      metadata={"rows": [{} for _ in range(1000)]}),
    "long-id": lambda i: Document(id=f"{i}-" + "i" * 2**17, content="refunds"),
    "many-short-distinct-words": lambda i: Document(id=f"d{i}", content=_SHORT_WORDS[:16 * 1024]),
    "embedding": lambda i: Document(id=f"d{i}", content="refunds", embedding=[i + j / 2**14 for j in range(2**14)]),
}


async def _refused(*_) -> bool:
    return False


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", _SHAPES)
async def test_the_byte_cap_bounds_the_memory_really_held(shape):
    # A reachable Postgres: a logged failure would keep the batch alive
    # through the exception's traceback, in pytest's log capture.
    store = VectorStore(_EarlierKeyTable(taken=set()), max_bytes=_CAP)
    if shape == "embedding":  # memory keeps the vectors of what Postgres did not take, and only those
        store._persist = _refused
    tracemalloc.start()
    try:
        before = tracemalloc.take_snapshot()
        for i in range(32):
            await store.upsert("tenant-cap-held", "faq", [_SHAPES[shape](i)])
        after = tracemalloc.take_snapshot()
    finally:
        tracemalloc.stop()
    held = sum(stat.size_diff for stat in after.compare_to(before, "filename"))
    counted = store._remembered_bytes["tenant-cap-held"]
    assert counted <= _CAP
    # What the store counts is what it holds: never far below it, so the cap
    # bounds memory, not an estimate of part of it.
    assert held <= 1.1 * counted


# -- all tenants' documents together ----------------------------------------------


async def _tenants_with_documents(store: VectorStore, tenants: list[str], per_tenant: int = 10) -> None:
    for tenant in tenants:
        await store.upsert(tenant, "faq", [doc(f"{tenant}-{i}") for i in range(per_tenant)])


async def _room_for(documents: int) -> int:
    return documents * await remembered_bytes(doc("tenant-0-0"))


@pytest.mark.asyncio
async def test_all_tenants_documents_together_have_one_limit_and_the_least_used_leave_first():
    """16 tenants of 1,300 ordinary documents, each within its own caps, took 2 GiB of a 1 GiB container."""
    limit = await _room_for(45)
    store = VectorStore(_UnreachableDatabase(), max_total_bytes=limit)
    tenants = [f"tenant-{i}" for i in range(4)]
    await _tenants_with_documents(store, tenants)
    assert await keyword_hits(store, tenants[0]) == {f"tenant-0-{i}" for i in range(10)}  # all fit; and it is in use
    before = forgotten(tenants[1])
    await _tenants_with_documents(store, ["tenant-9"])
    assert store._total_bytes == sum(store._remembered_bytes.values()) <= limit
    left = {tenant: await keyword_hits(store, tenant) for tenant in [*tenants, "tenant-9"]}
    assert {tenant for tenant in left if len(left[tenant]) < 10} == {tenants[1]}  # it used its own longest ago
    assert left[tenants[1]] == {f"tenant-1-{i}" for i in range(10 - len(left[tenants[1]]), 10)}
    assert forgotten(tenants[1]) - before == 10 - len(left[tenants[1]]) > 0


@pytest.mark.asyncio
async def test_what_postgres_has_leaves_before_what_only_this_process_holds():
    store = VectorStore(_EarlierKeyTable(taken=set()), max_total_bytes=await _room_for(25))
    persist = store._persist
    store._persist = _refused  # Postgres is away for these
    await _tenants_with_documents(store, ["tenant-only-here"])
    store._persist = persist
    await _tenants_with_documents(store, ["tenant-stored", "tenant-stored-too"])
    assert len(store._store["tenant-only-here:faq"]) == 10
    assert len(store._store.get("tenant-stored:faq", {})) < 10


@pytest.mark.asyncio
async def test_memory_keeps_a_vector_only_while_postgres_does_not_have_it():
    store = VectorStore(_EarlierKeyTable(taken=set()))
    await store.upsert("t", "faq", [doc("stored", embedding=[0.5] * 1536)])
    store._persist = _refused
    await store.upsert("t", "faq", [doc("only-here", embedding=[0.5] * 1536)])
    held = store._store["t:faq"]
    assert (len(held["stored"].embedding), len(held["only-here"].embedding)) == (0, 1536)
    assert store._remembered["t"]["t:faq", "only-here"] < 8 * 1024  # 49 KiB as Python floats
    assert await store.query_dense("t", "faq", [0.5] * 1536) == [("only-here", pytest.approx(1.0))]


@pytest.mark.asyncio
async def test_without_postgres_an_upsert_says_how_many_documents_memory_had_room_for():
    store = VectorStore(_UnreachableDatabase(), max_documents=3)
    batch = [doc(f"d{i}") for i in range(5)]
    assert await store.upsert("tenant-honest", "faq", batch) == UpsertResult(count=3, persisted=False)


class _WhileItIsRead(DocumentTable):
    """The table, where `then` happens once the third row has been read and kept: each row says it fills a batch."""

    def then(self):
        raise NotImplementedError

    def _read(self, key, short=None):
        return super()._read(key, short) | {"size": store_module._BATCH_BYTES}

    def cursor(self, sql, *args, prefetch=None):
        rows = super().cursor(sql, *args, prefetch=prefetch)

        async def with_an_event():
            read = 0
            async for row in rows:
                yield row
                read += 1
                if read == 4:  # which sent the third on its way
                    self.then()
        return with_an_event()


@pytest.mark.asyncio
async def test_a_tenant_deleted_while_a_search_loads_its_documents_leaves_none_in_memory():
    table = _WhileItIsRead()
    await VectorStore(table).upsert("t", "faq", [doc(f"d{i}") for i in range(10)])
    store = VectorStore(table)  # another instance, or this one after a restart

    def deleted():
        table.rows = {}
        assert store.forget_tenant("t") == 3

    table.then = deleted
    await keyword_hits(store, "t")
    assert (store._store, store._bm25_index, store._total_bytes) == ({}, {}, 0)
    assert await keyword_hits(store, "t") == set()


@pytest.mark.asyncio
async def test_a_tenant_deleted_during_the_start_leaves_none_in_memory_and_takes_no_other_s():
    table = _WhileItIsRead()
    for tenant in ("t", "other"):
        await VectorStore(table).upsert(tenant, "faq", [doc(f"d{i}") for i in range(10)])
    store = VectorStore(table)
    table.then = lambda: store.forget_tenant("t")
    assert await store.warm() == 3 + 10
    assert set(store._store) == {"other:faq"} and store._whole == {"other"}


@pytest.mark.asyncio
async def test_a_load_that_has_lost_a_part_to_others_keeps_no_more_and_its_search_still_finds_all():
    table = _WhileItIsRead()
    await VectorStore(table).upsert("t", "faq", [doc(f"d{i}") for i in range(10)])
    store = VectorStore(table, max_bytes=await _room_for(8))

    def pushed_out():
        store._max_total_bytes, limit = 1, store._max_total_bytes
        store._push_out_past_the_total()
        store._max_total_bytes = limit

    table.then = pushed_out
    found = await keyword_hits(store, "t")
    assert store._store == {} and store._whole == set()  # what it went on to keep would push out what others load
    table.then = lambda: None
    assert found == await keyword_hits(VectorStore(table, max_bytes=await _room_for(8)), "t")
    assert found == {f"d{i}" for i in range(len(found))} and 3 < len(found) < 10  # all that it may have in memory


@pytest.mark.asyncio
async def test_equal_matches_come_in_the_same_order_however_they_were_loaded():
    store = VectorStore(_UnreachableDatabase())
    await store.upsert("t", "faq", [doc("b"), doc("c"), doc("a")])
    assert [doc_id for doc_id, _ in await store.query_bm25("t", "faq", "refunds", top_k=2)] == ["a", "b"]


@pytest.mark.asyncio
async def test_a_deleted_tenant_leaves_nothing_in_memory_and_takes_nothing_of_another_s():
    store = VectorStore(_UnreachableDatabase())
    await store.upsert("t", "faq", [doc("a")])
    await store.upsert("t-2", "faq", [doc("a")])
    for tenant in ("t", "t-2"):
        await store.recheck_unpersisted(tenant, "faq")
    assert store.forget_tenant("t") == 1 and store.forget_tenant("t") == 0
    assert list(store._store) == list(store._bm25_index) == list(store._rechecked_at) == ["t-2:faq"]
    assert list(store._remembered) == ["t-2"]
    assert store._total_bytes == store._remembered_bytes.total() == sum(store._remembered["t-2"].values()) > 0
