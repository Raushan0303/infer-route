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
from app.rag.store import Document, VectorStore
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
    "embedding": lambda i: Document(id=f"d{i}", content="refunds", embedding=[i + j / 2048 for j in range(2048)]),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", _SHAPES)
async def test_the_byte_cap_bounds_the_memory_really_held(shape):
    # A reachable Postgres: a logged failure would keep the batch alive
    # through the exception's traceback, in pytest's log capture.
    store = VectorStore(_EarlierKeyTable(taken=set()), max_bytes=_CAP)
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
