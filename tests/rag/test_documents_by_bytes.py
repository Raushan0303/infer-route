"""Documents are read from Postgres so many bytes at a time, and not only so many rows (SEC-R6-1).

A load asked for 200 rows at once. A document may be 72 KB and more, and one whose metadata holds numbers like 1e308
came back as 1.8 MB: 200 of them were 340 MiB in one answer, for each tenant that searched at the same time.
"""
import gc
import json
import tracemalloc

import asyncpg
import pytest

from app.rag import store as store_module
from app.rag.store import Document, VectorStore
from tests.postgres_server import migrated
from tests.rag.fake_postgres import DocumentTable

KIB, MIB = 1024, 1024 * 1024
BATCH = 64 * KIB


class _Weighed(DocumentTable):
    """The table, which notes what each statement brings: the sizes of its documents, those that came whole."""

    def __init__(self):
        super().__init__()
        self.statements: list[list[int]] = []
        self.then = lambda: None

    def _whole(self, rows: list[dict]) -> list[dict]:
        self.statements.append([row["size"] for row in rows if row["content"] is not None])
        return rows

    def cursor(self, sql, short, *args, prefetch=None):
        rows = super().cursor(sql, short, *args, prefetch=prefetch)

        async def in_batches():
            batch = []
            async for row in rows:
                batch.append(row)
                if len(batch) == prefetch:
                    for one in self._whole(batch):
                        yield one
                    batch = []
            for one in self._whole(batch):
                yield one
        return in_batches()

    async def fetch(self, sql, *args):
        self.then()
        return self._whole(await super().fetch(sql, *args)) if "octet_length" in sql or "unnest" in sql else []

    def put(self, *texts: str) -> None:
        for i, text in enumerate(texts):
            self.rows["t", "faq", f"d{i}"] = (text, {"n": i})


@pytest.fixture
def table(monkeypatch) -> _Weighed:
    monkeypatch.setattr(store_module, "_BATCH_BYTES", BATCH)
    monkeypatch.setattr(store_module, "_BATCH_ROWS", 4)
    monkeypatch.setattr(store_module, "_SHORT_ROW_BYTES", BATCH // 4)
    return _Weighed()


def _word(i: int, size: int) -> str:
    return f"word{i} ".ljust(size, "x")


SIZES = [100, 20 * KIB, 30 * KIB, 40 * KIB, 100, 10 * KIB, 200 * KIB, 16 * KIB, 16 * KIB, 15 * KIB, 60 * KIB, 100]
ONE_LARGER = 200 * KIB  # than a batch: it comes by itself


async def _start(store: VectorStore) -> dict[str, tuple]:
    await store.warm()
    return _in_memory(store)


async def _first_search(store: VectorStore) -> dict[str, tuple]:
    await store.query_bm25("t", "faq", "word1")
    return _in_memory(store)


def _in_memory(store: VectorStore) -> dict[str, tuple]:
    return {i: (doc.content, doc.metadata) for i, doc in store._store["t:faq"].items()}


async def _named(store: VectorStore) -> dict[str, tuple]:
    ids = [f"d{i}" for i in range(len(SIZES))]
    return {doc.id: (doc.content, doc.metadata) async for doc in store.documents("t", "faq", ids)}


@pytest.mark.asyncio
@pytest.mark.parametrize("read", [_start, _first_search, _named])
async def test_no_statement_brings_more_than_a_batch_of_bytes_or_one_larger_document(table, read):
    texts = [_word(i, size) for i, size in enumerate(SIZES)]
    table.put(*texts)
    found = await read(VectorStore(table))
    assert {i: (text, json.loads(metadata)) for i, (text, metadata) in found.items()} == {
        f"d{i}": (text, {"n": i}) for i, text in enumerate(texts)}
    assert all(sum(sizes) <= BATCH or len(sizes) == 1 for sizes in table.statements), table.statements
    assert [sizes[0] > BATCH for sizes in table.statements if len(sizes) == 1].count(True) == 1
    # Short ones come with their size, all in one round trip, and long ones share theirs.
    assert sum(1 for sizes in table.statements if sizes) <= 9


@pytest.mark.asyncio
async def test_short_documents_take_as_many_round_trips_as_by_rows(table):
    table.put(*(_word(i, 100) for i in range(12)))
    await _start(VectorStore(table))
    assert [len(sizes) for sizes in table.statements if sizes] == [4, 4, 4]
    table.statements.clear()
    assert len(await _named(VectorStore(table))) == 12
    assert [len(sizes) for sizes in table.statements] == [12]


@pytest.mark.asyncio
async def test_documents_that_fill_a_batch_to_the_byte_come_together(table):
    table.put(*(_word(i, BATCH // 2 - len(json.dumps({"n": i}))) for i in range(6)))
    assert len(await _named(VectorStore(table))) == 6
    assert [sizes for sizes in table.statements if sizes] == [[BATCH // 2] * 2] * 3


def test_a_batch_is_what_the_operators_guide_says():
    """3 MiB, or one longer document; the text comes with the size up to 15 KB (OPERATIONS.md, Memory of RAG documents)."""
    assert (store_module._BATCH_ROWS, store_module._BATCH_BYTES, store_module._SHORT_ROW_BYTES) == (200, 3_145_728, 15_728)


@pytest.mark.asyncio
async def test_a_document_deleted_between_its_size_and_its_text_is_left_out(table):
    table.put(*(_word(i, 20 * KIB) for i in range(3)))

    def once_its_size_is_known():
        if table.statements:
            table.rows.pop(("t", "faq", "d1"), None)

    table.then = once_its_size_is_known
    assert set(await _named(VectorStore(table))) == {"d0", "d2"}


# -- on a real Postgres ----------------------------------------------------------------------------------------------

LONG_NUMBERS = json.dumps({"x": [1e308] * 5_714})  # 40 KB as it was counted, and 1.8 MB as Postgres writes it


async def _stored_by_an_earlier_release(dsn: str, documents: int) -> None:
    conn = await asyncpg.connect(dsn)
    try:
        await conn.execute("""INSERT INTO rag_documents (id, tenant_id, namespace, content, metadata)
            SELECT 'd' || i, 't', 'faq', 'whale ' || i, $1::jsonb FROM generate_series(1, $2::int) i""", LONG_NUMBERS, documents)
    finally:
        await conn.close()


async def _peak_mib(work) -> float:
    gc.collect()
    tracemalloc.start(1)
    try:
        before = tracemalloc.get_traced_memory()[0]
        await work
        return (tracemalloc.get_traced_memory()[1] - before) / MIB
    finally:
        tracemalloc.stop()


@pytest.mark.asyncio
async def test_a_load_of_long_numbers_holds_its_cap_and_a_batch_or_two(fresh_dsn):
    """60 documents are 106 MB as Postgres writes them, and they were asked for in one answer."""
    db = await migrated(fresh_dsn)
    try:
        await _stored_by_an_earlier_release(fresh_dsn, 60)
        for load in (lambda store: store.warm(), lambda store: store.query_bm25("t", "faq", "whale")):
            store = VectorStore(db, max_bytes=8 * MIB)
            peak = await _peak_mib(load(store))
            assert 2 <= len(store._store["t:faq"]) <= 5 and store._total_bytes <= 8 * MIB
            assert peak < 8 + 4 * 3, peak
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_documents_are_read_from_postgres_whole_and_newest_first_whatever_their_size(fresh_dsn):
    db = await migrated(fresh_dsn)
    try:
        texts = {f"d{i}": _word(i, size) for i, size in enumerate([10, 4 * MIB, 20 * KIB, 2 * MIB, 2 * MIB, 100])}
        for doc_id, text in texts.items():
            await VectorStore(db).upsert("t", "faq", [Document(id=doc_id, content=text, metadata={"of": doc_id})])
        store = VectorStore(db)
        assert {doc.id: (doc.content, json.loads(doc.metadata)) async for doc in store.documents("t", "faq", [*texts, "no"])} == {
            doc_id: (text, {"of": doc_id}) for doc_id, text in texts.items()}
        assert await store.warm() == len(texts)
        assert list(store._remembered["t"]) == [("t:faq", doc_id) for doc_id in texts]  # the newest leave last
        assert _in_memory(store).keys() == texts.keys()
    finally:
        await db.close()
