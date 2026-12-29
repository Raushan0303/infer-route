"""What one tenant may store of RAG documents, on a real Postgres (SEC-T1), and that it can delete them (SEC-T2).

43 upserts of one tenant took 387 MiB of the disk every tenant shares, in 11 s and for $0.0003.

Skipped without INFERROUTE_TEST_POSTGRES_DSN (tests/postgres_server.py).
"""
import asyncio
import base64
import os
import random

import asyncpg
import pytest
import pytest_asyncio

from app.auth.tenant_data import delete_tenant_rows
from app.core import tenant_storage
from app.core.connection_share import PoolBusy
from app.core.database import MIGRATIONS, RAG_STORED_BYTES_SQL, Database
from app.core.tenant_storage import StorageFull, WrittenTooMuch
from app.rag import store as store_module
from app.rag.store import RAG_STORE, Document, VectorStore
from tests.postgres_server import migrated

TENANT = "t_53af5b3d1330387f"
HOUR = "interval '1 hour'"


def _random_text(length: int) -> str:
    """Text Postgres cannot pack much, so that what it takes is what was sent."""
    return base64.b64encode(os.urandom(length)).decode()[:length]


def _documents(*ids: str, text: str = "a", vector: bool = False) -> list[Document]:
    return [Document(id=doc_id, content=text, embedding=[random.random() for _ in range(1536)] if vector else [])
            for doc_id in ids]


def _size(doc: Document, namespace: str = "kb") -> int:
    return store_module._stored_bytes(TENANT, namespace, doc, with_vector=len(doc.embedding) > 0)


SMALL = _size(Document(id="1", content="a"))


@pytest_asyncio.fixture
async def db(fresh_dsn):
    database = await migrated(fresh_dsn)
    yield database
    await database.close()


@pytest_asyncio.fixture
async def conn(db, fresh_dsn):
    connection = await asyncpg.connect(fresh_dsn)
    yield connection
    await connection.close()


async def _held(conn, tenant: str = TENANT) -> tuple[int, int]:
    """The tenant's count, and the sum over its rows: the same, whenever no write is under way."""
    count = await conn.fetchval("SELECT bytes FROM tenant_storage WHERE tenant_id = $1 AND store = 'rag'", tenant)
    return count, int(await conn.fetchval(RAG_STORE.count_sql, tenant))


async def _texts(conn, tenant: str = TENANT) -> dict[str, str]:
    return dict(await conn.fetch("SELECT id, content FROM rag_documents WHERE tenant_id = $1", tenant))


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", ["vector", "tiny", "long names", "row of 1.6 KB", "just over a piece", "metadata",
                                   "numbers"])
async def test_a_document_counts_for_no_less_than_the_table_grows_by(db, conn, shape):
    """Text and metadata are counted as they came; Postgres may pack them, and then takes less."""
    make = {
        "vector": lambda i: _documents(f"doc-{i}", text="refunds take five days", vector=True)[0],
        "tiny": lambda i: Document(id=str(i), content="a"),
        "long names": lambda i: Document(id=f"{_random_text(100)}{i}", content="a"),
        "row of 1.6 KB": lambda i: Document(id=str(i), content=_random_text(1600)),
        "just over a piece": lambda i: Document(id=str(i), content=_random_text(2100)),
        "metadata": lambda i: Document(id=str(i), content="a", metadata={"x": _random_text(28_000)}),
        "numbers": lambda i: Document(id=str(i), content="a", metadata={"x": [random.random() for _ in range(1000)]}),
    }[shape]
    before = await conn.fetchval("SELECT pg_total_relation_size('rag_documents')")
    order = random.sample(range(600), 600)  # as ids come, and not as an index likes them best
    for start in range(0, 600, 200):
        assert (await VectorStore(db).upsert(TENANT, "kb", [make(i) for i in order[start:start + 200]])).persisted
    grown = await conn.fetchval("SELECT pg_total_relation_size('rag_documents')") - before

    counted, summed = await _held(conn)
    assert counted == summed >= grown
    if shape in ("vector", "metadata"):  # where the bytes are, it is no guess
        assert counted < 1.15 * grown
    # A row an earlier release wrote has no size of its own; what the row says of itself is as good.
    await conn.execute("UPDATE rag_documents SET stored_bytes = NULL")
    assert (await _held(conn))[1] >= grown


@pytest.mark.asyncio
async def test_a_tenant_s_upserts_in_several_processes_stop_at_its_limit_together(db, conn, fresh_dsn, monkeypatch):
    """Each process has a pool, and so an order, of its own: the count's row in Postgres is what they share."""
    hold = tenant_storage.hold

    async def hold_and_pause(*args) -> tenant_storage.Held:
        held = await hold(*args)
        await asyncio.sleep(0.05)  # so that every other write which does not wait for this one reads the same count
        return held

    monkeypatch.setattr(tenant_storage, "hold", hold_and_pause)
    others = [Database() for _ in range(3)]
    for other in others:
        await other.connect(fresh_dsn, 1, 5)
    stores = [VectorStore(database) for database in (db, *others)]
    batch = 10 * SMALL
    limit = 3 * batch + 9 * SMALL + 10 * 40  # room for three, not for four
    try:
        await stores[0].upsert(TENANT, "kb", _documents(*(f"z{n}" for n in range(10))), max_stored_bytes=limit)
        ended = await asyncio.gather(*[
            stores[i % 4].upsert(TENANT, "kb", _documents(*(f"{chr(97 + i)}{n}" for n in range(10))),
                                 max_stored_bytes=limit)
            for i in range(12)], return_exceptions=True)
        # Another tenant has a limit of its own.
        assert (await stores[1].upsert("t_other", "kb", _documents("1"), max_stored_bytes=2 * SMALL)).persisted
    finally:
        for other in others:
            await other.close()
    refused = [end for end in ended if isinstance(end, Exception)]
    assert {type(end) for end in refused} == {StorageFull} and len(refused) == 12 - 2
    assert len(await _texts(conn)) == 30
    counted, summed = await _held(conn)
    assert counted == summed <= limit


@pytest.mark.asyncio
async def test_a_replaced_document_counts_for_the_difference(db, conn):
    store, limit = VectorStore(db), _size(Document(id="1", content="x" * 1000)) + SMALL
    await store.upsert(TENANT, "kb", _documents("1", text="x" * 1000), max_stored_bytes=limit)
    await store.upsert(TENANT, "kb", _documents("2"), max_stored_bytes=limit)  # full, to the byte
    assert await _held(conn) == (limit, limit)

    await store.upsert(TENANT, "kb", _documents("1", text="y" * 1000), max_stored_bytes=limit * 9)
    with pytest.raises(StorageFull) as full:
        await store.upsert(TENANT, "kb", _documents("1", text="y" * 1100), max_stored_bytes=limit)
    assert (full.value.limit, full.value.used, full.value.needed) == (limit, limit, 107)
    # The same id in another namespace is another document.
    with pytest.raises(StorageFull):
        await store.upsert(TENANT, "other", _documents("1"), max_stored_bytes=limit)
    assert await _texts(conn) == {"1": "y" * 1000, "2": "a"}
    assert await _held(conn) == (limit, limit)

    await store.upsert(TENANT, "kb", _documents("1", text="z" * 100), max_stored_bytes=limit * 9)
    assert await _held(conn) == (limit - 963, limit - 963)


@pytest.mark.asyncio
async def test_a_tenant_past_a_limit_that_was_lowered_can_still_correct_and_delete(db, conn):
    store = VectorStore(db)
    await store.upsert(TENANT, "kb", _documents("1", "2", "3", text="wrong"))
    await conn.execute("UPDATE tenant_storage SET written = 0")
    await store.upsert(TENANT, "kb", _documents("1", text="right"), max_stored_bytes=SMALL)
    with pytest.raises(StorageFull):
        await store.upsert(TENANT, "kb", _documents("4"), max_stored_bytes=SMALL)
    assert await store.delete(TENANT, "kb", ["2", "3"], max_stored_bytes=SMALL) == 2
    assert await _texts(conn) == {"1": "right"}


@pytest.mark.asyncio
async def test_documents_replaced_again_and_again_are_held_to_the_limit_an_hour(db, conn):
    """What is replaced keeps its room until autovacuum has been there: 17 MiB of documents took 1.4 GiB in 80 s."""
    store, limit = VectorStore(db), 10 * SMALL + SMALL // 2
    for _ in range(10):
        await store.upsert(TENANT, "kb", _documents("1"), max_stored_bytes=limit)
    with pytest.raises(WrittenTooMuch) as refused:
        await store.upsert(TENANT, "kb", _documents("1"), max_stored_bytes=limit)
    # Half a document too much, of the ten and a half an hour gives: 172 s, less what the test itself took.
    assert 60 < refused.value.retry_after_s <= 172

    await conn.execute("UPDATE tenant_storage SET written_at = written_at - $1 * interval '1 second'",
                       refused.value.retry_after_s)
    await store.upsert(TENANT, "kb", _documents("1"), max_stored_bytes=limit)
    with pytest.raises(WrittenTooMuch):
        await store.upsert(TENANT, "kb", _documents("1"), max_stored_bytes=limit)
    await conn.execute(f"UPDATE tenant_storage SET written_at = written_at - {HOUR}")
    for _ in range(10):  # an hour later it may write it all again
        await store.upsert(TENANT, "kb", _documents("1"), max_stored_bytes=limit)
    # A deletion is no such write: a tenant can always make room.
    assert await store.delete(TENANT, "kb", ["1"], max_stored_bytes=limit) == 1


@pytest.mark.asyncio
async def test_a_batch_larger_than_the_hourly_limit_passes_when_nothing_was_written_before_it(db, conn):
    """Else the documents of a tenant past a lowered limit could never be replaced in one batch."""
    store = VectorStore(db)
    await store.upsert(TENANT, "kb", _documents("1", "2", "3"))
    await conn.execute("UPDATE tenant_storage SET written = 0")
    assert (await store.upsert(TENANT, "kb", _documents("1", "2", "3", text="b"), max_stored_bytes=SMALL)).persisted


@pytest.mark.asyncio
async def test_the_look_before_the_embeddings_says_what_the_upsert_would(db, conn):
    store, limit = VectorStore(db), 3 * SMALL
    await store.upsert(TENANT, "kb", _documents("1", "2"), max_stored_bytes=limit)

    async def look(*ids: str, with_vectors: bool = False) -> None:
        await store.refuse_past_limit(TENANT, "kb", _documents(*ids), with_vectors=with_vectors, max_stored_bytes=limit)

    await look("3")
    await look("1", "1", "1")  # one document, given three times
    with pytest.raises(StorageFull):
        await look("3", "4")
    with pytest.raises(StorageFull) as full:
        await look("3", with_vectors=True)
    assert full.value.needed == _size(_documents("3", vector=True)[0])
    with pytest.raises(WrittenTooMuch):
        await look("1", "2")
    assert len(await _texts(conn)) == 2 and (await _held(conn))[0] == 2 * SMALL  # a look, and nothing else

    async def busy(*args):
        raise PoolBusy("every place is taken")

    store._has_column = busy  # Postgres cannot say now: the upsert will
    await look("3", "4", "5", "6")


@pytest.mark.asyncio
async def test_documents_stored_before_the_count_are_counted_at_the_first_write(db, conn):
    await conn.execute("INSERT INTO rag_documents (id, tenant_id, namespace, content) "
                       "SELECT 'old-' || n, $1, 'kb', 'text' FROM generate_series(1, 100) n", TENANT)
    before = int(await conn.fetchval(RAG_STORE.count_sql, TENANT))
    store = VectorStore(db)
    with pytest.raises(StorageFull) as full:
        await store.refuse_past_limit(TENANT, "kb", _documents("1"), with_vectors=False, max_stored_bytes=before)
    assert full.value.used == before
    with pytest.raises(StorageFull) as full:
        await store.upsert(TENANT, "kb", _documents("1"), max_stored_bytes=before)
    assert full.value.used == before
    await store.upsert(TENANT, "kb", _documents("1"))
    assert await _held(conn) == (before + SMALL, before + SMALL)


@pytest.mark.asyncio
async def test_rows_no_count_heard_of_are_counted_again_after_a_day(db, conn):
    """The release before this one, still serving during a deploy, or an operator's own DELETE."""
    store = VectorStore(db)
    await store.upsert(TENANT, "kb", _documents("1", "2"))
    await conn.execute("DELETE FROM rag_documents WHERE id = '2'")
    await store.upsert(TENANT, "kb", _documents("3"))
    assert await _held(conn) == (3 * SMALL, 2 * SMALL)
    await conn.execute("UPDATE tenant_storage SET counted_at = counted_at - interval '1 day'")
    await store.upsert(TENANT, "kb", _documents("4"))
    assert await _held(conn) == (3 * SMALL, 3 * SMALL)


@pytest.mark.asyncio
async def test_a_write_that_fails_or_waits_too_long_changes_no_count_and_is_not_kept_in_memory(db, conn, monkeypatch):
    store = VectorStore(db)
    await store.upsert(TENANT, "kb", _documents("1"))
    monkeypatch.setattr(tenant_storage, "LOCK_WAIT", "100ms")
    async with conn.transaction():  # another process's upsert of the same tenant, which takes its time
        await conn.execute("SELECT 1 FROM tenant_storage WHERE tenant_id = $1 FOR UPDATE", TENANT)
        with pytest.raises(PoolBusy):
            await store.upsert(TENANT, "kb", _documents("2"))
        with pytest.raises(PoolBusy):
            await store.delete(TENANT, "kb", ["1"])
        assert (await store.upsert("t_other", "kb", _documents("2"))).persisted  # nobody else waits

    async def broken(*args, **kwargs):
        raise asyncpg.PostgresError("refused")

    monkeypatch.setattr(store_module, "_write_documents", broken)
    assert not (await store.upsert(TENANT, "kb", _documents("3"))).persisted
    assert await _held(conn) == (SMALL, SMALL)
    assert set(store._store[f"{TENANT}:kb"]) == {"1", "3"}


@pytest.mark.asyncio
async def test_a_refused_upsert_leaves_nothing_in_memory(db):
    store = VectorStore(db)
    with pytest.raises(StorageFull):
        await store.upsert(TENANT, "kb", _documents("1", "2"), max_stored_bytes=SMALL)
    assert store._store == {} and await store.query_bm25(TENANT, "kb", "a") == []


@pytest.mark.asyncio
async def test_a_table_the_migration_has_not_reached_stores_as_before(db, conn):
    await conn.execute("ALTER TABLE rag_documents DROP COLUMN stored_bytes")
    store = VectorStore(db)
    await store.refuse_past_limit(TENANT, "kb", _documents("1", "2"), with_vectors=False, max_stored_bytes=1)
    assert (await store.upsert(TENANT, "kb", _documents("1", "2"), max_stored_bytes=1)).persisted
    assert await store.delete(TENANT, "kb", ["1"]) == 1 and set(await _texts(conn)) == {"2"}
    await conn.execute(RAG_STORED_BYTES_SQL)  # and once it has, the limit holds, in the same process
    with pytest.raises(StorageFull):
        await store.upsert(TENANT, "kb", _documents("3"), max_stored_bytes=1)


@pytest.mark.asyncio
async def test_the_migration_adds_the_size_to_a_table_in_use_without_rewriting_it(db, conn, fresh_dsn):
    await conn.execute("ALTER TABLE rag_documents DROP COLUMN stored_bytes")
    await conn.execute("DELETE FROM schema_migrations WHERE version = 10")
    await conn.execute("INSERT INTO rag_documents (id, tenant_id, namespace, content) "
                       "SELECT n, 't_old', 'kb', 'text' FROM generate_series(1, 1000) n")
    file = await conn.fetchval("SELECT pg_relation_filenode('rag_documents')")
    later = await migrated(fresh_dsn)
    await later.close()
    assert later.migration == {"schema": "ok", "rag": "ok", "indexes": "ok"}
    assert await conn.fetchval("SELECT pg_relation_filenode('rag_documents')") == file
    assert await conn.fetchval("SELECT count(*) FROM rag_documents WHERE stored_bytes IS NULL") == 1000
    assert [m.needs_pgvector for m in MIGRATIONS if m.version in (9, 10)] == [False, True]


# --- Deleting --------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_tenant_deletes_its_own_documents_and_no_others(db, conn):
    store = VectorStore(db)
    for tenant, namespace in ((TENANT, "kb"), (TENANT, "other"), ("t_b", "kb")):
        await store.upsert(tenant, namespace, _documents("1", "2", "3"))
    assert await store.delete(TENANT, "kb", ["1", "2", "2", "not there"]) == 2
    rows = await conn.fetch("SELECT tenant_id, namespace, id FROM rag_documents ORDER BY 1, 2, 3")
    assert [tuple(row) for row in rows] == [
        (TENANT, "kb", "3"), (TENANT, "other", "1"), (TENANT, "other", "2"), (TENANT, "other", "3"),
        ("t_b", "kb", "1"), ("t_b", "kb", "2"), ("t_b", "kb", "3")]
    size = _size(Document(id="1", content="a"), "other")
    assert await _held(conn) == (SMALL + 3 * size, SMALL + 3 * size)
    assert [doc_id for doc_id, _ in await store.query_bm25(TENANT, "kb", "a")] == ["3"]
    assert len(await store.query_bm25("t_b", "kb", "a")) == 3

    assert await store.delete(TENANT, "other") == 3  # a whole namespace
    assert await _held(conn) == (SMALL, SMALL)
    assert set(store._store) == {f"{TENANT}:kb", "t_b:kb"}
    assert await store.delete(TENANT, "other") == 0


@pytest.mark.asyncio
async def test_another_instance_does_not_find_a_deleted_document_in_its_memory(db):
    here, there = VectorStore(db), VectorStore(db)
    for store in (here, there):
        await store.upsert(TENANT, "kb", _documents("1", "2"))
    await here.delete(TENANT, "kb", ["1"])
    assert await there.get_document(TENANT, "kb", "1") is None
    assert set(there._store[f"{TENANT}:kb"]) == {"2"}
    assert (await there.get_document(TENANT, "kb", "2")).content == "a"


@pytest.mark.asyncio
async def test_a_document_only_this_process_has_can_be_read_and_deleted(db, monkeypatch):
    store = VectorStore(db)

    async def away(*args):
        return False

    monkeypatch.setattr(store, "_persist", away)
    await store.upsert(TENANT, "kb", _documents("1"))
    assert (await store.get_document(TENANT, "kb", "1")).content == "a"
    assert await store.delete(TENANT, "kb", ["1"]) == 1 and store._store == {}


@pytest.mark.asyncio
async def test_upserts_and_deletions_of_the_same_documents_at_once_never_block_each_other(db, conn, fresh_dsn):
    other = Database()
    await other.connect(fresh_dsn, 1, 5)
    here, there = VectorStore(db), VectorStore(other)
    ids = [str(n) for n in range(300)]
    try:
        for _ in range(4):
            ended = await asyncio.gather(here.upsert(TENANT, "kb", _documents(*ids)),
                                         there.delete(TENANT, "kb", ids[::-1]),
                                         there.upsert(TENANT, "kb", _documents(*ids[::-1])),
                                         here.delete(TENANT, "kb"))
            assert ended[0].persisted and ended[2].persisted
            counted, summed = await _held(conn)
            assert counted == summed
    finally:
        await other.close()


@pytest.mark.asyncio
async def test_a_load_under_way_does_not_bring_deleted_documents_back(db):
    store = VectorStore(db)
    await store.upsert(TENANT, "kb", _documents("1", "2"))
    reader = VectorStore(db)
    reads, go_on = asyncio.Event(), asyncio.Event()
    remember = reader._count_in

    def count_in(*args):
        remember(*args)
        reads.set()

    reader._count_in = count_in
    pause = store_module._Pauses.point

    async def point(self):
        if reads.is_set():
            await go_on.wait()
        await pause(self)

    store_module._Pauses.point = point
    try:
        search = asyncio.create_task(reader.query_bm25(TENANT, "kb", "a"))
        await reads.wait()  # it has one document in, and has read the other
        await reader.delete(TENANT, "kb")
        go_on.set()
        await search
    finally:
        store_module._Pauses.point = pause
    assert reader._store == {}


@pytest.mark.asyncio
async def test_a_deleted_tenant_leaves_no_row_and_its_room_is_used_again(db, conn, fresh_dsn):
    store = VectorStore(db)
    documents = [Document(id=str(n), content="a", metadata={"x": _random_text(20_000)}) for n in range(200)]
    await store.upsert(TENANT, "kb", documents)
    full = await conn.fetchval("SELECT pg_total_relation_size('rag_documents')")
    async with conn.transaction():
        rows = await delete_tenant_rows(conn, TENANT)
    assert (rows["tenant_storage"], rows["rag_documents"]) == (1, 200)
    assert await conn.fetchval("SELECT pg_total_relation_size('rag_documents')") >= full  # a DELETE frees no disk
    await conn.execute("VACUUM rag_documents")  # what autovacuum does by itself, a minute or so later
    await store.upsert("t_next", "kb", documents)
    assert await conn.fetchval("SELECT pg_total_relation_size('rag_documents')") < 1.1 * full


@pytest.mark.asyncio
async def test_deleting_a_tenant_waits_for_its_upsert_and_deletes_what_that_stored(db, conn, fresh_dsn):
    store = VectorStore(db)
    await store.upsert(TENANT, "kb", _documents("1"))
    writing, go_on = asyncio.Event(), asyncio.Event()
    write = store_module._write_documents

    async def slow(*args, **kwargs):
        writing.set()
        await go_on.wait()
        return await write(*args, **kwargs)

    store_module._write_documents = slow
    try:
        upsert = asyncio.create_task(store.upsert(TENANT, "kb", _documents("2")))
        await writing.wait()

        async def delete():
            async with conn.transaction():
                return await delete_tenant_rows(conn, TENANT)

        deletion = asyncio.create_task(delete())
        watcher = await asyncpg.connect(fresh_dsn)
        while not await watcher.fetchval("SELECT count(*) FROM pg_stat_activity WHERE wait_event_type = 'Lock' "  # noqa: ASYNC110 - Postgres's to say
                                         "AND datname = current_database()"):
            await asyncio.sleep(0.01)
        go_on.set()
        assert (await upsert).persisted
        assert (await deletion)["rag_documents"] == 2
        assert await watcher.fetchval("SELECT count(*) FROM rag_documents") == 0
        await watcher.close()
    finally:
        store_module._write_documents = write
