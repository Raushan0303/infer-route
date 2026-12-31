"""What a write that fails half way takes of the disk, on a real Postgres (SEC-R5-1).

A rolled-back row keeps its room until autovacuum has been there. The tests of the limits looked at the count, which was
right: nothing was stored. Upserts that ended in one NUL character grew the table by 1.2 GiB in 60 s, under a limit of
20 MiB. So these look at the size of the table, one for each store a tenant's calls write to (OPERATIONS.md, "What one
tenant can take").

Skipped without INFERROUTE_TEST_POSTGRES_DSN (tests/postgres_server.py).
"""
import asyncio
import base64
import os
from types import SimpleNamespace

import asyncpg
import pytest
import pytest_asyncio

from app.core import tenant_storage
from app.core.config import settings
from app.core.connection_share import PoolBusy
from app.core.database import Database
from app.core.tenant_storage import DataRefused, WrittenTooMuch
from app.evals import feedback as feedback_module
from app.evals.feedback import FEEDBACK_STORE, FeedbackStore
from app.gateway import usage_writer
from app.gateway.usage_row import UsageRow
from app.rag import store as store_module
from app.rag.store import RAG_STORE, Document, VectorStore
from tests.postgres_server import migrated

TENANT = "t_53af5b3d1330387f"
MIB = 2 ** 20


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


@pytest.fixture
def no_time_passes(monkeypatch):
    """Else the hour makes good a few bytes of what is given back."""
    monkeypatch.setattr(tenant_storage, "time", SimpleNamespace(monotonic=lambda: 1000.0))


def _random_text(length: int) -> str:
    """Text Postgres cannot pack much, so that what it takes is what was sent."""
    return base64.b64encode(os.urandom(length)).decode()[:length]


def _documents(count: int, *, size: int = 20_000, last: str = "a") -> list[Document]:
    return [Document(id=f"{n:03}", content=last if n == count - 1 else "a", metadata={"x": _random_text(size)})
            for n in range(count)]


def _counts_for(documents: list[Document]) -> int:
    return sum(store_module._stored_bytes(TENANT, "kb", doc, with_vector=False) for doc in documents)


async def _size(conn, table: str) -> int:
    return await conn.fetchval("SELECT pg_total_relation_size($1::regclass)", table)


async def _written(conn, store=RAG_STORE) -> int:
    return await conn.fetchval("SELECT written FROM tenant_storage WHERE tenant_id = $1 AND store = $2", TENANT,
                               store.name) or 0


async def _no_vacuum(conn, table: str) -> None:
    """Or it may free the undone rows' room in the middle of a test, and give it back to the disk."""
    await conn.execute(f"ALTER TABLE {table} SET (autovacuum_enabled = false, toast.autovacuum_enabled = false)")


async def _refuse_at_commit(conn, table: str) -> None:
    """Every row goes in, and the COMMIT is refused."""
    await conn.execute(f"""CREATE FUNCTION refuse() RETURNS trigger LANGUAGE plpgsql AS
        $$ BEGIN RAISE EXCEPTION 'no'; END $$;
        CREATE CONSTRAINT TRIGGER refuse AFTER INSERT ON {table} DEFERRABLE INITIALLY DEFERRED
        FOR EACH ROW EXECUTE FUNCTION refuse()""")


async def _given_back() -> None:
    while tenant_storage._giving_back:
        await asyncio.wait(tenant_storage._giving_back)


async def _until_refused(write, tries: int = 40) -> int:
    """Try `write` that often; how many tries the limit let through."""
    through = 0
    for _ in range(tries):
        try:
            await asyncio.create_task(write())
        except WrittenTooMuch:
            continue
        except (DataRefused, asyncio.CancelledError):
            pass
        through += 1
    return through


# --- The size of each store's table -------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("ends", ["a value it refuses", "a refused commit", "the deadline", "a lost connection"])
async def test_upserts_that_fail_half_way_take_no_more_of_the_disk_than_the_limit(db, conn, monkeypatch, ends):
    monkeypatch.setattr(store_module, "_DOCUMENTS_PER_STATEMENT", 10)
    await _no_vacuum(conn, "rag_documents")
    store, limit, before = VectorStore(db), 4 * MIB, await _size(conn, "rag_documents")
    documents = _documents(40, last="b\0" if ends == "a value it refuses" else "a")
    write_documents = store_module._write_documents

    async def written_and_then(upsert_conn, *args, **kwargs):
        await write_documents(upsert_conn, *args, **kwargs)
        if ends == "the deadline":
            asyncio.current_task().cancel()
            await asyncio.sleep(0)
        await conn.execute("SELECT pg_terminate_backend($1)", upsert_conn.get_server_pid())

    if ends == "a refused commit":
        await _refuse_at_commit(conn, "rag_documents")
    elif ends != "a value it refuses":
        monkeypatch.setattr(store_module, "_write_documents", written_and_then)

    async def upsert():
        assert not (await store.upsert(TENANT, "kb", documents, max_stored_bytes=limit)).persisted

    through = await _until_refused(upsert, 10)
    assert through == limit // _counts_for(documents) == 4
    grown = await _size(conn, "rag_documents") - before
    assert limit / 2 < grown < 1.1 * limit
    assert await conn.fetchval("SELECT count(*) FROM rag_documents") == 0


@pytest.mark.asyncio
async def test_feedback_that_fails_half_way_takes_no_more_of_the_disk_than_the_limit(db, conn, monkeypatch):
    monkeypatch.setattr(feedback_module, "db", db)
    limit = 60 * (16_000 + 350 + 64)
    monkeypatch.setattr(settings, "feedback_max_bytes_per_tenant", limit)
    await _no_vacuum(conn, "feedback")
    await _refuse_at_commit(conn, "feedback")
    store, comment, before = FeedbackStore(), _random_text(16_000), await _size(conn, "feedback")

    async def record():
        await store.record(trace_id="1" * 32, thumbs="up", comment=comment, tenant_id=TENANT)

    assert await _until_refused(record, 150) == 60
    assert limit / 2 < await _size(conn, "feedback") - before < 1.2 * limit
    assert await conn.fetchval("SELECT count(*) FROM feedback") == 0
    assert await conn.fetchval("SELECT bytes FROM tenant_storage WHERE store = 'feedback'") == 0  # it holds nothing


@pytest.mark.asyncio
async def test_a_usage_row_postgres_refuses_costs_its_batch_one_more_time_on_the_disk_at_most(db, conn, monkeypatch):
    """The bill has no limit to be held to: a batch is undone by one bad row, and then goes in row by row, for good."""
    monkeypatch.setattr(usage_writer, "db", db)
    await _no_vacuum(conn, "usage_log")

    async def grown_by(**last) -> int:
        await conn.execute("TRUNCATE usage_log")
        before = await _size(conn, "usage_log")
        rows = [UsageRow(tenant_id=TENANT, provider="p", model="m", input_tokens=1, output_tokens=1,
                         metadata={"k": _random_text(512)}, **(last if n == 199 else {})) for n in range(200)]
        assert await usage_writer._insert_batch([(row, None) for row in rows]) == 200
        assert await conn.fetchval("SELECT count(*) FROM usage_log") == 200
        return await _size(conn, "usage_log") - before

    as_it_should = await grown_by()
    assert 1.5 * as_it_should < await grown_by(finish_reason="stop\0") < 2.2 * as_it_should


@pytest.mark.asyncio
async def test_a_failed_write_costs_the_count_s_own_table_one_row_at_most(db, conn):
    """No limit counts that row, 2 KB with the times of the tenant's deletions in it: the vacuum has to keep up."""
    store = VectorStore(db)
    for n in range(20):
        await store.delete(TENANT, f"{n:03}" + "x" * 60)
    before = await _size(conn, "tenant_storage")
    for _ in range(150):
        with pytest.raises(DataRefused):
            await store.upsert(TENANT, "kb", [Document(id="1", content="\0")])
    assert await _size(conn, "tenant_storage") - before < 150 * 2500


# --- What is counted, and what is given back ----------------------------------


@pytest.mark.asyncio
async def test_a_write_is_counted_for_everyone_before_its_first_row_goes_out(db, conn, monkeypatch):
    """So that it is when this process dies in the middle, and no code of it runs any more."""
    seen, write_documents = [], store_module._write_documents

    async def look_and_write(*args, **kwargs):
        seen.append(await _written(conn))  # over another connection: only what is committed
        return await write_documents(*args, **kwargs)

    monkeypatch.setattr(store_module, "_write_documents", look_and_write)
    documents = _documents(3)
    assert (await VectorStore(db).upsert(TENANT, "kb", documents)).persisted
    assert seen == [_counts_for(documents)]


@pytest.mark.asyncio
async def test_what_a_failed_upsert_never_sent_is_given_back_and_its_retry_goes_in(db, conn, monkeypatch, no_time_passes):
    """A tenant whose documents take more than half of what it may write in an hour, and a connection that is lost."""
    monkeypatch.setattr(store_module, "_DOCUMENTS_PER_STATEMENT", 10)
    documents, columns, cut = _documents(40), store_module._columns, True
    limit, asked = int(1.6 * _counts_for(documents)), 0

    async def second_statement_finds_no_connection(part, pauses):
        nonlocal asked
        asked += 1
        if cut and asked == 2:
            await conn.execute("SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE pid <> pg_backend_pid() "
                               "AND datname = current_database()")
        return await columns(part, pauses)

    monkeypatch.setattr(store_module, "_columns", second_statement_finds_no_connection)
    store = VectorStore(db)
    assert not (await store.upsert(TENANT, "kb", documents, max_stored_bytes=limit)).persisted
    await _given_back()
    assert await _written(conn) == _counts_for(documents[:20])  # the second may have come in
    assert await conn.fetchval("SELECT count(*) FROM rag_documents") == 0

    cut = False
    assert (await store.upsert(TENANT, "kb", documents, max_stored_bytes=limit)).persisted


@pytest.mark.asyncio
@pytest.mark.parametrize("method, statement, counts", [
    ("fetch", "SELECT id FROM rag_documents WHERE", 0),  # the lock before the first UPDATE
    ("execute", "UPDATE rag_documents", 10),  # one that finds the connection gone may have come in, for all we know
])
async def test_a_batch_that_only_replaces_counts_for_the_updates_that_went_out(db, conn, monkeypatch, no_time_passes,
                                                                               method, statement, counts):
    """Its INSERTs find every id there and write nothing."""
    monkeypatch.setattr(store_module, "_DOCUMENTS_PER_STATEMENT", 10)
    await _no_vacuum(conn, "rag_documents")
    store, documents, sent = VectorStore(db), _documents(40), getattr(asyncpg.Connection, method)
    limit, one = 3 * _counts_for(documents), _counts_for(documents[:1])  # small: the hour makes good a few bytes a second
    assert (await store.upsert(TENANT, "kb", documents, max_stored_bytes=limit)).persisted
    written, size = await _written(conn), await _size(conn, "rag_documents")

    async def cut_before(self, sql, *args, **kwargs):
        if sql.startswith(statement):
            await conn.execute("SELECT pg_terminate_backend($1)", self.get_server_pid())
        return await sent(self, sql, *args, **kwargs)

    monkeypatch.setattr(asyncpg.Connection, method, cut_before)
    assert not (await store.upsert(TENANT, "kb", documents, max_stored_bytes=limit)).persisted
    await _given_back()
    assert round((await _written(conn) - written) / one) == counts
    assert await _size(conn, "rag_documents") == size


@pytest.mark.asyncio
async def test_what_was_not_sent_is_given_back_once_postgres_is_there_again(db, conn, monkeypatch, no_time_passes):
    monkeypatch.setattr(tenant_storage, "GIVE_BACK_AFTER_S", (0, 0, 0))
    tries, back = 0, 3

    class Away(Database):
        async def get_pool(self):
            nonlocal tries
            tries += 1
            if tries < back:
                raise ConnectionRefusedError
            return await db.get_pool()

    await conn.execute("INSERT INTO tenant_storage (tenant_id, store, written) VALUES ($1, 'rag', 1000)", TENANT)
    await tenant_storage._give_back(Away(), TENANT, RAG_STORE, MIB, 400)
    assert await _written(conn) == 600
    tries, back = 0, 99
    await tenant_storage._give_back(Away(), TENANT, RAG_STORE, MIB, 400)  # it stays away: the hour makes it good
    assert (tries, await _written(conn)) == (3, 600)


@pytest.mark.asyncio
async def test_what_the_hour_has_made_good_is_not_given_back_again(db, conn, monkeypatch):
    now = 1000.0
    monkeypatch.setattr(tenant_storage, "time", SimpleNamespace(monotonic=lambda: now))

    async def pass_(seconds):
        nonlocal now
        now += seconds

    monkeypatch.setattr(tenant_storage, "GIVE_BACK_AFTER_S", (100,))
    monkeypatch.setattr(tenant_storage, "asyncio", SimpleNamespace(sleep=pass_))
    await conn.execute("INSERT INTO tenant_storage (tenant_id, store, written) VALUES ($1, 'rag', 1000)", TENANT)
    await tenant_storage._give_back(db, TENANT, RAG_STORE, 3600, 400)  # a byte a second
    assert await _written(conn) == 700
    await tenant_storage._give_back(db, TENANT, RAG_STORE, 3600, 100)
    assert await _written(conn) == 700
    await tenant_storage._give_back(db, TENANT, RAG_STORE, 3600, 5000)
    assert await _written(conn) == 0  # and never less than nothing


@pytest.mark.asyncio
async def test_giving_back_makes_no_row_for_a_tenant_that_was_deleted_meanwhile(db, conn):
    await tenant_storage._give_back(db, TENANT, RAG_STORE, MIB, 400)
    assert await conn.fetchval("SELECT count(*) FROM tenant_storage") == 0


@pytest.mark.asyncio
async def test_an_upsert_the_deadline_ends_before_its_first_row_is_not_counted(db, conn, monkeypatch, no_time_passes):
    async def slow(*args, **kwargs):
        await asyncio.sleep(60)

    monkeypatch.setattr(store_module, "_write_documents", slow)
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(1):
            await VectorStore(db).upsert(TENANT, "kb", _documents(3))
    await _given_back()
    assert await _written(conn) == 0


@pytest.mark.asyncio
async def test_upserts_of_one_tenant_in_several_processes_do_not_count_each_other_s_unpacked_size(db, conn, fresh_dsn):
    """An upsert is counted at its unpacked size until it is in. Side by side they would refuse each other."""
    others = [Database() for _ in range(3)]
    for other in others:
        await other.connect(fresh_dsn, 1, 5)
    documents = [Document(id=str(n), content="a", metadata={"x": "packs well " * 2500}) for n in range(20)]
    limit = 2 * _counts_for(documents)
    try:
        stored = await asyncio.gather(*[
            VectorStore(database).upsert(TENANT, f"kb{n}", documents, max_stored_bytes=limit)
            for n, database in enumerate((db, *others))])
    finally:
        for other in others:
            await other.close()
    assert [result.persisted for result in stored] == [True] * 4
    assert await conn.fetchval("SELECT count(*) FROM pg_locks WHERE locktype = 'advisory' AND database = "
                               "(SELECT oid FROM pg_database WHERE datname = current_database())") == 0


@pytest.mark.asyncio
async def test_a_tenant_s_turn_at_a_store_is_waited_for_and_is_nobody_else_s(db, conn, monkeypatch):
    monkeypatch.setattr(tenant_storage, "LOCK_WAIT", "100ms")
    store = VectorStore(db)
    await conn.execute(tenant_storage._TURN, TENANT, "rag")  # another process's upsert of the same tenant
    with pytest.raises(PoolBusy):
        await store.upsert(TENANT, "kb", _documents(1))
    assert await _written(conn) == 0
    assert (await store.upsert("t_other", "kb", _documents(1))).persisted
    async with (await db.get_pool()).acquire() as other, tenant_storage.counted(
            db, other, TENANT, FEEDBACK_STORE, MIB, 10) as write:
        write.sending(10)
    await conn.execute("SELECT pg_advisory_unlock_all()")
    assert (await store.upsert(TENANT, "kb", _documents(1))).persisted
