"""Every write a key lets in ends within one deadline from its key check, or stores nothing (N1).

A tenant deletion tells the operator to send the DELETE again after
repeat_after_s, which assumes every write another instance let in from a
cached key has ended by then. Per-operation timeouts did not end them; these
are the three ways a recheck broke that, each now held to the deadline
(app/gateway/write_deadline.py), with deadlines of tenths of a second:

- the body arrives after the key was checked (uvicorn has no body timeout);
- the embedding server sends a byte at a time (httpx's read timeout is per read);
- the store write is slow, statement by statement or waiting for a pooled
  connection (asyncpg waits for ever by default).
"""
import asyncio
import json
import time
from contextlib import asynccontextmanager

import asyncpg
import httpx
import pytest

from app.auth.audit import Actor
from app.auth.authenticator import Authenticator
from app.core.config import settings
from app.core.database import POOL_ACQUIRE_TIMEOUT_S
from app.evals.feedback import FeedbackStore
from app.gateway.errors import GatewayError
from app.gateway.tenancy import tenant_id_for_name
from app.gateway.tenant_deletion import delete_tenant
from app.gateway.write_deadline import WriteDeadline
from app.main import app
from app.rag.embeddings import RAGEmbeddingService
from app.rag.rag_service import RAGService
from app.rag.retriever import HybridRetriever
from app.rag.store import Document, VectorStore
from app.routing.config_registry import ConfigRegistry
from tests.gateway.app_harness import ADMIN_TOKEN
from tests.gateway.test_route_access import FakeEmbedder
from tests.gateway.test_tenant_deletion import RecordingDatabase
from tests.postgres_server import migrated

DEADLINE_S = 0.3
ACME = tenant_id_for_name("acme")
UPSERT = {"namespace": "faq", "documents": [{"id": "d1", "content": "late"}, {"id": "d2", "content": "later"}]}


@pytest.fixture(autouse=True)
def short_deadline(monkeypatch):
    monkeypatch.setattr(settings, "tenant_write_deadline_s", DEADLINE_S)


class SlowPostgres:
    """Postgres as a write sees it, slow: each statement takes `statement_s`; with `pool_free` False every
    connection is taken, so acquire waits its whole timeout (for ever without one, asyncpg's default).
    Statements count as stored only when their transaction commits. It holds every document upserted already."""

    def __init__(self, *, statement_s: float = 0.0, pool_free: bool = True):
        self.statement_s = statement_s
        self.pool_free = pool_free
        self.acquire_timeouts: list[float | None] = []
        self.committed: list[str] = []
        self.rolled_back = 0
        self._pending: list[str] = []

    async def get_pool(self):
        return self

    @asynccontextmanager
    async def acquire(self, timeout: float | None = None):  # noqa: ASYNC109 - asyncpg's Pool.acquire names it
        self.acquire_timeouts.append(timeout)
        if not self.pool_free:
            await asyncio.sleep(3600 if timeout is None else timeout)
            raise TimeoutError("no connection free")
        yield self

    @asynccontextmanager
    async def transaction(self):
        self._pending = []
        try:
            yield
        except BaseException:
            self.rolled_back += 1
            raise
        self.committed.extend(self._pending)

    async def execute(self, sql: str, *args) -> str:
        await asyncio.sleep(self.statement_s)
        verb = sql.split()[0]
        self._pending.append(verb)
        return f"{verb} 1"

    async def fetch(self, sql: str, *args) -> list[dict]:
        verb = (await self.execute(sql, *args)).split()[0]
        return [] if verb == "INSERT" else [{"id": doc_id} for doc_id in args[2]]

    async def fetchval(self, sql: str, *args):
        return False  # the RAG store's catalog lookups for its later columns: a table without them

    async def fetchrow(self, sql: str, *args) -> dict:
        await self.execute(sql, *args)
        return {"bytes": 0, "counted_lately": True, "written": 0, "written_s_ago": None}  # the tenant's count of feedback


def rag_state(harness, database, embedder) -> VectorStore:
    store = VectorStore(database)
    harness.set_state(rag_embedding=embedder, rag_service=RAGService(store, HybridRetriever(store, embedder), None))
    return store


def acme_documents(store: VectorStore) -> int:
    return len(store._store.get(store._ns_key(ACME, "faq"), {}))


async def within(seconds: float, request):
    """`request`'s response, or a test failure (not a hang) if it is still running after `seconds`."""
    return await asyncio.wait_for(request, seconds)


# --- 1. the body arrives after the key was checked ---------------------------

class HeldBody:
    """An ASGI client that sends its headers, then holds its body until released (a slow client)."""

    def __init__(self, payload: bytes):
        self.payload = payload
        self.requested = asyncio.Event()  # the middleware has checked the key; the route reads the body
        self.release = asyncio.Event()
        self.started = asyncio.Event()  # a response has begun
        self.status: int | None = None
        self.headers: dict[str, str] = {}
        self.body = b""  # the response body, as the app sent it
        self._sent_body = False

    async def receive(self):
        self.requested.set()
        await self.release.wait()
        if self._sent_body:
            return {"type": "http.disconnect"}
        self._sent_body = True
        return {"type": "http.request", "body": self.payload, "more_body": False}

    async def send(self, message):
        if message["type"] == "http.response.start":
            self.status = message["status"]
            self.headers = {k.decode(): v.decode() for k, v in message["headers"]}
            self.started.set()
        elif message["type"] == "http.response.body":
            self.body += message.get("body", b"")

    def response(self) -> httpx.Response:
        """What the client got, as an httpx response (for tests.chaos.faults.expect and the like)."""
        assert self.status is not None, "no response was started"
        return httpx.Response(self.status, headers=self.headers, content=self.body)

    def scope(self, path: str, key: str) -> dict:
        return {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST",
                "scheme": "http", "path": path, "raw_path": path.encode(), "root_path": "", "query_string": b"",
                "client": ("10.0.0.9", 5000), "server": ("gateway", 8070),
                "headers": [(b"host", b"gateway"), (b"authorization", f"Bearer {key}".encode()),
                            (b"content-type", b"application/json"),
                            (b"content-length", str(len(self.payload)).encode())]}


@pytest.mark.asyncio
async def test_an_upsert_whose_body_arrives_after_the_deadline_is_a_408_and_stores_nothing(harness):
    # Another instance (B) checks a cached key on the headers; the body is held past both DELETEs. Before the
    # deadline the route waited for it for ever and stored it after the repeat.
    harness.sonnet()
    harness.set_state(db=RecordingDatabase())  # what the deletion deletes rows from
    store = rag_state(harness, SlowPostgres(), FakeEmbedder())
    harness.keys_mode()  # instance B, which caches acme's key lookup
    key = await harness.issue("acme")
    assert (await harness.chat(key)).status_code == 200  # cached on B
    client = HeldBody(json.dumps(UPSERT).encode())
    upsert = asyncio.create_task(app(client.scope("/v1/rag/upsert", key), client.receive, client.send))
    await within(5, client.requested.wait())
    deleting = Authenticator(mode="keys", registry=harness.keys, admin_token=ADMIN_TOKEN)
    await delete_tenant(app.state, harness.keys, deleting, "acme", Actor("admin"))
    answered = asyncio.create_task(client.started.wait())
    await asyncio.wait({answered}, timeout=DEADLINE_S * 5)
    answered.cancel()
    client.release.set()  # the body arrives at last
    await within(5, upsert)

    assert client.status == 408 and client.headers.get("retry-after") == "1"
    assert client.response().json()["error"]["code"] == "request_timeout"
    await delete_tenant(app.state, harness.keys, deleting, "acme", Actor("admin"))  # the repeat
    assert acme_documents(store) == 0


# --- 2. the embedding server sends a byte at a time --------------------------

@asynccontextmanager
async def trickling_embedding_server(total_s: float, every_s: float):
    """A loopback embeddings API that sends its reply one byte of JSON whitespace every `every_s`: no single
    read waits long, so httpx's per-read timeout never fires, and the call lasts `total_s`."""
    handlers: set[asyncio.Task] = set()

    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        handlers.add(asyncio.current_task())
        try:
            head = await reader.readuntil(b"\r\n\r\n")
            length = next(int(line.split(b":", 1)[1]) for line in head.split(b"\r\n")
                          if line.lower().startswith(b"content-length"))
            await reader.readexactly(length)
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n")
            started = time.monotonic()
            while time.monotonic() - started < total_s:
                writer.write(b"1\r\n \r\n")
                await writer.drain()
                await asyncio.sleep(every_s)
            body = json.dumps({"data": [{"index": i, "embedding": [0.1, 0.2]} for i in range(2)],
                               "usage": {"prompt_tokens": 3}}).encode()
            writer.write(f"{len(body):x}\r\n".encode() + body + b"\r\n0\r\n\r\n")
            await writer.drain()
        except (ConnectionError, asyncio.CancelledError):
            pass  # the gateway gave up on the call
        finally:
            writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    try:
        yield f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}"
    finally:
        server.close()
        for task in handlers:
            task.cancel()
        await asyncio.gather(*handlers, return_exceptions=True)


@pytest.mark.asyncio
async def test_an_upsert_whose_embedding_call_trickles_past_the_deadline_is_a_504_and_stores_nothing(harness):
    # The real embedding client, with its real per-operation timeouts, against a server that never makes a
    # read wait: the call ran for as long as the server liked (52 s in the recheck), then the upsert stored.
    harness.keys_mode()
    key = await harness.issue("acme")
    async with trickling_embedding_server(total_s=60, every_s=0.05) as base_url:
        embedder = RAGEmbeddingService(base_url=base_url, api_key="test")
        database = SlowPostgres()
        store = rag_state(harness, database, embedder)
        started = time.monotonic()
        r = await within(30, harness.request("POST", "/v1/rag/upsert", key=key, json=UPSERT))
        elapsed = time.monotonic() - started
        await embedder.close()

    assert r.status_code == 504, r.text
    assert (r.json()["error"]["code"], r.headers["retry-after"]) == ("write_deadline_exceeded", "5")
    assert elapsed < 30  # ended at the deadline, not when the server finished (60 s), however busy the machine
    assert acme_documents(store) == 0 and database.committed == []


# --- 3. the store write is slow ------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("database", [
    pytest.param(lambda: SlowPostgres(statement_s=DEADLINE_S / 2), id="each-statement-in-its-own-timeout"),
    pytest.param(lambda: SlowPostgres(pool_free=False), id="waiting-for-a-pooled-connection"),
])
async def test_an_upsert_whose_store_write_outlasts_the_deadline_is_a_504_and_rolled_back(harness, database):
    # An upsert of what is there is three statements, each within its own 30 s command timeout; and acquire waited
    # for a connection for ever. Cancelled at the deadline, the transaction never commits.
    harness.keys_mode()
    key = await harness.issue("acme")
    database = database()
    store = rag_state(harness, database, FakeEmbedder())
    r = await within(5, harness.request("POST", "/v1/rag/upsert", key=key, json=UPSERT))
    assert r.status_code == 504, r.text
    assert database.committed == [] and acme_documents(store) == 0  # nor kept in memory as if Postgres were away
    assert database.rolled_back == int(database.pool_free)


@pytest.mark.asyncio
async def test_feedback_whose_insert_outlasts_the_deadline_is_a_504_and_kept_nowhere(harness):
    # Feedback was kept in memory before its INSERT, and the INSERT ran on its own (autocommit), so a
    # cancelled one could still complete on the server. Now memory follows Postgres, in a transaction.
    harness.keys_mode()
    key = await harness.issue("acme")
    feedback = FeedbackStore()
    feedback._db = database = SlowPostgres(statement_s=DEADLINE_S * 3)
    harness.set_state(feedback_store=feedback)
    r = await within(5, harness.request("POST", "/v1/feedback", key=key, json={"trace_id": "t1", "thumbs": "up"}))
    assert r.status_code == 504, r.text
    assert database.committed == [] and database.rolled_back == 1 and feedback.get_entries() == []


@pytest.mark.asyncio
async def test_a_routing_config_write_that_outlasts_the_deadline_is_a_504_and_rolled_back(harness, monkeypatch):
    harness.keys_mode()
    database = SlowPostgres(statement_s=DEADLINE_S * 3)
    monkeypatch.setattr("app.routing.config_registry.db", database)
    harness.set_state(config_registry=ConfigRegistry(None))
    r = await within(5, harness.request("POST", "/v1/routing/configs", key=ADMIN_TOKEN, json={
        "tenant": "acme", "config_id": "cfg", "targets": []}))
    assert r.status_code == 504, r.text
    assert database.committed == [] and database.rolled_back == 1


@pytest.mark.asyncio
async def test_each_write_within_the_deadline_still_succeeds_and_waits_for_a_connection_a_bounded_time(harness,
                                                                                                     monkeypatch):
    # The control for the tests above: the same writes, fast, are stored; and each now gives acquire a timeout.
    harness.keys_mode()
    key = await harness.issue("acme")
    database = SlowPostgres()
    store = rag_state(harness, database, FakeEmbedder())
    feedback = FeedbackStore()
    feedback._db = database
    monkeypatch.setattr("app.routing.config_registry.db", database)
    harness.set_state(feedback_store=feedback, config_registry=ConfigRegistry(None))
    assert (await harness.request("POST", "/v1/rag/upsert", key=key, json=UPSERT)).json()["persisted"] is True
    assert (await harness.request("POST", "/v1/feedback", key=key, json={"trace_id": "t1", "thumbs": "up"})
            ).status_code == 200
    assert (await harness.request("POST", "/v1/routing/configs", key=ADMIN_TOKEN, json={
        "tenant": "acme", "config_id": "cfg", "targets": []})).status_code == 200
    assert acme_documents(store) == 2 and len(feedback.get_entries()) == 1
    # Feedback is counted in a transaction before its own, in its tenant's turn.
    documents, config = ["INSERT", "SELECT", "UPDATE"], ["INSERT"]
    counted, feedback = ["SET", "SELECT", "SELECT", "UPDATE"], ["SET", "SELECT", "UPDATE", "INSERT"]
    assert database.committed == documents + counted + feedback + config
    assert database.acquire_timeouts == [POOL_ACQUIRE_TIMEOUT_S] * 4  # the upsert asks before its embeddings too


@pytest.mark.asyncio
async def test_the_deadline_counts_from_before_the_key_check_not_from_the_route(harness, monkeypatch):
    # A key lookup that missed the cache took most of the deadline; the store write then takes the rest and
    # more. Counted from when the route began, it would have had the whole deadline again.
    harness.keys_mode()
    key = await harness.issue("acme")
    lookup = harness.keys.lookup

    async def slow_lookup(key_hash):
        await asyncio.sleep(DEADLINE_S * 0.8)
        return await lookup(key_hash)

    monkeypatch.setattr(harness.keys, "lookup", slow_lookup)
    store = rag_state(harness, SlowPostgres(statement_s=DEADLINE_S * 0.1), FakeEmbedder())
    r = await within(5, harness.request("POST", "/v1/rag/upsert", key=key, json=UPSERT))
    assert r.status_code == 504, r.text
    assert acme_documents(store) == 0


@pytest.mark.asyncio
async def test_on_a_real_postgres_a_write_the_deadline_cuts_off_commits_nothing(fresh_dsn):
    # The fakes above stand in for asyncpg's cancellation; this is the real one. Another session holds d1's
    # row, so the batch inserts d0 and then waits on d1 past the deadline. Cancelled there, it never commits:
    # d0 is not stored and d1 keeps its text, once the other session lets go.
    database = await migrated(fresh_dsn)
    store = VectorStore(database)
    try:
        await store.upsert(ACME, "faq", [Document(id="d1", content="before")])
        holder = await asyncpg.connect(fresh_dsn)
        try:
            holding = holder.transaction()
            await holding.start()
            await holder.execute("SELECT 1 FROM rag_documents WHERE id = 'd1' FOR UPDATE")
            deadline = WriteDeadline(asyncio.get_running_loop().time() + DEADLINE_S, DEADLINE_S)
            batch = [Document(id="d0", content="new"), Document(id="d1", content="after")]
            with pytest.raises(GatewayError) as cut:
                await within(5, deadline.run(lambda: store.upsert(ACME, "faq", batch)))
            assert cut.value.status == 504
            await holding.rollback()
        finally:
            await holder.close()
        pool = await database.get_pool()
        async with pool.acquire() as conn:
            rows = await conn.fetch("SELECT id, content FROM rag_documents WHERE tenant_id = $1 ORDER BY id", ACME)
        assert [(r["id"], r["content"]) for r in rows] == [("d1", "before")]
    finally:
        await database.close()


# --- the deadline itself ---------------------------------------------------------

class _State:
    pass


class _Request:
    def __init__(self):
        self.state = _State()


@pytest.mark.asyncio
async def test_the_deadline_counts_from_admission_and_refuses_work_once_past_it():
    request = _Request()
    request.state.admitted_at = asyncio.get_running_loop().time() - DEADLINE_S  # admitted a deadline ago
    started = []

    async def work():
        started.append(True)  # never suspends: under timeout_at alone it would finish, late
        return "stored"

    with pytest.raises(GatewayError) as refused:
        await WriteDeadline.of(request).run(work)
    assert refused.value.status == 504 and started == []


@pytest.mark.asyncio
async def test_a_timeout_error_of_the_works_own_is_not_taken_for_the_deadline():
    async def work():
        raise TimeoutError("the work's own")

    with pytest.raises(TimeoutError, match="the work's own"):
        await WriteDeadline.of(_Request()).run(work)
