"""What a search found, and its reply, count in the memory in flight until the client has read them (SEC-R6-1).

A search of 50 bytes counted for 50 bytes, and brought five documents of 1.7 MB: 30 of them at a time, whose clients
read nothing, were 480 MiB that no limit saw.
"""
import asyncio
import contextlib
import gc
import hashlib
import json
import sys
import tracemalloc

import asyncpg
import fakeredis
import httpx
import pytest

from app.core.config import settings
from app.core.constants import RAG_KEY_PREFIX
from app.gateway.body import BodiesInFlight, BodyHold
from app.gateway.errors import GatewayError
from app.gateway.routes import _search_reply
from app.gateway.tenancy import tenant_id_for_name
from app.main import app, bodies_in_flight
from app.rag.counted import count_held, counting_documents
from app.rag.embeddings import RAGEmbeddingService
from app.rag.rag_service import MAX_CACHED_BYTES, RAGService, _json_text
from app.rag.retriever import HybridRetriever
from app.rag.store import Document, VectorStore
from tests.gateway.app_harness import SONNET, FakeAdapter, reply, until
from tests.postgres_server import migrated
from tests.rag.fake_postgres import DocumentTable

KIB, MIB = 1024, 1024 * 1024
TEXT = "whale " * (30 * KIB)  # 180 KiB, five of them in a reply
QUESTION = {"namespace": "faq", "query": "whale"}


@pytest.fixture
def bodies() -> BodiesInFlight:
    """The real app's."""
    assert not bodies_in_flight.total, "a test before this one left a call open"
    return bodies_in_flight


def _embeddings(request: httpx.Request) -> httpx.Response:
    texts = json.loads(request.content)["input"]
    return httpx.Response(200, json={"data": [{"index": i, "embedding": [0.5] * 1536} for i in range(len(texts))],
                                     "usage": {"prompt_tokens": len(texts), "total_tokens": len(texts)}})


async def _documents(harness, database, documents: dict[str, tuple[str, dict]], tenants: tuple[str, ...],
                     redis=None) -> list[str]:
    """Tenants that hold these documents each, and a key of each."""
    harness.keys_mode()
    embedder = RAGEmbeddingService(api_key="test", transport=httpx.MockTransport(_embeddings))
    store = VectorStore(database)
    harness.set_state(rag_embedding=embedder, rag_service=RAGService(store, HybridRetriever(store, embedder), redis))
    for tenant in tenants:
        await store.upsert(tenant_id_for_name(tenant), "faq", [Document(id=i, content=text, metadata=metadata)
                                                               for i, (text, metadata) in documents.items()])
    return [await harness.issue(tenant) for tenant in tenants]


class Client:
    """One request to the app, over a server whose client reads nothing until told to."""

    def __init__(self, path: str, key: str, body: dict, *, reads: bool = True):
        self.may_read = asyncio.Event()
        if reads:
            self.may_read.set()
        self.waits = False
        self.status, self.headers, self.size, self.counted_at_first = 0, {}, 0, 0
        raw = json.dumps(body).encode()
        scope = {"type": "http", "method": "POST", "path": path, "raw_path": path.encode(), "query_string": b"", "root_path": "",
                 "scheme": "http", "http_version": "1.1", "server": ("test", 80), "client": ("127.0.0.1", 1), "headers": [
                     (b"authorization", f"Bearer {key}".encode()), (b"content-type", b"application/json"),
                     (b"content-length", str(len(raw)).encode())]}
        asked = iter([{"type": "http.request", "body": raw, "more_body": False}])

        async def receive():
            for message in asked:
                return message
            await asyncio.Event().wait()

        async def send(message):
            if message["type"] == "http.response.start":
                self.status, self.headers = message["status"], {k.decode(): v.decode() for k, v in message["headers"]}
                self.counted_at_first = bodies_in_flight.total
                return
            self.waits = not self.may_read.is_set()
            await self.may_read.wait()
            self.size += len(message.get("body", b""))

        self.done = asyncio.create_task(app(scope, receive, send))


FIVE = {f"d{i}": (f"{i} {TEXT}", {"page": i}) for i in range(5)}
EACH = 5 * len(TEXT)


@pytest.mark.asyncio
@pytest.mark.parametrize("cached", [False, True])
async def test_searches_nobody_reads_are_held_to_their_tenant_s_share_and_no_other_waits(harness, bodies, monkeypatch, cached):
    """A result from the cache costs nothing, and takes as much."""
    # Cached, a tenth of the text: what is cached at all.
    documents = {i: (text[:len(text) // 10] if cached else text, metadata) for i, (text, metadata) in FIVE.items()}
    of_one = sum(len(text) for text, _ in documents.values())
    # A search holds its documents and its reply for a moment, and then its reply: three, and no room for a fourth.
    monkeypatch.setattr(settings, "max_body_bytes_in_flight_per_tenant", 9 * of_one // 2)
    noisy, quiet = await _documents(harness, DocumentTable(), documents, ("noisy", "quiet"),
                                    fakeredis.FakeAsyncRedis(decode_responses=True) if cached else None)
    if cached:
        assert (await harness.request("POST", "/v1/rag/query", key=noisy, json=QUESTION)).status_code == 200
        assert not bodies.total
    unread = [Client("/v1/rag/query", noisy, QUESTION, reads=False) for _ in range(6)]
    await until(lambda: all(client.waits or client.done.done() for client in unread))
    held = [client for client in unread if client.status == 200]
    assert len(held) == 3 and bodies.total == bodies.held_by(tenant_id_for_name("noisy")) > 3 * of_one
    assert {(client.status, client.headers["x-inferroute-billed"]) for client in unread if client not in held} == {
        (429, "no" if cached else "yes")}  # whether its question was embedded
    other = await harness.request("POST", "/v1/rag/query", key=quiet, json=QUESTION)
    assert other.status_code == 200 and len(other.content) > of_one
    for client in unread:
        client.may_read.set()
    await asyncio.gather(*(client.done for client in unread))
    assert not bodies.total and all(client.size > of_one for client in held)
    assert (await harness.request("POST", "/v1/rag/query", key=noisy, json=QUESTION)).status_code == 200


@pytest.mark.asyncio
async def test_a_search_with_no_room_for_what_it_found_says_it_was_billed(harness, bodies, monkeypatch):
    """Its question was embedded by then."""
    monkeypatch.setattr(settings, "max_body_bytes_in_flight_per_tenant", 3 * EACH)
    [key] = await _documents(harness, DocumentTable(), FIVE, ("acme",))
    first = Client("/v1/rag/query", key, QUESTION, reads=False)
    await until(lambda: first.waits)
    refused = await harness.request("POST", "/v1/rag/query", key=key, json=QUESTION)
    assert (refused.status_code, refused.json()["error"]["code"]) == (429, "tenant_concurrency_limit")
    assert refused.headers["x-inferroute-billed"] == "yes" and refused.headers["retry-after"] == "1"
    assert [row["routing_decision"] for row in harness.usage_rows] == ["rag:query"] * 2
    first.may_read.set()
    await first.done


@pytest.mark.asyncio
async def test_a_chat_gives_back_the_documents_its_prompt_has_no_room_for(harness, bodies, monkeypatch):
    """Of 0.5 MB found it sends settings.rag_max_context_bytes, and it may wait for its model for minutes."""
    monkeypatch.setattr(settings, "rag_max_context_bytes", 20 * KIB)
    [key] = await _documents(harness, DocumentTable(), FIVE, ("acme",))
    counted, held_at_the_call = [], []
    add = BodiesInFlight.add
    monkeypatch.setattr(BodiesInFlight, "add", lambda count, *args, **sizes: (add(count, *args, **sizes), counted.append(count.total)))

    class Adapter(FakeAdapter):
        async def complete(self, request, extra_headers=None):
            held_at_the_call.append(bodies.total)
            return await super().complete(request, extra_headers)

    harness.providers(anthropic=(*SONNET, Adapter(reply())))
    answered = await harness.chat(key, namespace="faq")
    assert answered.status_code == 200 and answered.json()["x_rag"]["retrieved"] >= 1
    assert max(counted) > 3 * len(TEXT) and held_at_the_call[0] < 100 * KIB and not bodies.total


@pytest.mark.asyncio
async def test_a_large_result_is_not_cached_and_a_usual_one_is(harness):
    """An entry is read whole before it can be counted, by every search in flight at once."""
    redis = fakeredis.FakeAsyncRedis(decode_responses=True)
    usual = {"d1": ("whale", {"page": 1}), "d2": ("a whale é \x01", {"by": "é", "p": [1e-300, 2]})}
    [key] = await _documents(harness, DocumentTable(), usual, ("small",), redis)
    asked = [await harness.request("POST", "/v1/rag/query", key=key, json=QUESTION) for _ in range(2)]
    assert asked[0].json() == asked[1].json() and len(harness.usage_rows) == 1  # the second was not embedded
    [key] = await _documents(harness, DocumentTable(), FIVE, ("acme",), redis)
    for _ in range(2):
        assert (await harness.request("POST", "/v1/rag/query", key=key, json=QUESTION)).status_code == 200
    assert len(harness.usage_rows) == 3 and sum(map(len, [text for text, _ in FIVE.values()])) > MAX_CACHED_BYTES


@pytest.mark.asyncio
@pytest.mark.parametrize("cached", [False, True])
async def test_a_neighbour_waits_for_little_json_per_reply(harness, monkeypatch, cached):
    """One tenant asks one question again and again, for five documents with much metadata. Each reply was parsed and
    written again as a whole, in one go: beside 10 a second of them, another tenant's chats took 556 ms, not 62.

    The clock here is moved by JSON alone, a tick for each character parsed or written, and the neighbour looks at it
    each time it gets a turn."""
    metadata = {"x": [0.5] * (KIB if cached else 45 * KIB)}  # as text 4 KiB, or 180: together they are not cached
    documents = {f"d{i}": (f"whale {i}", metadata) for i in range(5)}
    size = 5 * len(json.dumps(metadata, separators=(",", ":")))
    assert (size < MAX_CACHED_BYTES) == cached
    [key] = await _documents(harness, DocumentTable(), documents, ("noisy",), fakeredis.FakeAsyncRedis(decode_responses=True))
    first = await harness.request("POST", "/v1/rag/query", key=key, json=QUESTION)
    clock, turns = 0, []

    def ticking(work, text_of):
        def worked(value, **kwargs):
            nonlocal clock
            result = work(value, **kwargs)
            if sys._getframe(1).f_globals["__name__"].startswith("app."):  # not the stand-in for Postgres
                clock += len(text_of(value, result))
            return result
        return worked

    async def neighbour():
        while True:
            turns.append(clock)
            await asyncio.sleep(0)

    monkeypatch.setattr(json, "loads", ticking(json.loads, lambda text, value: text))
    monkeypatch.setattr(json, "dumps", ticking(json.dumps, lambda value, text: text))
    beside = asyncio.create_task(neighbour())
    asked = [await harness.request("POST", "/v1/rag/query", key=key, json=QUESTION) for _ in range(10)]
    beside.cancel()
    assert {(r.status_code, r.content) for r in asked} == {(200, first.content)} and len(first.content) > size
    assert len(harness.usage_rows) == (1 if cached else 11)
    # Of what the cache has, one reading, in which a document's metadata is one text; of the rest, only its content.
    a_reply = 2 * size if cached else 10 * KIB
    assert clock <= 10 * a_reply and max(b - a for a, b in zip(turns, turns[1:], strict=False)) <= a_reply


@pytest.mark.asyncio
async def test_a_reply_has_each_document_as_it_was_stored(harness):
    metadata = {"title": 'Zebra "é"\n', "pages": [1, 22, 3.5], "big": [1e308, 1e-300], "draft": False, "by": None, "in": {"a": {}}}
    documents = {"d1": ('a whale, "quoted"\t\x01 é 🐋', metadata), "d2": ("whale", {})}
    [key] = await _documents(harness, DocumentTable(), documents, ("acme",))
    r = await harness.request("POST", "/v1/rag/query", key=key, json=QUESTION)
    assert r.status_code == 200 and r.headers["content-type"] == "application/json" and " é 🐋".encode() in r.content
    body = r.json()
    assert (body["namespace"], body["count"]) == ("faq", 2) and list(body) == ["results", "namespace", "count"]
    assert {d["doc_id"]: (d["content"], d["metadata"]) for d in body["results"]} == documents
    assert all(list(d) == ["doc_id", "content", "score", "source", "metadata"] for d in body["results"])
    nothing = await harness.request("POST", "/v1/rag/query", key=key, json={**QUESTION, "namespace": "empty"})
    assert nothing.json() == {"results": [], "namespace": "empty", "count": 0}


@pytest.mark.asyncio
async def test_a_search_holds_no_more_than_it_counts_for(harness, bodies, monkeypatch, fresh_dsn):
    """Five documents of 40 KB of metadata an earlier release let in, on a real Postgres: 1.7 MB each as it writes them.
    They were parsed as well, and written again: 16 MiB for one search."""
    db = await migrated(fresh_dsn)
    try:
        [key] = await _documents(harness, db, {f"d{i}": (f"whale {i}", {}) for i in range(5)}, ("acme",))
        conn = await asyncpg.connect(fresh_dsn)
        await conn.execute("UPDATE rag_documents SET metadata = $1::jsonb", json.dumps({"x": [1e308] * 5_714}))
        await conn.close()
        await harness.request("POST", "/v1/rag/query", key=key, json=QUESTION)  # what the first loads is not the search's
        counted = []
        add = BodiesInFlight.add
        monkeypatch.setattr(BodiesInFlight, "add", lambda count, *args, **sizes: (
            add(count, *args, **sizes), counted.append(count.total)))
        gc.collect()
        tracemalloc.start(1)
        try:
            before = tracemalloc.get_traced_memory()[0]
            client = Client("/v1/rag/query", key, QUESTION, reads=False)
            await until(lambda: client.waits)
            gc.collect()
            while_unread, at_most = (size - before for size in tracemalloc.get_traced_memory())
            client.may_read.set()
            await client.done
        finally:
            tracemalloc.stop()
        assert client.status == 200 and 8 * MIB < client.size < 10 * MIB
        assert while_unread <= 1.05 * max(counted) and at_most <= 1.5 * max(counted), (
            while_unread / MIB, at_most / MIB, max(counted) / MIB)
    finally:
        await db.close()


def test_only_what_is_read_in_the_block_counts():
    counted = []
    with counting_documents(counted.append):
        count_held(5)
    count_held(7)
    assert counted == [5]


def test_documents_are_given_back_once_and_to_the_byte():
    bodies = BodiesInFlight()
    hold = BodyHold(bodies, None)
    hold.grow_to(announced=100, arrived=100)
    for _ in range(2):
        hold.grow_by_document(5_000)
        hold.grow_by_document(300)
        hold.grow_by(7)
        assert bodies.total == 5_407
        hold.give_back_documents()
        assert bodies.total == 107
        hold.give_back_documents()
        assert bodies.total == 107
        hold.grow_by(-7)
    hold.grow_by_document(5_000)
    hold.give_back()
    hold.give_back_documents()
    assert bodies.total == 0


@pytest.mark.asyncio
async def test_a_result_of_256_kib_is_cached_and_not_one_of_a_byte_more(harness):
    """As the cache would have it: in UTF-8, each letter as it is."""
    redis = fakeredis.FakeAsyncRedis(decode_responses=True)

    async def cached(tenant: str, text: str) -> bytes | None:
        [key] = await _documents(harness, DocumentTable(), {"d1": (text, {"page": 1})}, (tenant,), redis)
        assert (await harness.request("POST", "/v1/rag/query", key=key, json=QUESTION)).status_code == 200
        kept = [await redis.get(name) async for name in redis.scan_iter(f"{RAG_KEY_PREFIX}:{tenant_id_for_name(tenant)}:*")]
        return next((value.encode() for value in kept if value.startswith("[")), None)  # beside the documents' version

    short = await cached("short", "whale é")
    assert short is not None and "é".encode() in short
    room = 256 * KIB - len(short)
    assert len(await cached("exact", "whale é" + "a" * room) or b"") == 256 * KIB
    assert await cached("more", "whale é" + "a" * (room + 1)) is None


@pytest.mark.asyncio
async def test_a_result_cached_by_the_release_before_is_another_entry(harness):
    """Its metadata is an object there, and a text here: read across, one of the two would send the wrong one."""
    redis, tenant = fakeredis.FakeAsyncRedis(decode_responses=True), tenant_id_for_name("acme")
    [key] = await _documents(harness, DocumentTable(), {"d1": ("whale", {"page": 1})}, ("acme",), redis)
    version = await app.state.rag_service._versions.current(tenant, "faq")
    before = hashlib.sha256(json.dumps(["faq", version, settings.rag_top_k, "whale"]).encode()).hexdigest()
    entry = json.dumps([{"doc_id": "old", "content": "old", "score": 1.0, "source": "dense", "metadata": {"page": 1}}])
    await redis.set(f"{RAG_KEY_PREFIX}:{tenant}:{before}", entry)
    for _ in range(2):
        r = await harness.request("POST", "/v1/rag/query", key=key, json=QUESTION)
        assert [(d["doc_id"], d["metadata"]) for d in r.json()["results"]] == [("d1", {"page": 1})]
    assert await redis.get(f"{RAG_KEY_PREFIX}:{tenant}:{before}") == entry


@pytest.mark.asyncio
async def test_a_search_refused_amid_its_reading_has_given_back_its_connection():
    """Left to Python, the connection came back at some later turn of the event loop, and the next search waited for it."""
    class Lent(DocumentTable):
        lent = 0

        @contextlib.asynccontextmanager
        async def acquire(self, timeout=None):  # noqa: ASYNC109 - asyncpg's Pool.acquire names it
            self.lent += 1
            try:
                yield self
            finally:
                self.lent -= 1

    def refuse(size: int) -> None:
        assert table.lent == 1
        raise GatewayError(429, "no room")

    table = Lent()
    store = VectorStore(table)
    embedder = RAGEmbeddingService(api_key="test", transport=httpx.MockTransport(_embeddings))
    await store.upsert("t", "faq", [Document(id=str(i), content="whale", metadata={}) for i in range(3)])
    with counting_documents(refuse), pytest.raises(GatewayError):
        try:
            await RAGService(store, HybridRetriever(store, embedder)).query("t", "faq", "whale")
        finally:
            assert table.lent == 0


def test_each_document_goes_as_it_is_written_and_is_counted_before_the_next():
    """All of them held until the reply was whole were the search twice in memory."""
    documents = [{"doc_id": str(i), "content": "é" * i, "score": 0.5, "source": "dense", "metadata": "{}"} for i in range(4)]
    left, counted = [], []

    class Hold:
        def grow_by(self, size: int) -> None:
            left.append(len(documents))
            counted.append(size)

        def give_back_documents(self) -> None:
            left.append("all")

    reply = _search_reply(documents, "faq", Hold())
    assert left == [3, 2, 1, 0, "all"] and [d["content"] for d in json.loads(reply)["results"]] == ["", "é", "éé", "ééé"]
    assert sum(counted) == len(reply) - len(b'{"results":[],"namespace":"faq","count":4}')


def test_metadata_goes_out_as_other_replies_write_it():
    assert _json_text({"by": "é", "n": [1, 2.5]}) == '{"by":"é","n":[1,2.5]}'
