"""What is made while Postgres is away is served once, and never cached (CACHE-SK10); sharing returns (CACHE-SK11)."""
import asyncio
from types import SimpleNamespace

import fakeredis
import pytest

from app.cache.coalescer import RequestCoalescer
from app.cache.exact_cache import ExactMatchCache
from app.cache.pipeline import CachePipeline
from app.cache.policy import CachePolicy
from app.cache.semantic_cache import SemanticCache
from app.core.config import settings
from app.core.database import DatabaseUnavailable
from app.gateway.models import InferRouteMessage, InferRouteRequest, InferRouteResponse, InferRouteUsage
from app.rag import store as store_module
from app.rag.degraded import note_degraded_search, watching_searches
from app.rag.rag_service import RAGService
from app.rag.retriever import HybridRetriever
from app.rag.store import VectorStore
from tests.postgres_server import migrated
from tests.rag.fake_postgres import DocumentTable, Link, NoRagTable

VECTOR = [1.0] + [0.0] * (settings.rag_embedding_dim - 1)
WITH_DOCUMENT, WITHOUT = "it costs 10", "I do not know"


class Embedder:
    """The same direction for every text: dense search finds each document Postgres has."""

    def __init__(self):
        self.calls = 0

    async def embed_with_usage(self, texts):
        self.calls += 1
        return [VECTOR for _ in texts], 1

    async def embed(self, text):
        return VECTOR


class Instance:
    """One gateway process: its own memory and link to Postgres, on the cache all share."""

    def __init__(self, redis, database, embedder=None):
        self.link = Link(database)
        self.embedder = embedder or Embedder()
        self.store = VectorStore(self.link)
        self.rag = RAGService(self.store, HybridRetriever(self.store, self.embedder), redis)
        self.replies = CachePipeline(ExactMatchCache(redis), SemanticCache(redis, self.embedder), RequestCoalescer(),
                                     self, self.rag._versions)

    async def route(self, request, **kwargs):
        """The model: it knows the price only from the document."""
        told = "price 10" in str(request.messages[-1].content)
        return InferRouteResponse(content=WITH_DOCUMENT if told else WITHOUT, model="m", provider="p",
                                  usage=InferRouteUsage(input_tokens=1, output_tokens=1))

    async def take(self, content="price 10", doc_id="1") -> bool:
        return (await self.rag.upsert("t", "faq", [{"id": doc_id, "content": content}], [VECTOR])).persisted

    async def search(self) -> list[str]:
        return [doc["content"] for doc in await self.rag.query("t", "faq", "how much is it?")]

    async def chat(self, text="how much is it?", **policy) -> tuple[str, str]:
        async def with_documents(request):
            found = await asyncio.create_task(self.rag.query("t", "faq", "how much is it?"))
            context = " ".join(doc["content"] for doc in found)
            return request.model_copy(update={"messages": [InferRouteMessage(role="user", content=context + text)]})

        request = InferRouteRequest(model="m", namespace="faq",
                                    messages=[InferRouteMessage(role="user", content=text)])
        reply, source = await self.replies.process("t", request, transform=with_documents,
                                                   policy=CachePolicy(semantic=True, **policy))
        await self.replies.drain()
        return reply.content, source


@pytest.fixture
def redis():
    return fakeredis.FakeAsyncRedis(decode_responses=True)


async def _one_away_then_back(redis, database, *, index_loaded: bool) -> None:
    a, b = Instance(redis, database), Instance(redis, database)
    assert await a.take() is True
    if index_loaded:
        await b.store.warm()
    b.link.cut = True
    assert await b.search() == []
    assert await b.chat() == (WITHOUT, "upstream")
    assert await b.chat(read=False) == (WITHOUT, "upstream")  # nor by a caller that reads no cache
    b.link.cut = False
    assert await a.search() == await b.search() == ["price 10"]
    assert await a.chat() == (WITH_DOCUMENT, "upstream")
    assert await b.chat() == (WITH_DOCUMENT, "exact")  # what is made with Postgres there is shared as before
    assert await b.chat("what does it cost?") == (WITH_DOCUMENT, "semantic")
    assert b.embedder.calls == 3  # its searches: three while away, and none since


@pytest.mark.asyncio
@pytest.mark.parametrize("index_loaded", [False, True])
async def test_a_result_made_while_postgres_is_away_is_not_served_once_it_is_back(redis, index_loaded):
    await _one_away_then_back(redis, DocumentTable(), index_loaded=index_loaded)


@pytest.mark.asyncio
@pytest.mark.parametrize("index_loaded", [False, True])
async def test_the_same_on_a_real_postgres(fresh_dsn, redis, index_loaded):
    db = await migrated(fresh_dsn)
    try:
        await _one_away_then_back(redis, db, index_loaded=index_loaded)
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_a_text_that_could_not_be_read_from_postgres_is_not_cached(redis):
    """Postgres goes away between the search and the read of what it found: the result is left out, not empty."""
    a, b = Instance(redis, DocumentTable()), Instance(redis, DocumentTable())
    b.link.table = a.link.table
    await a.take()
    dense = b.store.query_dense

    async def then_away(*args):
        found = await dense(*args)
        b.link.cut = True
        return found

    b.store.query_dense = then_away
    assert await b.search() == []
    assert await a.search() == ["price 10"]


@pytest.mark.asyncio
async def test_a_postgres_without_a_rag_table_is_not_away(redis):
    """No pgvector: memory is all there is, for good, and searches in it are cached as before."""
    one = Instance(redis, NoRagTable())
    assert await one.store.warm() == 0  # as at every start: its index is complete, and not still being filled
    assert await one.take() is False
    assert await one.search() == await one.search() == ["price 10"]
    assert one.embedder.calls == 1
    assert (await one.chat(), await one.chat()) == ((WITH_DOCUMENT, "upstream"), (WITH_DOCUMENT, "exact"))


@pytest.mark.asyncio
async def test_a_search_of_a_keyword_index_still_being_filled_is_not_cached(redis):
    """A start while Postgres is away: what is searched then is missing it all. Once it is back a search loads it."""
    table = DocumentTable()
    await Instance(redis, table).take("much 10")
    started = Instance(redis, table)
    started.rag._retriever._embedding_service = None  # keyword search only
    started.link.cut = True
    with pytest.raises(DatabaseUnavailable):
        await started.store.warm()
    assert await started.search() == []
    started.link.cut = False
    results = [key for key in await redis.keys("*") if ":version:" not in key]
    assert results == []
    assert await started.search() == ["much 10"]
    assert [key for key in await redis.keys("*") if ":version:" not in key] != []  # and from now on it is


@pytest.mark.asyncio
async def test_only_the_searches_inside_a_watch_are_noted_and_each_watch_around_one_hears_it():
    note_degraded_search()  # nobody watches: nothing to tell
    with watching_searches() as outer:
        with watching_searches() as earlier:
            pass
        with watching_searches() as inner:
            async def search():
                note_degraded_search()
            await asyncio.create_task(search())
    with watching_searches() as later:
        pass
    assert [watch.degraded for watch in (outer, inner, earlier, later)] == [True, True, False, False]


# --- An unpersisted upsert whose retry reached another instance (CACHE-SK11) ----


async def _apart(one: Instance, two: Instance) -> bool:
    return await one.rag._versions.current("t", "faq") != await two.rag._versions.current("t", "faq")


async def _unpersisted_then_retried(redis, database, retried="price 10") -> tuple[Instance, Instance]:
    a, b = Instance(redis, database), Instance(redis, database)
    a.link.cut = True
    assert await a.take() is False
    assert await b.take(retried) is True
    a.link.cut = False
    assert await _apart(a, b)
    return a, b


@pytest.mark.asyncio
async def test_sharing_returns_when_another_instance_stored_the_document(redis):
    a, b = await _unpersisted_then_retried(redis, DocumentTable())
    assert await a.search() == ["price 10"]
    assert not await _apart(a, b)
    assert await a.search() == await b.search() == ["price 10"]
    assert a.embedder.calls + b.embedder.calls == 2  # one before sharing returned, one for both since


@pytest.mark.asyncio
@pytest.mark.parametrize("retried, apart", [("price 10", False), ("price 99", True)])
async def test_the_same_check_on_a_real_postgres(fresh_dsn, redis, retried, apart):
    """With another text there, this instance can still find the old one by its words: it stays apart."""
    db = await migrated(fresh_dsn)
    try:
        a, b = await _unpersisted_then_retried(redis, db, retried)
        assert await a.search() == [retried]
        assert await _apart(a, b) is apart
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_postgres_is_asked_about_unpersisted_documents_now_and_then_not_at_each_search(redis, monkeypatch):
    table = DocumentTable()
    a, b = await _unpersisted_then_retried(redis, table, "price 99")
    for tenants_question in range(3):
        await a.rag.query("t", "faq", f"question {tenants_question}")
    assert table.asked == 1
    monkeypatch.setattr(store_module, "_RECHECK_EVERY_S", 0)
    await a.rag.query("t", "faq", "a later question")
    assert table.asked == 2 and await _apart(a, b)
    await b.take()
    await a.rag.query("t", "faq", "one after the text is the same")
    assert table.asked == 3 and not await _apart(a, b)
    await a.rag.query("t", "faq", "with nothing left to ask about")
    assert table.asked == 3


@pytest.mark.asyncio
async def test_the_wait_between_two_questions_is_over_after_just_that_time_and_ends_with_the_documents(
        redis, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(store_module, "time", SimpleNamespace(monotonic=lambda: now[0]))
    table = DocumentTable()
    a, b = await _unpersisted_then_retried(redis, table, "price 99")
    asked = []
    for now[0] in (1000.0, 1029.0, 1030.0):
        await a.store.recheck_unpersisted("t", "faq")
        asked.append(table.asked)
    assert asked == [1, 1, 2]

    assert await a.store.delete("t", "faq", ["1"]) == 1
    a.link.cut = True
    await a.take("price 11")
    a.link.cut = False
    await a.store.recheck_unpersisted("t", "faq")
    assert table.asked == 3, "another document waited for the time of one that is deleted"

    await b.take("price 11")
    now[0] = 1060.0
    await a.store.recheck_unpersisted("t", "faq")
    assert table.asked == 4 and not a.store.holds_unpersisted("t", "faq")
    a.link.cut = True
    await a.take("price 12")
    a.link.cut = False
    await a.store.recheck_unpersisted("t", "faq")
    assert table.asked == 5, "a later document waited for the time of one that is stored"


@pytest.mark.asyncio
async def test_a_check_postgres_does_not_answer_fails_no_search(redis):
    table = DocumentTable()
    a, b = await _unpersisted_then_retried(redis, table)
    real = table.fetch

    async def fetch(sql, *args):
        if "digest" in sql:
            raise ConnectionError("gone in between")
        return await real(sql, *args)

    table.fetch = fetch
    assert await a.search() == ["price 10"]
    assert await _apart(a, b)


@pytest.mark.asyncio
async def test_a_deletion_counts_what_only_this_process_has_too():
    a = Instance(fakeredis.FakeAsyncRedis(decode_responses=True), DocumentTable())
    for doc_id, a.link.cut in (("1", False), ("2", False), ("3", True)):
        await a.take(doc_id=doc_id)
    a.link.cut = False
    assert await a.store.delete("t", "faq") == 3 and await a.store.delete("t", "faq") == 0
