"""An upsert outdates everything cached from the documents before it: RAG results and replies (PERF-09)."""
import asyncio

import fakeredis
import pytest

from app.cache.coalescer import RequestCoalescer
from app.cache.exact_cache import ExactMatchCache
from app.cache.pipeline import CachePipeline
from app.cache.policy import CachePolicy
from app.cache.semantic_cache import SemanticCache
from app.core.config import settings
from app.gateway.models import InferRouteRequest, InferRouteResponse, InferRouteUsage
from app.rag.rag_service import RAGService
from app.rag.retriever import HybridRetriever
from app.rag.store import VectorStore
from app.rag.versions import DocumentVersions
from tests.postgres_server import migrated
from tests.rag.fake_postgres import NoRagTable


@pytest.fixture
def redis():
    return fakeredis.FakeAsyncRedis(decode_responses=True)


def rag(redis, versions=None) -> RAGService:
    store = VectorStore(NoRagTable())
    return RAGService(store, HybridRetriever(store), redis, versions)


async def price(service: RAGService, tenant="t", namespace="faq", **query) -> list[str]:
    return [doc["content"] for doc in await service.query(tenant, namespace, "price", **query)]


# --- The RAG cache ------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_query_after_an_upsert_gets_the_new_document(redis):
    service = rag(redis)
    await service.upsert("t", "faq", [{"id": "1", "content": "old price 10"}])
    assert await price(service) == ["old price 10"]
    await service.upsert("t", "faq", [{"id": "1", "content": "new price 99"}])
    assert await price(service) == ["new price 99"]


@pytest.mark.asyncio
async def test_an_upsert_outdates_its_own_namespace_only(redis):
    service = rag(redis)
    for tenant, namespace in (("t", "faq"), ("t", "blog"), ("u", "faq")):
        await service.upsert(tenant, namespace, [{"id": "1", "content": "price"}])
        await price(service, tenant, namespace)
    versions = service._versions
    before = {where: await versions.current(*where) for where in (("t", "faq"), ("t", "blog"), ("u", "faq"))}
    assert len(set(before.values())) == 3
    await service.upsert("t", "faq", [{"id": "1", "content": "price 2"}])
    after = {where: await versions.current(*where) for where in before}
    assert [where for where in before if before[where] != after[where]] == [("t", "faq")]


@pytest.mark.asyncio
async def test_a_query_for_more_documents_is_not_given_a_smaller_cached_result(redis):
    service = rag(redis)
    await service.upsert("t", "faq", [{"id": str(i), "content": f"price {i}"} for i in range(4)])
    assert len(await price(service, top_k=1)) == 1
    assert len(await price(service, top_k=4)) == 4
    assert len(await price(service, top_k=1)) == 1


@pytest.mark.asyncio
async def test_no_top_k_and_the_default_one_share_a_result(redis, monkeypatch):
    service = rag(redis)
    await service.upsert("t", "faq", [{"id": "1", "content": "price"}])
    await price(service)
    keys = await redis.keys("*")
    await price(service, top_k=settings.rag_top_k)
    assert sorted(await redis.keys("*")) == sorted(keys)


@pytest.mark.asyncio
async def test_a_namespace_with_a_colon_is_not_another_namespace_with_a_longer_query(redis):
    service = rag(redis)
    await service.upsert("t", "a:b", [{"id": "1", "content": "c secret"}])
    versions = service._versions
    await versions.current("t", "a:b")
    same = await redis.get(versions._key("t", "a:b"))
    await redis.set(versions._key("t", "a"), same)  # only the key's own parts may keep the two apart
    assert await service._cache_key("t", "a:b", "c", 3) != await service._cache_key("t", "a", "b:c", 3)


@pytest.mark.asyncio
async def test_a_result_is_kept_for_the_rag_cache_lifetime_and_a_version_for_longer(redis):
    service = rag(redis)
    await service.upsert("t", "faq", [{"id": "1", "content": "price"}])
    await price(service)
    lifetimes = {":version:" in key: await redis.ttl(key) for key in await redis.keys("*")}
    assert settings.rag_cache_ttl - 5 <= lifetimes[False] <= settings.rag_cache_ttl
    assert max(settings.rag_cache_ttl, settings.cache_ttl_seconds) * 2 < lifetimes[True]


# --- Several instances, one cache ----------------------------------------------


class Embedder:
    """One direction for every text, so dense search finds every document it can see."""

    def __init__(self):
        self.calls = 0

    async def embed_with_usage(self, texts):
        self.calls += 1
        return [[1.0, 0.0] for _ in texts], 1


class WideEmbedder:
    """Embedder, at the size of the rag_documents column."""

    async def embed_with_usage(self, texts):
        return [[1.0] + [0.0] * (settings.rag_embedding_dim - 1) for _ in texts], 1


def instance(redis, *, embedder=None, persisted=True) -> RAGService:
    """A gateway process: a store and versions of its own, with the cache of `redis` shared."""
    store = VectorStore(NoRagTable())

    async def persist(*args):
        return persisted

    store._persist = persist
    return RAGService(store, HybridRetriever(store, embedder), redis)


async def store_price(service: RAGService, content: str) -> None:
    await service.upsert("t", "faq", [{"id": "1", "content": content}], [[1.0, 0.0]])


@pytest.mark.asyncio
@pytest.mark.parametrize("how", [{"persisted": True}, {"embedder": Embedder(), "persisted": False}],
                         ids=["keyword search only", "Postgres did not take the document"])
async def test_an_instance_that_cannot_find_a_new_document_does_not_answer_for_the_one_that_can(redis, how):
    """The reported fault (CACHE-SK7): the other instance's poorer result was cached for both."""
    took_it, other = instance(redis, **how), instance(redis, **how)
    await store_price(took_it, "price 10")
    assert await price(other) == []
    assert await price(took_it) == ["price 10"]
    assert await price(other) == []  # nor the other way round: each answers from what it can find
    took_it._retriever.retrieve = None  # its own result is still cached for itself
    assert await price(took_it) == ["price 10"]


@pytest.mark.asyncio
async def test_a_chat_reply_is_not_shared_between_instances_that_find_different_documents(redis):
    took_it, other = instance(redis), instance(redis)
    await store_price(took_it, "price 10")
    without_it, _ = replies(redis, other._versions)
    with_it, model = replies(redis, took_it._versions)
    assert (await answered(without_it, chat(namespace="faq")))[1] == "upstream"
    assert (await answered(with_it, chat(namespace="faq")))[1] == "upstream"
    assert (await answered(with_it, chat(namespace="faq")))[1] == "exact"
    assert len(model.requests) == 1


@pytest.mark.asyncio
async def test_instances_share_results_while_every_one_can_find_every_document(redis):
    embedder = Embedder()
    one, two = instance(redis, embedder=embedder), instance(redis, embedder=embedder)
    await store_price(one, "price 10")
    assert await price(one) == await price(two) == ["price 10"]
    assert embedder.calls == 1


@pytest.mark.asyncio
async def test_results_are_shared_again_once_postgres_has_the_document(redis):
    embedder = Embedder()
    one, two = instance(redis, embedder=embedder, persisted=False), instance(redis, embedder=embedder)
    await store_price(one, "price 10")
    assert await one._versions.current("t", "faq") != await two._versions.current("t", "faq")
    assert await one._versions.current("t", "blog") == await two._versions.current("t", "blog")  # that namespace only

    async def persist(*args):
        return True

    one._store._persist = persist
    await store_price(one, "price 10")
    assert await one._versions.current("t", "faq") == await two._versions.current("t", "faq")


@pytest.mark.asyncio
async def test_two_instances_on_one_postgres(fresh_dsn, redis):
    """The same, with nothing stubbed but the embeddings: rows in Postgres, and each instance's own keyword index."""
    db = await migrated(fresh_dsn)
    try:
        for namespace, embedder, second_finds in (("keywords", None, ["price 10"]),
                                                  ("vectors", WideEmbedder(), ["price 10", "price note"])):
            stores = [VectorStore(db), VectorStore(db)]
            one, two = (RAGService(store, HybridRetriever(store, embedder), redis) for store in stores)
            vectors = await embedder.embed_with_usage(["x"]) if embedder else [None]
            await one.upsert("t", namespace, [{"id": "1", "content": "price 10"}], vectors[0])
            await stores[1].warm()
            await one.upsert("t", namespace, [{"id": "2", "content": "price note"}], vectors[0])
            assert sorted(await price(two, namespace=namespace)) == second_finds
            assert sorted(await price(one, namespace=namespace)) == ["price 10", "price note"]
    finally:
        await db.close()


# --- The version itself -------------------------------------------------------


@pytest.mark.asyncio
async def test_a_version_redis_lost_never_comes_back(redis):
    """Why it is a token and no count: a count that restarts reaches numbers whose answers are still cached."""
    versions = DocumentVersions(redis)
    seen = set()
    for _ in range(3):
        seen.add(await versions.current("t", "faq"))
        await redis.delete(versions._key("t", "faq"))  # evicted
        seen.add(await versions.current("t", "faq"))
        assert await versions.outdate("t", "faq")
    assert len(seen) == 6


@pytest.mark.asyncio
async def test_readers_at_once_agree_on_the_first_version(redis):
    named = await asyncio.gather(*(DocumentVersions(redis).current("t", "faq") for _ in range(8)))
    assert len(set(named)) == 1 and named[0]


class Outage:
    """fakeredis that fails every command while `down`."""

    def __init__(self, redis):
        self._redis = redis
        self.down = False

    def __getattr__(self, name):
        real = getattr(self._redis, name)

        async def call(*args, **kwargs):
            if self.down:
                raise ConnectionError("redis is away")
            return await real(*args, **kwargs)
        return call


@pytest.mark.asyncio
async def test_an_upsert_during_a_redis_outage_still_outdates_the_cache_when_redis_is_back(redis):
    flaky = Outage(redis)
    service = rag(flaky)
    await service.upsert("t", "faq", [{"id": "1", "content": "old price"}])
    assert await price(service) == ["old price"]
    flaky.down = True
    await service.upsert("t", "faq", [{"id": "1", "content": "new price"}])  # stored: the cache is not the store
    assert await price(service) == ["new price"]  # and nothing cached is trusted meanwhile
    flaky.down = False
    assert await price(service) == ["new price"]


@pytest.mark.asyncio
async def test_an_upsert_cut_off_at_its_deadline_outdates_the_cache(redis):
    """The write may have reached Postgres: a cancel must not leave the old answers standing."""
    service = rag(redis)
    before = await service._versions.current("t", "faq")
    started = asyncio.Event()

    async def hangs(*args, **limit):
        started.set()
        await asyncio.Event().wait()

    service._store.upsert = hangs
    upsert = asyncio.create_task(service.upsert("t", "faq", [{"id": "1", "content": "x"}]))
    await started.wait()
    upsert.cancel()
    with pytest.raises(asyncio.CancelledError):
        await upsert
    assert await service._versions.current("t", "faq") != before


# --- The reply caches ----------------------------------------------------------


class Model:
    """Answers with the number of the call, so a reused answer shows."""

    def __init__(self):
        self.requests = []

    async def route(self, request, **kwargs):
        self.requests.append(request)
        return InferRouteResponse(content=f"answer {len(self.requests)}", model="m", provider="p",
                                  usage=InferRouteUsage(input_tokens=1, output_tokens=1))


class SameVector:
    async def embed(self, text):
        return [1.0, 0.0]


def chat(text="what does it cost?", **fields) -> InferRouteRequest:
    return InferRouteRequest.model_validate({"model": "m", "messages": [{"role": "user", "content": text}], **fields})


def replies(redis, versions) -> tuple[CachePipeline, Model]:
    model = Model()
    return CachePipeline(ExactMatchCache(redis), SemanticCache(redis, SameVector()), RequestCoalescer(), model,
                         versions), model


async def answered(pipeline, request, **policy) -> tuple[str, str]:
    response, source = await pipeline.process("t", request, policy=CachePolicy(semantic=True, **policy))
    await pipeline.drain()
    return response.content, source


@pytest.mark.asyncio
async def test_an_upsert_outdates_the_exact_and_the_semantic_answers(redis):
    versions = DocumentVersions(redis)
    service = rag(redis, versions)
    pipeline, model = replies(redis, versions)
    faq, bare = chat(namespace="faq"), chat()
    assert await answered(pipeline, faq) == ("answer 1", "upstream")
    assert await answered(pipeline, bare) == ("answer 2", "upstream")
    assert await answered(pipeline, faq) == ("answer 1", "exact")
    assert await answered(pipeline, chat("how much is it?", namespace="faq")) == ("answer 1", "semantic")

    await service.upsert("t", "faq", [{"id": "1", "content": "new price"}])

    assert await answered(pipeline, chat("how much is it?", namespace="faq")) == ("answer 3", "upstream")
    assert await answered(pipeline, chat("and the price?", namespace="faq")) == ("answer 3", "semantic")
    assert await answered(pipeline, bare) == ("answer 2", "exact")  # no documents behind this one
    assert model.requests[0].namespace == "faq"  # the version is in the keys only, never in the request sent on


@pytest.mark.asyncio
async def test_a_call_in_flight_from_before_an_upsert_is_not_shared_after_it(redis):
    versions = DocumentVersions(redis)
    pipeline, model = replies(redis, versions)
    release, real = asyncio.Event(), model.route
    reached = asyncio.Queue()

    async def held(request, **kwargs):
        reached.put_nowait(request)
        await release.wait()
        return await real(request, **kwargs)

    model.route = held
    early = asyncio.create_task(answered(pipeline, chat(namespace="faq")))
    await reached.get()
    await versions.outdate("t", "faq")
    late = asyncio.create_task(answered(pipeline, chat(namespace="faq")))
    async with asyncio.timeout(10):
        await reached.get()  # a call of its own
    release.set()
    assert {source for _, source in await asyncio.gather(early, late)} == {"upstream"}


@pytest.mark.asyncio
async def test_no_cached_answer_is_read_or_kept_when_the_version_cannot_be_read(redis):
    flaky = Outage(redis)
    versions = DocumentVersions(flaky)
    pipeline, model = replies(redis, versions)  # the reply caches themselves still work
    assert (await answered(pipeline, chat(namespace="faq")))[1] == "upstream"
    keys = sorted(await redis.keys("*"))
    flaky.down = True
    assert await answered(pipeline, chat(namespace="faq")) == ("answer 2", "upstream")
    assert sorted(await redis.keys("*")) == keys
    assert await answered(pipeline, chat()) == ("answer 3", "upstream")  # without documents nothing changes
    assert await answered(pipeline, chat()) == ("answer 3", "exact")


@pytest.mark.asyncio
async def test_no_store_asks_redis_nothing(redis):
    flaky = Outage(redis)
    versions = DocumentVersions(flaky)
    pipeline, _ = replies(redis, versions)
    assert (await answered(pipeline, chat(namespace="faq"), read=False, write=False))[1] == "upstream"
    assert await redis.keys("*") == []


@pytest.mark.asyncio
async def test_a_version_named_meanwhile_by_another_reader_is_kept(redis):
    """Two instances find no version at once: whoever is second must take the first one's name, not replace it."""
    versions, other = DocumentVersions(redis), DocumentVersions(redis)
    named = []
    real_set = redis.set

    async def set_after_the_other(*args, **kwargs):
        redis.set = real_set
        named.append(await other.current("t", "faq"))
        return await real_set(*args, **kwargs)

    redis.set = set_after_the_other
    assert [await versions.current("t", "faq")] == named


@pytest.mark.asyncio
async def test_a_change_redis_could_not_be_told_of_is_told_before_the_next_version_is_trusted(redis):
    flaky = Outage(redis)
    versions = DocumentVersions(flaky)
    before = await versions.current("t", "faq")
    flaky.down = True
    assert await versions.outdate("t", "faq") is False
    flaky.down = False
    after = await versions.current("t", "faq")
    assert after is not None and after != before
    assert await versions.current("t", "faq") == after  # told once: the caches work again


class SlowReplies:
    """fakeredis whose deletes are done at once, and answered (or failed) when the test says."""

    def __init__(self, redis):
        self._redis = redis
        self.answers: list[asyncio.Future] = []
        self.asked: asyncio.Queue = asyncio.Queue()  # one item for each delete that has begun

    def __getattr__(self, name):
        return getattr(self._redis, name)

    async def delete(self, *keys):
        answer = asyncio.get_running_loop().create_future()
        self.answers.append(answer)
        if len(self.answers) == 1:  # only the first reaches Redis
            await self._redis.delete(*keys)
        self.asked.put_nowait(keys)
        await answer


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["fails", "is cancelled", "is still waiting"])
async def test_an_upsert_that_was_told_does_not_hide_a_later_one_that_was_not(redis, ending):
    slow = SlowReplies(redis)
    versions = DocumentVersions(slow)
    first = asyncio.create_task(versions.outdate("t", "faq"))
    await slow.asked.get()
    # Another instance names a version, and caches the documents the second upsert is about to replace.
    outdated = await DocumentVersions(redis).current("t", "faq")
    second = asyncio.create_task(versions.outdate("t", "faq"))
    await slow.asked.get()
    if ending == "fails":
        slow.answers[1].set_exception(ConnectionError("redis is away"))
        assert await second is False
    elif ending == "is cancelled":
        second.cancel()
        await asyncio.gather(second, return_exceptions=True)
    slow.answers[0].set_result(None)  # the first one's reply comes last
    assert await first is True

    slow.delete = redis.delete  # Redis is well again
    assert await versions.current("t", "faq") not in (None, outdated)
    second.cancel()


@pytest.mark.asyncio
async def test_a_namespace_told_leaves_no_note_behind(redis):
    versions = DocumentVersions(redis)
    await asyncio.gather(*(versions.outdate("t", f"n{i % 3}") for i in range(9)))
    assert not versions._untold


@pytest.mark.asyncio
async def test_a_chat_without_a_namespace_asks_for_no_version_and_one_without_rag_needs_none(redis):
    class NeverAsked:
        async def current(self, tenant_id, namespace):
            raise AssertionError("a round trip for nothing")

    pipeline, _ = replies(redis, NeverAsked())
    assert (await answered(pipeline, chat()))[1] == "upstream"
    without_rag, _ = replies(redis, None)
    assert (await answered(without_rag, chat(namespace="faq")))[1] == "upstream"
    assert (await answered(without_rag, chat(namespace="faq")))[1] == "exact"


@pytest.mark.asyncio
async def test_a_fresh_answer_asked_for_with_no_cache_serves_the_next_caller_until_an_upsert(redis):
    versions = DocumentVersions(redis)
    pipeline, _ = replies(redis, versions)
    faq = chat(namespace="faq")
    assert await answered(pipeline, faq) == ("answer 1", "upstream")
    assert await answered(pipeline, faq, read=False) == ("answer 2", "upstream")
    assert await answered(pipeline, faq) == ("answer 2", "exact")  # kept under the version it was made for
    await versions.outdate("t", "faq")
    assert await answered(pipeline, faq) == ("answer 3", "upstream")
