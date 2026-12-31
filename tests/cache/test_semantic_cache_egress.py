"""The semantic cache's embedding call never stands between a request and its reply for long.

It embeds every eligible prompt before the call. With no OpenAI key it used
to call api.openai.com anyway (and fail), and where egress is dropped by a
firewall each request waited 20 s on two connects (the lookup and the write).
"""
import asyncio
import json
import time

import fakeredis
import httpx
import pytest
from fastapi.testclient import TestClient

from app.cache.coalescer import RequestCoalescer
from app.cache.embedding import EmbeddingService
from app.cache.exact_cache import ExactMatchCache
from app.cache.pipeline import CachePipeline
from app.cache.policy import CachePolicy
from app.cache.semantic_cache import SemanticCache
from app.core.config import settings
from app.gateway.models import InferRouteMessage, InferRouteRequest, InferRouteResponse, InferRouteUsage
from app.main import _semantic_cache_embeddings, app


def prompt(text="what is a token bucket?") -> InferRouteRequest:
    return InferRouteRequest(messages=[InferRouteMessage(role="user", content=text)], model="claude-sonnet-5-5")


def answer() -> InferRouteResponse:
    return InferRouteResponse(content="ok", model="claude-sonnet-5-5", provider="anthropic",
                              usage=InferRouteUsage(input_tokens=10, output_tokens=2))


class Redis:
    """The few calls the caches make, answering "nothing cached"."""

    async def get(self, key):
        return None

    async def smembers(self, key):
        return set()

    async def setex(self, *args):
        pass

    async def sadd(self, *args):
        pass

    async def expire(self, *args):
        pass


class Routing:
    async def route(self, request, extra_headers=None, preferred_provider=None, inputs=None):
        return answer()


def test_without_an_embedding_endpoint_the_gateway_runs_no_semantic_cache(monkeypatch):
    monkeypatch.setattr(settings, "openai_api_key", "")
    monkeypatch.setattr(settings, "cache_embedding_base_url", "")
    assert _semantic_cache_embeddings() is None
    with TestClient(app):
        pipeline = app.state.cache_pipeline
        assert pipeline is not None and pipeline._semantic is None  # the exact cache stays on


def test_the_gateway_tells_its_reply_caches_and_its_rag_cache_of_an_upsert_together():
    with TestClient(app):
        versions = app.state.cache_pipeline._documents
        assert versions is not None and app.state.rag_service._versions is versions


def test_another_embedding_endpoint_never_gets_the_openai_key(monkeypatch):
    monkeypatch.setattr(settings, "openai_api_key", "sk-openai-test")
    monkeypatch.setattr(settings, "cache_embedding_base_url", "http://embeddings.local/v1")
    monkeypatch.setattr(settings, "cache_embedding_api_key", "")
    service = _semantic_cache_embeddings()
    assert str(service._client.base_url) == "http://embeddings.local/v1/"
    assert "authorization" not in service._client.headers


@pytest.mark.asyncio
async def test_an_endpoint_that_never_answers_costs_a_request_at_most_the_timeout():
    async def tarpit(request):
        await asyncio.sleep(30)  # accepts, never answers

    service = EmbeddingService(timeout_s=0.1, transport=httpx.MockTransport(tarpit))
    started = time.monotonic()
    assert await SemanticCache(Redis(), service).get("t", prompt()) is None  # a miss, not a stall
    assert time.monotonic() - started < 2


class HeldEmbeddings:
    def __init__(self):
        self.release = asyncio.Event()
        self.embedded = 0

    async def embed(self, text):
        await self.release.wait()
        self.embedded += 1
        return [1.0, 0.0]


@pytest.mark.asyncio
async def test_a_reply_does_not_wait_for_its_semantic_write():
    embeddings = HeldEmbeddings()
    redis = Redis()
    semantic = SemanticCache(redis, embeddings)

    async def no_lookup(tenant_id, request, question):
        return None

    semantic.get = no_lookup  # this test is about the write
    pipeline = CachePipeline(ExactMatchCache(redis), semantic, RequestCoalescer(), Routing())
    response, source = await asyncio.wait_for(pipeline.process("t", prompt(), policy=CachePolicy(semantic=True)),
                                              timeout=1)
    assert (response.content, source) == ("ok", "upstream")
    assert embeddings.embedded == 0  # the write is still waiting on its embedding
    embeddings.release.set()
    await pipeline.drain()
    assert embeddings.embedded == 1
    assert not pipeline._semantic_writes  # a finished write is let go, not kept for the life of the process


@pytest.mark.asyncio
async def test_a_deleted_tenants_answer_still_being_written_goes_too():
    embeddings, redis = HeldEmbeddings(), fakeredis.FakeAsyncRedis(decode_responses=True)
    pipeline = CachePipeline(ExactMatchCache(redis), SemanticCache(redis, embeddings), RequestCoalescer(), Routing())
    await pipeline.process("t", prompt(), policy=CachePolicy(semantic=True))
    purge = asyncio.ensure_future(pipeline.forget_tenant("t"))
    await asyncio.sleep(0)  # the purge has begun, with the write still waiting on its embedding
    embeddings.release.set()
    assert await purge == 4  # the exact reply, the semantic one, its vector and the index
    await pipeline.drain()
    assert await redis.keys("*") == []


class CountedEmbeddings:
    def __init__(self):
        self.texts = []

    async def embed(self, text):
        self.texts.append(text)
        return [1.0, 0.0] if text == "first" else [0.0, 1.0]


@pytest.mark.asyncio
async def test_a_request_pays_for_one_embedding_not_one_to_look_and_one_to_store():
    embeddings, redis = CountedEmbeddings(), fakeredis.FakeAsyncRedis(decode_responses=True)
    pipeline = CachePipeline(ExactMatchCache(redis), SemanticCache(redis, embeddings), RequestCoalescer(), Routing())
    for text in ("first", "second"):
        assert (await pipeline.process("t", prompt(text), policy=CachePolicy(semantic=True)))[1] == "upstream"
        await pipeline.drain()
    assert embeddings.texts == ["first", "second"]


def _embeddings_answering(status: int, seen: list, **options) -> EmbeddingService:
    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(status, json={"data": [{"embedding": [1.0, 0.0]}], "usage": {"prompt_tokens": 1}})
    return EmbeddingService("http://embeddings.local/v1", transport=httpx.MockTransport(handle), **options)


@pytest.mark.asyncio
async def test_the_model_asked_is_the_one_the_partition_names_unless_another_is_given():
    seen: list[dict] = []
    default, other = _embeddings_answering(200, seen), _embeddings_answering(200, seen, model="other", dim=2)
    assert await default.embed("hi") == [1.0, 0.0] and await other.embed("hi") == [1.0, 0.0]
    assert [body["model"] for body in seen] == [settings.cache_embedding_model, "other"]
    assert (default.dim, other.dim) == (settings.cache_embedding_dim, 2)
    for service in (default, other):
        await service.close()
        assert service._client.is_closed  # or its connections stay open after the gateway stops


@pytest.mark.asyncio
async def test_an_error_reply_is_no_embedding_whatever_its_body_holds():
    with pytest.raises(httpx.HTTPStatusError):
        await _embeddings_answering(500, []).embed("hi")
