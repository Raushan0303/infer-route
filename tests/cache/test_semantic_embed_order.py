"""The semantic lookup embeds the prompt only when there is something stored to compare it with (X-SEMEMBED).

It used to embed first and read the index after, so every eligible request
paid an embedding round trip (up to the 2 s timeout when the endpoint is
slow) even for a tenant that had stored nothing: an embedding provider's
slowdown was added to every such chat call.
"""
import fakeredis
import pytest

from app.cache.semantic_cache import SemanticCache
from app.gateway.models import InferRouteMessage, InferRouteRequest, InferRouteResponse, InferRouteUsage


class CountingEmbedder:
    def __init__(self) -> None:
        self.calls = 0

    async def embed(self, text: str) -> list[float]:
        self.calls += 1
        return [1.0, float(len(text)), 0.5]


def _request(text: str = "what is the capital of France?") -> InferRouteRequest:
    return InferRouteRequest(model="gpt-4o-mini", messages=[InferRouteMessage(role="user", content=text)])


def _reply() -> InferRouteResponse:
    return InferRouteResponse(content="Paris", model="gpt-4o-mini", provider="openai",
                              usage=InferRouteUsage(input_tokens=10, output_tokens=2))


@pytest.mark.asyncio
async def test_a_tenant_with_nothing_stored_costs_no_embedding_call():
    embedder = CountingEmbedder()
    cache = SemanticCache(fakeredis.FakeAsyncRedis(decode_responses=True), embedder)
    assert await cache.get("t_empty", _request()) is None
    assert embedder.calls == 0


@pytest.mark.asyncio
async def test_an_index_whose_entries_all_expired_costs_no_embedding_call():
    redis = fakeredis.FakeAsyncRedis(decode_responses=True)
    embedder = CountingEmbedder()
    cache = SemanticCache(redis, embedder)
    await cache.set("t_old", _request(), _reply())
    for key in await redis.keys("*"):  # the entries expired; the index still names them
        if ":index:" not in key:
            await redis.delete(key)
    embedder.calls = 0

    assert await cache.get("t_old", _request()) is None
    assert embedder.calls == 0
    assert not await redis.keys("*:index:*")  # the stale ids were cleared, as before


@pytest.mark.asyncio
async def test_a_stored_answer_is_still_found_with_one_embedding_call():
    embedder = CountingEmbedder()
    cache = SemanticCache(fakeredis.FakeAsyncRedis(decode_responses=True), embedder)
    await cache.set("t_full", _request(), _reply())
    embedder.calls = 0

    hit = await cache.get("t_full", _request())

    assert hit is not None and hit.content == "Paris"
    assert embedder.calls == 1
