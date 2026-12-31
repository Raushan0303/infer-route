"""SemanticCache against a real Redis: lookups evict nothing, writes keep the cap, and all of it can be deleted."""
import asyncio
import os
import uuid

import pytest
import pytest_asyncio
import redis.asyncio as aioredis

from app.cache.semantic_cache import SemanticCache, semantic_partition
from app.core.config import settings
from app.gateway.models import InferRouteMessage, InferRouteRequest, InferRouteResponse, InferRouteUsage

REDIS_URL = os.environ.get("INFERROUTE_TEST_REDIS_URL", "redis://localhost:6390/0")
RESP = InferRouteResponse(content="x", model="m", provider="p", usage=InferRouteUsage(input_tokens=1, output_tokens=1))


class Emb:
    async def embed(self, text):
        return [float(ord(c)) for c in text.ljust(8)[:8]]


def req(text):
    return InferRouteRequest(model="m", messages=[InferRouteMessage(role="user", content=text)])


@pytest_asyncio.fixture
async def stored():
    """(cache, tenant, redis), with 20 entries stored; the tenant's keys go afterwards."""
    redis = aioredis.from_url(REDIS_URL, decode_responses=True)
    try:
        await redis.ping()
    except Exception:
        pytest.skip("redis not reachable")
    cache, tenant = SemanticCache(redis, Emb()), f"t-{uuid.uuid4().hex[:6]}"
    for i in range(20):
        await cache.set(tenant, req(f"prompt{i:02d}"), RESP)
    yield cache, tenant, redis
    await cache.forget_tenant(tenant)
    await redis.aclose()


def index_of(cache, tenant):
    return cache._index_key(tenant, None, semantic_partition(req("x")))


@pytest.mark.asyncio
async def test_a_lookup_evicts_nothing(stored):
    # An early-expiry roll used to delete entries on lookups: 1000 stored, 822 left after 30 (PERF-10).
    cache, tenant, redis = stored
    for _ in range(30):
        assert await cache.get(tenant, req("prompt05")) is not None
    assert await redis.scard(index_of(cache, tenant)) == 20


@pytest.mark.asyncio
async def test_writers_at_once_leave_no_more_than_the_cap(stored, monkeypatch):
    cache, tenant, redis = stored
    monkeypatch.setattr(cache, "_max_entries", 5)
    await asyncio.gather(*(cache.set(tenant, req(f"more{i:02d}"), RESP) for i in range(10)))
    index = index_of(cache, tenant)
    assert await redis.scard(index) == 5
    keys = [key async for key in redis.scan_iter(match=f"cache:semantic:{tenant}:*", count=1000)]
    assert len(keys) == 10  # 5 replies and 5 vectors
    assert 0 < await redis.ttl(index) <= settings.cache_ttl_seconds * 1.1 + 60


@pytest.mark.asyncio
async def test_forgetting_a_tenant_leaves_none_of_its_keys(stored):
    cache, tenant, redis = stored
    assert await cache.forget_tenant(tenant) == 41  # 20 replies, 20 vectors, the index
    assert [key async for key in redis.scan_iter(match=f"*{tenant}*", count=1000)] == []
