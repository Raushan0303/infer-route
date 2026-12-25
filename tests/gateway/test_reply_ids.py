"""Every reply has its own id, a reused one included (PERF-17).

A reply served from the cache, or shared with a coalesced follower, kept the
id of the call that produced it, so two calls answered with the same
chatcmpl id. A client or a log that keys on the id merged or dropped one of
them. The id of the reply that was reused is still in x_routing.cached_from.
"""
import asyncio

import pytest

from app.cache.coalescer import RequestCoalescer
from app.cache.exact_cache import ExactMatchCache
from app.cache.pipeline import CachePipeline
from tests.gateway.app_harness import FakeAdapter, reply

UPSTREAM_ID = "msg_upstream_1"


def _with_cache(harness, adapter) -> None:
    """`adapter` serves Sonnet behind the real cache pipeline: the exact cache and the coalescer."""
    service = harness.providers(anthropic=("claude-sonnet-5-5", ("claude-*",), adapter))
    harness.set_state(cache_pipeline=CachePipeline(ExactMatchCache(harness.redis), None, RequestCoalescer(), service))


@pytest.mark.asyncio
async def test_a_cached_reply_has_an_id_of_its_own(harness):
    adapter = FakeAdapter(reply(id=UPSTREAM_ID))
    _with_cache(harness, adapter)
    first = (await harness.chat()).json()
    second = (await harness.chat()).json()

    assert len(adapter.requests) == 1 and second["x_routing"]["cache_status"] == "exact"
    assert first["id"] == UPSTREAM_ID
    assert second["id"] != UPSTREAM_ID and second["id"].startswith("chatcmpl-")
    assert second["x_routing"]["cached_from"] == UPSTREAM_ID
    assert "cached_from" not in first["x_routing"]


@pytest.mark.asyncio
async def test_coalesced_followers_each_get_an_id_of_their_own(harness):
    release, called = asyncio.Event(), asyncio.Event()

    class SlowAdapter:
        def __init__(self):
            self.requests = []

        async def complete(self, request, extra_headers=None):
            self.requests.append(request)
            called.set()
            await release.wait()
            return reply(id=UPSTREAM_ID)

        async def close(self):
            pass

    adapter = SlowAdapter()
    _with_cache(harness, adapter)
    calls = [asyncio.ensure_future(harness.chat()) for _ in range(3)]
    async with asyncio.timeout(5):
        await called.wait()
    await asyncio.sleep(0.05)  # the other two have joined the call in flight
    release.set()
    bodies = [(await call).json() for call in calls]

    assert len(adapter.requests) == 1
    assert sorted(b["x_routing"]["cache_status"] for b in bodies) == ["coalesced", "coalesced", "upstream"]
    assert len({b["id"] for b in bodies}) == 3
