"""Two keys of one tenant ask the same question at once: each is held to its own limits (28 December).

The second waits on the first one's call. Retrieval makes the call larger
than the first key's daily cap, and its 402, with that key's cap in the
message, was the second key's answer too, which has room.
"""
import asyncio

import pytest

from app.auth.keys import Limits
from app.cache.coalescer import RequestCoalescer
from app.cache.exact_cache import ExactMatchCache
from app.cache.pipeline import CachePipeline
from app.main import app
from app.rag.rag_service import RetrievedDocuments
from tests.chaos.test_error_table import until
from tests.gateway.app_harness import reply


class LongContext:
    """A search that waits for `both` callers' requests to be in, then finds more text than a cent pays for."""

    def __init__(self):
        self.searches = 0
        self.go_on = asyncio.Event()

    async def query_with_usage(self, tenant, namespace, query, top_k=None):
        self.searches += 1
        await self.go_on.wait()
        document = {"doc_id": "a", "content": "word " * 4000, "score": 1.0, "source": "dense", "metadata": {}}
        return RetrievedDocuments([document], embedding_call=None)


@pytest.mark.asyncio
async def test_one_keys_budget_refusal_is_not_another_keys_answer(harness):
    adapter = harness.sonnet(reply(), reply())
    harness.keys_mode()
    harness.budgets()
    rag = LongContext()
    harness.set_state(rag_service=rag, cache_pipeline=CachePipeline(
        ExactMatchCache(harness.redis), None, RequestCoalescer(), app.state.routing_service))
    small = await harness.issue("acme", "small", limits=Limits(daily_usd=0.01))
    large = await harness.issue("acme", "large", limits=Limits(daily_usd=50))

    async def ask(key):
        return await harness.chat(key, messages=[{"role": "user", "content": "refunds?"}], namespace="faq",
                                  max_tokens=50)

    first = asyncio.create_task(ask(small))
    await until(lambda: rag.searches)
    others = [asyncio.create_task(ask(large)) for _ in range(2)]
    await asyncio.sleep(0.2)  # they wait on the first one's call
    assert rag.searches == 1
    rag.go_on.set()

    refused, *served = await asyncio.gather(first, *others)
    assert (refused.status_code, refused.json()["error"]["code"]) == (402, "budget_exceeded")
    assert [r.status_code for r in served] == [200, 200]
    assert len(adapter.requests) == 1  # and the two that pass still share one call
