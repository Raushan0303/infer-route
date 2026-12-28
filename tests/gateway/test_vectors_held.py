"""The memory of the vectors a call asks for counts with its body, before the call is made.

2,048 one-letter inputs are 20 KB sent and 90 to 160 MiB of vectors held: one
tenant's 30 calls in flight took more than the process may have.
"""
import asyncio
import json

import httpx
import pytest

from app.cache.embedding import EmbeddingService
from app.core.config import settings
from app.rag.embeddings import RAGEmbeddingService
from app.rag.rag_service import RAGService
from app.rag.retriever import HybridRetriever
from app.rag.store import VectorStore
from tests.gateway.app_harness import until
from tests.rag.test_store import _UnreachableDatabase

INPUTS = 2048


class SlowEmbeddings:
    def __init__(self):
        self.calls = 0
        self.answer = asyncio.Event()

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        await self.answer.wait()
        inputs = json.loads(request.content)["input"]
        return httpx.Response(200, json={"data": [{"index": i, "embedding": [0.5] * 1536} for i in range(len(inputs))],
                                         "usage": {"prompt_tokens": len(inputs), "total_tokens": len(inputs)}})


CALLS = {
    "/v1/embeddings": lambda n: {"input": ["a"] * n},
    "/v1/rag/upsert": lambda n: {"namespace": "faq", "documents": [{"id": str(i), "content": "a"} for i in range(n)]},
}


@pytest.mark.asyncio
@pytest.mark.parametrize("path", CALLS)
async def test_a_tenant_s_large_embeddings_are_held_to_its_share_of_the_memory(harness, path):
    harness.keys_mode()
    provider = SlowEmbeddings()
    embedder = RAGEmbeddingService(api_key="test", transport=httpx.MockTransport(provider))
    store = VectorStore(_UnreachableDatabase())
    harness.set_state(rag_embedding=embedder,
                      rag_service=RAGService(store, HybridRetriever(store, embedder), None))
    noisy, quiet = await harness.issue("noisy"), await harness.issue("quiet")
    large = [asyncio.create_task(harness.request("POST", path, key=noisy, json=CALLS[path](INPUTS))) for _ in range(6)]
    await until(lambda: provider.calls + sum(task.done() for task in large) == 6)
    other = asyncio.create_task(harness.request("POST", path, key=quiet, json=CALLS[path](100)))
    await until(lambda: provider.calls + sum(task.done() for task in [*large, other]) == 7)
    assert provider.calls == 2  # the noisy tenant's first, and the quiet one's: a refused call was not sent
    provider.answer.set()
    answers = await asyncio.gather(*large)
    assert sorted(r.status_code for r in answers) == [200, 429, 429, 429, 429, 429]
    refused = next(r for r in answers if r.status_code == 429)
    assert refused.json()["error"]["code"] == "tenant_concurrency_limit" and refused.headers["Retry-After"] == "1"
    assert (await other).status_code == 200
    assert (await harness.request("POST", path, key=noisy, json=CALLS[path](INPUTS))).status_code == 200  # given back


@pytest.mark.asyncio
async def test_every_call_in_flight_finds_a_connection_to_the_embeddings_api(monkeypatch):
    """Of httpx's own 100, one tenant with a large plan could hold all, and the others' calls waited for a 504."""
    monkeypatch.setattr(settings, "gateway_max_in_flight", 300)
    for service in (RAGEmbeddingService(api_key="test"), EmbeddingService(api_key="test")):
        client = service._get_client() if isinstance(service, RAGEmbeddingService) else service._client
        pool = client._transport_for_url(client.base_url)
        while not hasattr(pool, "_pool"):  # error_status_decides wraps the client's own
            pool = pool._transport
        assert pool._pool._max_connections == 300
        await service.close()
