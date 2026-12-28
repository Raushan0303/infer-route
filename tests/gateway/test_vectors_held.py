"""The memory of the vectors a call asks for counts with its body, before the call is made.

2,048 one-letter inputs are 20 KB sent and 15 to 30 MiB of vectors held: a tenant
may have 30 such calls in flight. (They were held as text and Python floats,
and counted for 300 MiB: one call of 10 KB took nearly all that the gateway
may hold for everybody, SHARE-N2.)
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
from tests.gateway.app_harness import reply, until
from tests.rag.test_store import _UnreachableDatabase

INPUTS = 2048
MIB = 1024 * 1024


class SlowEmbeddings:
    def __init__(self, size: int = 1536):
        self.size = size
        self.calls = 0
        self.answer = asyncio.Event()

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        await self.answer.wait()
        inputs = json.loads(request.content)["input"]
        return httpx.Response(200, json={"data": [{"index": i, "embedding": [0.5] * self.size} for i in range(len(inputs))],
                                         "usage": {"prompt_tokens": len(inputs), "total_tokens": len(inputs)}})


CALLS = {
    "/v1/embeddings": lambda n: {"input": ["a"] * n},
    "/v1/rag/upsert": lambda n: {"namespace": "faq", "documents": [{"id": str(i), "content": "a"} for i in range(n)]},
}


@pytest.mark.asyncio
@pytest.mark.parametrize("path", CALLS)
async def test_a_tenant_s_large_embeddings_are_held_to_its_share_of_the_memory(harness, monkeypatch, path):
    harness.keys_mode()
    monkeypatch.setattr(settings, "max_body_bytes_in_flight_per_tenant", 24 * 1024 * 1024)  # one of them, not two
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
@pytest.mark.parametrize("path", CALLS)
async def test_the_shortest_vectors_count_for_what_is_around_their_numbers(harness, monkeypatch, path):
    """2,048 vectors of one number counted for 10 KB, and were 1.3 MiB."""
    harness.keys_mode()
    # Room for the four bodies (0.15 and 2.1 MB each), and not for the vectors of four, which are 1.6 MB a call.
    monkeypatch.setattr(settings, "max_body_bytes_in_flight_per_tenant", MIB * (4 if path == "/v1/embeddings" else 9))
    monkeypatch.setattr(settings, "rag_embedding_dim", 1)
    provider = SlowEmbeddings(size=1)
    embedder = RAGEmbeddingService(api_key="test", transport=httpx.MockTransport(provider))
    store = VectorStore(_UnreachableDatabase())
    harness.set_state(rag_embedding=embedder, rag_service=RAGService(store, HybridRetriever(store, embedder), None))
    key = await harness.issue("acme")
    asked = CALLS[path](INPUTS) | ({"dimensions": 1} if path == "/v1/embeddings" else {})
    calls = [asyncio.create_task(harness.request("POST", path, key=key, json=asked)) for _ in range(4)]
    await until(lambda: provider.calls + sum(task.done() for task in calls) == 4)
    assert 1 <= provider.calls <= 3
    provider.answer.set()
    answers = [r.status_code for r in await asyncio.gather(*calls)]
    assert sorted(answers) == [200] * provider.calls + [429] * (4 - provider.calls)


@pytest.mark.asyncio
async def test_a_few_tenants_largest_calls_leave_room_for_another_tenants(harness):
    """At the limits as shipped. One tenant's largest call, then a second's, had everybody's upsert refused."""
    harness.keys_mode()
    provider = SlowEmbeddings(size=4)  # what counts is what was asked for
    embedder = RAGEmbeddingService(api_key="test", transport=httpx.MockTransport(provider))
    store = VectorStore(_UnreachableDatabase())
    harness.set_state(rag_embedding=embedder, rag_service=RAGService(store, HybridRetriever(store, embedder), None))
    harness.sonnet(reply())
    largest = {"model": "text-embedding-3-large", "input": ["a"] * INPUTS}
    noisy = [await harness.issue(f"noisy-{n}") for n in range(3)]
    large = [asyncio.create_task(harness.request("POST", "/v1/embeddings", key=key, json=largest))
             for key in noisy for _ in range(4)]
    await until(lambda: provider.calls + sum(task.done() for task in large) == 12)
    assert provider.calls >= 6
    quiet = await harness.issue("quiet")
    upsert = asyncio.create_task(harness.request("POST", "/v1/rag/upsert", key=quiet,
                                                 json=CALLS["/v1/rag/upsert"](500)))
    chat = asyncio.create_task(harness.chat(quiet, messages=[{"role": "user", "content": "x" * 4_000_000}]))
    before = provider.calls
    await until(lambda: chat.done() and (upsert.done() or provider.calls == before + 1))
    provider.answer.set()
    assert ((await chat).status_code, (await upsert).status_code) == (200, 200)
    assert {(r.status_code, r.json().get("error", {}).get("code")) for r in await asyncio.gather(*large)} <= {
        (200, None), (503, "gateway_overloaded"), (429, "tenant_concurrency_limit")}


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
