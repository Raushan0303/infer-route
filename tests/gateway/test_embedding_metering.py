"""Embedding calls on the gateway's own key are metered like chat calls.

/v1/embeddings, /v1/rag/upsert and /v1/rag/query spend money on the
gateway's OpenAI key for the tenant, and so does the retrieval of a chat
request with a namespace. They used to run for any tenant, at any size, past
its USD cap and token quota, with no usage row. A retrieval the RAG cache
answers makes no embedding call, and costs nothing.
"""
import json
import math

import httpx
import pytest

from app.auth.keys import Limits
from app.budget.ledger import to_nanos
from app.core.config import settings
from app.core.database import DatabaseUnavailable
from app.gateway.models import InferRouteUsage
from app.gateway.tenancy import tenant_id_for_name
from app.rag.embeddings import EmbeddingCall, RAGEmbeddingService
from app.rag.rag_service import RAGService, RetrievedDocuments
from app.rag.fencing import PREAMBLE
from app.rag.retriever import HybridRetriever
from app.rag.store import Document, UpsertResult, VectorStore
from tests.gateway.app_harness import FakeAdapter, reply
from tests.gateway.test_budget_routes import capped_tenant, month_ledger
from tests.rag.fake_postgres import NoRagTable


class FakeEmbeddings:
    model = "text-embedding-3-small"  # $0.02 per 1M tokens

    def __init__(self, tokens_per_text: int = 10):
        self.calls: list[list[str]] = []
        self._tokens = tokens_per_text

    async def embed_with_usage(self, texts, **options):  # options: /v1/embeddings' model, dimensions, user
        self.calls.append(texts)
        return [[0.1, 0.2] for _ in texts], self._tokens * len(texts)


class FakeRag:
    """A RAG service that embeds every query, and does not say what the call billed."""

    def __init__(self):
        self.upserted = []
        self.queries = []

    async def refuse_past_limit(self, *args, **limit):
        pass

    async def upsert(self, tenant_id, namespace, documents, embeddings, max_stored_bytes):
        self.upserted.append((documents, embeddings))
        return UpsertResult(count=len(documents), persisted=True)

    async def query_with_usage(self, tenant_id, namespace, query, top_k=None):
        self.queries.append(query)
        return RetrievedDocuments([{"doc_id": "d1", "score": 0.9, "source": "s", "content": "c"}],
                                  embedding_call=EmbeddingCall(tokens=None))


@pytest.fixture
def embeddings(harness):
    service = FakeEmbeddings()
    harness.set_state(rag_embedding=service, rag_service=FakeRag())
    return service


@pytest.mark.asyncio
async def test_an_embedding_call_is_charged_and_logged(harness, embeddings):
    api_key = await capped_tenant(harness, monthly_usd=5.0)
    r = await harness.request("POST", "/v1/embeddings", key=api_key, json={"input": ["a", "b"]})
    assert r.status_code == 200 and len(r.json()["data"]) == 2
    row = harness.usage_rows[0]
    assert (row["routing_decision"], row["model"], row["input_tokens"]) == ("embeddings", "text-embedding-3-small", 20)
    assert row["cost_usd"] == pytest.approx(20 * 0.02 / 1e6)
    assert await month_ledger(harness) == (to_nanos(20 * 0.02 / 1e6), 0)


@pytest.mark.asyncio
async def test_a_tenant_over_its_cap_cannot_embed(harness, embeddings):
    api_key = await capped_tenant(harness, monthly_usd=0.0000001)
    r = await harness.request("POST", "/v1/embeddings", key=api_key, json={"input": "x" * 30_000})
    assert r.status_code == 402
    assert embeddings.calls == []


@pytest.mark.asyncio
async def test_a_tenant_out_of_tokens_cannot_embed(harness, embeddings):
    harness.keys_mode()
    harness.quotas()
    await harness.keys.set_tenant_limits("acme", Limits(daily_tokens=10))
    api_key = await harness.issue("acme")
    assert (await harness.request("POST", "/v1/embeddings", key=api_key, json={"input": "a"})).status_code == 200
    r = await harness.request("POST", "/v1/embeddings", key=api_key, json={"input": "a"})
    assert r.status_code == 429 and r.json()["error"]["code"] == "quota_exceeded"
    assert len(embeddings.calls) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("body,param", [
    ({"input": ["a"] * 2049}, "input"),
    ({"input": "x" * (32 * 1024 + 1)}, "input"),
    ({"input": ["ok", "x" * (32 * 1024 + 1)]}, "input[1]"),
    ({"input": {"text": "x"}}, "input"),
    ({"input": ""}, "input"),
])
async def test_embedding_input_beyond_the_limits_is_refused_before_any_call(harness, embeddings, body, param):
    harness.open_mode()
    r = await harness.request("POST", "/v1/embeddings", json=body)
    assert r.status_code == 400 and r.json()["error"]["param"] == param
    assert embeddings.calls == []


@pytest.mark.asyncio
async def test_rag_upsert_is_limited_and_metered(harness, embeddings, monkeypatch):
    harness.open_mode()
    monkeypatch.setattr(settings, "embedding_max_inputs", 3)
    too_many = [{"id": str(i), "content": "doc"} for i in range(4)]
    r = await harness.request("POST", "/v1/rag/upsert", json={"documents": too_many})
    assert r.status_code == 400 and embeddings.calls == []
    r = await harness.request("POST", "/v1/rag/upsert", json={"documents": too_many[:2]})
    assert r.status_code == 200 and r.json()["count"] == 2
    row = harness.usage_rows[0]
    assert (row["routing_decision"], row["input_tokens"]) == ("rag:upsert", 20)


@pytest.mark.asyncio
async def test_rag_query_is_metered_at_its_bound(harness, embeddings):
    harness.open_mode()
    r = await harness.request("POST", "/v1/rag/query", json={"query": "where is it", "namespace": "docs"})
    assert r.status_code == 200 and r.json()["count"] == 1
    row = harness.usage_rows[0]
    # The service does not say what the query embedding billed: its bound, 11 bytes at one token per
    # byte. Changed on purpose (MON-02): the bound was 2 bytes per token, 6 tokens.
    assert (row["routing_decision"], row["input_tokens"]) == ("rag:query", 11)


@pytest.mark.asyncio
async def test_a_chat_with_a_namespace_meters_its_retrieval_as_a_rag_query(harness, embeddings):
    # The retrieval embeds the last user message on the gateway's key: a paid call of its own.
    rag = FakeRag()
    harness.set_state(rag_service=rag)
    chat_reply = reply(model="gpt-4o", provider="openai", usage=InferRouteUsage(input_tokens=50, output_tokens=5))
    harness.providers(openai=("gpt-4o", ("gpt-4o*",), FakeAdapter(chat_reply)))
    key = await capped_tenant(harness, monthly_usd=5.0)
    question = "what is the refund policy"

    r = await harness.chat(key, model="gpt-4o", max_tokens=5, namespace="kb",
                           messages=[{"role": "user", "content": question}])

    assert r.status_code == 200 and rag.queries == [question]
    retrieval, chat = harness.usage_rows  # one request, two billed calls: two rows under its id
    assert (retrieval["routing_decision"], retrieval["model"], retrieval["cost_status"]) == (
        "rag:query", settings.rag_embedding_model, "estimated")
    assert retrieval["input_tokens"] == math.ceil(len(question.encode()) / settings.budget_bytes_per_token)
    assert chat["routing_decision"] == "direct"
    assert retrieval["request_id"] == chat["request_id"] == r.headers["x-request-id"]
    assert await month_ledger(harness) == (to_nanos(retrieval["cost_usd"]) + to_nanos(chat["cost_usd"]), 0)


# ----------------------------------------------------------------------
# The real RAG service: it embeds a query only when its cache cannot answer
# ----------------------------------------------------------------------

QUERY_TOKENS = 9  # what the fake embeddings API says each call billed


class _NoPostgres:
    async def get_pool(self):
        raise DatabaseUnavailable("no Postgres in this test")


def _rag_service(harness, calls: list) -> tuple[RAGService, RAGEmbeddingService, VectorStore]:
    """The gateway's RAG service, its cache in the harness's Redis, on an embeddings API that records each call."""
    def embeddings_api(request: httpx.Request) -> httpx.Response:
        calls.append(json.loads(request.content)["input"])
        return httpx.Response(200, json={
            "object": "list", "model": "text-embedding-3-small",
            "data": [{"object": "embedding", "index": 0, "embedding": [0.1] * 8}],
            "usage": {"prompt_tokens": QUERY_TOKENS, "total_tokens": QUERY_TOKENS}})

    embedding = RAGEmbeddingService(base_url="https://api.openai.test/v1", api_key="sk-test",
                                    transport=httpx.MockTransport(embeddings_api))
    store = VectorStore(database=NoRagTable())  # it answers: with Postgres away nothing is cached
    service = RAGService(store, HybridRetriever(store, embedding), redis=harness.redis)
    harness.set_state(rag_service=service, rag_embedding=embedding)
    return service, embedding, store


@pytest.mark.asyncio
async def test_a_rag_query_is_charged_what_its_embedding_billed_and_a_cached_one_nothing(harness):
    calls: list = []
    _, embedding, _ = _rag_service(harness, calls)
    key = await capped_tenant(harness, monthly_usd=5.0)
    body = {"query": "where is it", "namespace": "docs"}
    try:
        statuses = [(await harness.request("POST", "/v1/rag/query", key=key, json=body)).status_code
                    for _ in range(2)]
    finally:
        await embedding.close()

    assert statuses == [200, 200] and calls == [["where is it"]]  # the second came from the RAG cache
    [row] = harness.usage_rows
    assert (row["routing_decision"], row["input_tokens"], row["cost_status"]) == ("rag:query", QUERY_TOKENS, "priced")
    assert await month_ledger(harness) == (to_nanos(row["cost_usd"]), 0)  # the cached query held, then gave back


@pytest.mark.asyncio
async def test_a_chat_whose_retrieval_the_rag_cache_answers_pays_for_no_embedding(harness):
    # The same question twice. The chat cache misses (the two max_tokens
    # differ) and the RAG cache answers the second retrieval: it embedded
    # nothing, so it charges nothing and leaves no rag:query row.
    calls: list = []
    _, embedding, store = _rag_service(harness, calls)
    chat_reply = reply(model="gpt-4o", provider="openai", usage=InferRouteUsage(input_tokens=50, output_tokens=5))
    adapter = FakeAdapter(chat_reply)
    harness.providers(openai=("gpt-4o", ("gpt-4o*",), adapter))
    key = await capped_tenant(harness, monthly_usd=5.0)
    await store.upsert(tenant_id_for_name("acme"), "kb", [Document(id="d1", content="refunds within 30 days",
                                                                    embedding=[0.1] * 8)])
    question = [{"role": "user", "content": "what is the refund policy"}]
    try:
        for max_tokens in (5, 6):
            r = await harness.chat(key, model="gpt-4o", max_tokens=max_tokens, namespace="kb", messages=question)
            assert r.status_code == 200
    finally:
        await embedding.close()

    assert len(calls) == 1 and len(adapter.requests) == 2
    assert all(sent.messages[-1].content.startswith(PREAMBLE) and "refunds within 30 days" in sent.messages[-1].content
               for sent in adapter.requests)
    assert [row["routing_decision"] for row in harness.usage_rows] == ["rag:query", "direct", "direct"]
    assert await month_ledger(harness) == (sum(to_nanos(row["cost_usd"]) for row in harness.usage_rows), 0)
