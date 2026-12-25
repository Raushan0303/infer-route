"""Embedding calls on the gateway's own key are metered like chat calls.

/v1/embeddings, /v1/rag/upsert and /v1/rag/query spend money on the
gateway's OpenAI key for the tenant. They used to run for any tenant, at any
size, past its USD cap and token quota, with no usage row.
"""
import pytest

from app.auth.keys import Limits
from app.budget.ledger import to_nanos
from app.core.config import settings
from tests.gateway.test_budget_routes import capped_tenant, month_ledger


class FakeEmbeddings:
    model = "text-embedding-3-small"  # $0.02 per 1M tokens

    def __init__(self, tokens_per_text: int = 10):
        self.calls: list[list[str]] = []
        self._tokens = tokens_per_text

    async def embed_with_usage(self, texts):
        self.calls.append(texts)
        return [[0.1, 0.2] for _ in texts], self._tokens * len(texts)


class FakeRag:
    def __init__(self):
        self.upserted = []
        self.queries = []

    async def upsert(self, tenant_id, namespace, documents, embeddings):
        self.upserted.append((documents, embeddings))
        return len(documents)

    async def query(self, tenant_id, namespace, query, top_k=None):
        self.queries.append(query)
        return [{"doc_id": "d1", "score": 0.9, "source": "s", "content": "c"}]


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
    ({"input": [1, 2, 3]}, "input"),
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
    # The service does not say what the query embedding billed: its 11 bytes at 2 bytes per token.
    assert (row["routing_decision"], row["input_tokens"]) == ("rag:query", 6)
