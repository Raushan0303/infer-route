"""Names a caller chooses never become metric labels (SEC-G3, OBS-04, PERF-12).

Every new label value is a new Prometheus series, kept in memory until the
process restarts and written into every /metrics scrape. A RAG namespace
and an MCP tool name come from the request, so if either were a label, one
tenant could grow the gateway's memory and the scrape without limit. Here
1,000 random names must add no series beyond the first name's.
"""
import secrets

import pytest
from prometheus_client import REGISTRY, generate_latest

from app.gateway.routes import _build_rag_transform
from app.gateway.models import InferRouteRequest
from app.mcp.gateway import MCPGateway, MCPToolNotFound
from app.mcp.registry import MCPRegistry
from app.observability.metrics import request_total
from app.rag.rag_service import RAGService
from app.rag.retriever import HybridRetriever
from app.rag.store import VectorStore

NAMES = 1000


def series_count() -> int:
    return sum(len(family.samples) for family in REGISTRY.collect())


def random_name() -> str:
    return "ns-" + secrets.token_hex(8)


class OneDocument:
    async def query(self, tenant_id, namespace, text, top_k=3):
        return [{"content": "Refunds take 5 days.", "doc_id": "d1", "score": 0.9, "source": "policy.md"}]


def test_a_tenant_s_counter_is_one_line_of_a_scrape():
    """It was two: its count, and a `_created` time that nothing reads (RUN-R4-4)."""
    tenant = random_name()
    request_total.labels(provider="openai", status="success", tenant_id=tenant).inc()
    assert generate_latest(REGISTRY).decode().count(tenant) == 1


def chat_request(namespace: str) -> InferRouteRequest:
    return InferRouteRequest.model_validate(
        {"model": "m", "namespace": namespace, "messages": [{"role": "user", "content": "refund time?"}]})


@pytest.mark.asyncio
async def test_a_thousand_rag_namespaces_on_chat_add_no_series():
    async def augment(namespace: str) -> None:
        transform, meta = _build_rag_transform(OneDocument(), "tenant-a", namespace)
        await transform(chat_request(namespace))
        assert meta["retrieved"] == 1

    await augment(random_name())  # the first one may create the tenant's series
    before = series_count()
    for _ in range(NAMES):
        await augment(random_name())
    assert series_count() == before


@pytest.mark.asyncio
async def test_a_thousand_rag_query_namespaces_add_no_series():
    store = VectorStore(database=_NoDatabase())
    service = RAGService(store, HybridRetriever(store))
    await service.query_with_usage("tenant-a", random_name(), "refund time?")
    before = series_count()
    for _ in range(NAMES):
        await service.query_with_usage("tenant-a", random_name(), "refund time?")
    assert series_count() == before


@pytest.mark.asyncio
async def test_a_thousand_unknown_mcp_tool_names_add_no_series():
    gateway = MCPGateway(MCPRegistry())
    with pytest.raises(MCPToolNotFound):
        await gateway.invoke(random_name(), {})
    before = series_count()
    for _ in range(NAMES):
        with pytest.raises(MCPToolNotFound):
            await gateway.invoke(random_name(), {})
    assert series_count() == before


class _NoDatabase:
    async def get_pool(self):
        raise ConnectionError("no Postgres in this test")
