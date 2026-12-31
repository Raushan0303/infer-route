"""MON-08: the gateway's own paid calls (classifier, semantic-cache embeddings, shadow) are priced rows.

Each is a `gateway_internal` row attributed to the tenant whose request
caused it, and is counted in inferroute_gateway_cost_usd_total{purpose}.
By default it does not count against the tenant's caps
(INFERROUTE_GATEWAY_INTERNAL_COUNTS_AGAINST_CAPS).
"""
import asyncio

import httpx
import pytest
from prometheus_client import REGISTRY

from app.auth.keys import Limits
from app.budget.ledger import budget_scopes
from app.cache.embedding import EmbeddingService
from app.core.config import settings
from app.experiments.shadow_traffic import ShadowTrafficManager
from app.gateway.billing_context import GATEWAY_INTERNAL, BillingContext, billing_scope
from app.gateway.models import InferRouteRequest, InferRouteUsage
from app.gateway.tenancy import tenant_id_for_name
from app.routing.complexity_classifier import ComplexityClassifier
from app.routing.pricing import embedding_cost
from app.routing.strategies import IntelligenceAware
from tests.gateway.app_harness import FakeAdapter, reply

CLASSIFIED = reply('{"complexity": "medium", "confidence": 0.9}', model="claude-haiku-4-5", provider="anthropic",
                   usage=InferRouteUsage(input_tokens=400, output_tokens=12))
LONG_PROMPT = [{"role": "user", "content": "Tell me about the moon's tides and what they do to the coast"}]


def _gateway_cost(purpose: str) -> float:
    return REGISTRY.get_sample_value("inferroute_gateway_cost_usd_total", {"purpose": purpose}) or 0.0


async def _spent(harness) -> int:
    scope = budget_scopes(tenant_id_for_name("acme"), None, tenant_monthly_usd=None, tenant_daily_usd=None)[0]
    return int(await harness.redis.hget(scope.ledger_key, "spent") or 0)


async def _classified_call(harness) -> FakeAdapter:
    """An "auto" request the LLM classifier tiers; the classifier's adapter is returned."""
    harness.keys_mode()
    harness.budgets()
    await harness.keys.set_tenant_limits("acme", Limits(monthly_usd=5.0))
    key = await harness.issue("acme")
    classifier = FakeAdapter(CLASSIFIED)
    harness.sonnet(reply(usage=InferRouteUsage(input_tokens=10, output_tokens=2)))
    from app.main import app
    app.state.registry._strategy = IntelligenceAware(ComplexityClassifier(classifier_adapter=classifier))
    r = await harness.chat(key, model="auto", messages=LONG_PROMPT)
    assert r.status_code == 200, r.text
    return classifier


@pytest.mark.asyncio
async def test_the_classifiers_call_is_a_gateway_internal_row_for_the_tenant(harness):
    before = _gateway_cost("classifier")
    classifier = await _classified_call(harness)
    internal = [row for row in harness.usage_rows if row.get("purpose") == GATEWAY_INTERNAL]
    assert len(internal) == len(classifier.requests) >= 1
    row = internal[0]
    assert (row["tenant_id"], row["provider"], row["model"], row["routing_decision"]) == (
        tenant_id_for_name("acme"), "anthropic", "claude-haiku-4-5", "system:classifier")
    assert (row["input_tokens"], row["output_tokens"]) == (400, 12)
    assert row["cost_usd"] > 0 and row["unit_prices"]["input"] > 0 and row["price_version"]
    assert row["request_id"]  # the request that caused it
    assert _gateway_cost("classifier") - before == pytest.approx(sum(r["cost_usd"] for r in internal))
    tenant_rows = [row for row in harness.usage_rows if row.get("purpose", "tenant") == "tenant"]
    assert len(tenant_rows) == 1 and tenant_rows[0]["request_id"] == row["request_id"]


@pytest.mark.asyncio
async def test_by_default_the_gateways_own_calls_do_not_count_against_the_tenants_caps(harness, monkeypatch):
    monkeypatch.setattr(settings, "gateway_internal_counts_against_caps", False)
    await _classified_call(harness)
    tenant_cost = sum(r["cost_usd"] for r in harness.usage_rows if r.get("purpose", "tenant") == "tenant")
    assert await _spent(harness) == pytest.approx(tenant_cost * 1e9, abs=2)


@pytest.mark.asyncio
async def test_a_setting_makes_the_gateways_own_calls_count_against_the_caps(harness, monkeypatch):
    monkeypatch.setattr(settings, "gateway_internal_counts_against_caps", True)
    await _classified_call(harness)
    every_cost = sum(r["cost_usd"] for r in harness.usage_rows)
    internal = sum(r["cost_usd"] for r in harness.usage_rows if r.get("purpose") == GATEWAY_INTERNAL)
    assert internal > 0
    assert await _spent(harness) == pytest.approx(every_cost * 1e9, abs=2)


def _context(record) -> BillingContext:
    return BillingContext("t_1", None, "req_1", "", None, {}, record_internal=record)


def _embedding_service(body: dict) -> EmbeddingService:
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=body))
    return EmbeddingService(base_url="http://embeddings.test/v1", api_key="sk-test", model="text-embedding-3-small",
                            dim=3, transport=transport)


@pytest.mark.asyncio
async def test_a_semantic_cache_embedding_is_priced_and_handed_to_the_request():
    calls = []

    async def record(call):
        calls.append(call)

    service = _embedding_service({"data": [{"embedding": [0.1, 0.2, 0.3]}], "usage": {"prompt_tokens": 1000}})
    before = _gateway_cost("semantic_cache")
    with billing_scope(_context(record)):
        assert await service.embed("hello there") == [0.1, 0.2, 0.3]
    await service.close()
    assert [(c.kind, c.model, c.usage.input_tokens, c.cost.status) for c in calls] == [
        ("semantic_cache", "text-embedding-3-small", 1000, "priced")]
    assert calls[0].cost.usd == embedding_cost("text-embedding-3-small", 1000).usd > 0
    assert calls[0].parts[0].unit_prices
    assert _gateway_cost("semantic_cache") - before == pytest.approx(calls[0].cost.usd)


@pytest.mark.asyncio
async def test_an_embedding_whose_tokens_the_provider_did_not_say_is_billed_at_the_texts_bound():
    calls = []

    async def record(call):
        calls.append(call)

    service = _embedding_service({"data": [{"embedding": [0.1, 0.2, 0.3]}]})
    with billing_scope(_context(record)):
        await service.embed("x" * 400)
    await service.close()
    assert calls[0].usage.input_tokens >= 400 / settings.budget_bytes_per_token
    assert calls[0].cost.status == "estimated"


@pytest.mark.asyncio
@pytest.mark.parametrize("search", [None, {}])  # a web search has a fee the gateway knows no price for
async def test_a_shadow_call_is_priced_in_the_request_that_started_it(monkeypatch, search):
    calls = []

    async def record(call):
        calls.append(call)

    asked = InferRouteRequest.model_validate(
        {"model": "auto", "messages": [{"role": "user", "content": "hi"}], "web_search_options": search})
    manager = ShadowTrafficManager()
    monkeypatch.setattr(manager, "_should_shadow", lambda: True)
    adapter = FakeAdapter(reply(model="claude-sonnet-5-5", usage=InferRouteUsage(input_tokens=100, output_tokens=10)))
    with billing_scope(_context(record)):
        await manager.maybe_shadow(asked, adapter)
    for _ in range(50):  # the shadow call runs in its own task
        if calls:
            break
        await asyncio.sleep(0.01)
    assert [(c.kind, c.model, c.usage.output_tokens) for c in calls] == [("shadow", "claude-sonnet-5-5", 10)]
    assert calls[0].cost.usd > 0 if search is None else calls[0].cost.usd is None


@pytest.mark.asyncio
async def test_a_failure_to_book_the_gateways_own_call_does_not_change_the_classification():
    async def broken(call):
        raise RuntimeError("usage store down")

    classifier = ComplexityClassifier(classifier_adapter=FakeAdapter(CLASSIFIED))
    with billing_scope(_context(broken)):
        assert await classifier._llm_classify("a prompt") == ("medium", 0.9)
