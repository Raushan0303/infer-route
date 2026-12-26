"""OBS-07: Prometheus spend and usage_log tell one story.

Over a mixed workload (a reply, a reply two models billed for, a stream,
an embedding, an attempt the provider never answered, and the classifier's
own call), inferroute_cost_usd_total moves by exactly the tenant rows'
cost, inferroute_cost_unknown_total by the tenant rows of unknown cost, and
inferroute_gateway_cost_usd_total by the gateway's own rows.
"""
import pytest
from prometheus_client import REGISTRY

from app.adapters.errors import ProviderError
from app.auth.keys import Limits
from app.gateway.billing_context import GATEWAY_INTERNAL
from app.gateway.models import InferRouteUsage, ModelUsage
from app.gateway.tenancy import tenant_id_for_name
from app.main import app
from app.routing.complexity_classifier import ComplexityClassifier
from app.routing.strategies import IntelligenceAware
from tests.gateway.app_harness import reply


def _sum(metric: str, **labels) -> float:
    total = 0.0
    for family in REGISTRY.collect():
        for sample in family.samples:
            if sample.name == metric and all(sample.labels.get(k) == v for k, v in labels.items()):
                total += sample.value
    return total


class Embeddings:
    model = "text-embedding-3-small"

    async def embed_with_usage(self, texts, **options):
        return [[0.1, 0.2, 0.3] for _ in texts], 1000


def _metrics(tenant: str) -> tuple[float, float, float]:
    return (_sum("inferroute_cost_usd_total", tenant_id=tenant), _sum("inferroute_cost_unknown_total", tenant_id=tenant),
            _sum("inferroute_gateway_cost_usd_total"))


@pytest.mark.asyncio
async def test_prometheus_spend_moves_by_exactly_what_usage_log_bills(harness):
    harness.keys_mode()
    harness.budgets()
    await harness.keys.set_tenant_limits("acme", Limits(monthly_usd=5.0))
    key = await harness.issue("acme")
    acme = tenant_id_for_name("acme")
    parts = [ModelUsage(model="claude-opus-5-5", input_tokens=1000, output_tokens=0),
             ModelUsage(model="claude-sonnet-5-5", input_tokens=1000, output_tokens=200)]
    harness.sonnet(
        reply(usage=InferRouteUsage(input_tokens=100, output_tokens=20)),
        reply(usage=InferRouteUsage(input_tokens=2000, output_tokens=200), billed_usage=parts),
        reply(usage=InferRouteUsage(input_tokens=300, output_tokens=30)),  # streamed
        ProviderError.no_answer("anthropic", "timed out waiting for the provider", model="claude-sonnet-5-5"),
        reply('{"complexity": "medium", "confidence": 0.9}', model="claude-haiku-4-5",
              usage=InferRouteUsage(input_tokens=400, output_tokens=12)),  # the classifier's
        reply(usage=InferRouteUsage(input_tokens=50, output_tokens=5)),  # the "auto" call
    )
    harness.set_state(rag_embedding=Embeddings())
    spent, unknown, internal = _metrics(acme)

    assert (await harness.chat(key)).status_code == 200
    assert (await harness.chat(key)).status_code == 200
    streamed = await harness.chat(key, stream=True)
    assert streamed.status_code == 200 and "[DONE]" in streamed.text
    assert (await harness.chat(key)).status_code == 504
    r = await harness.request("POST", "/v1/embeddings", key=key,
                              json={"model": "text-embedding-3-small", "input": "hello"})
    assert r.status_code == 200, r.text
    adapter = app.state.registry.get_all()[0].adapter  # the classifier answers from the same queue
    app.state.registry._strategy = IntelligenceAware(ComplexityClassifier(classifier_adapter=adapter))
    r = await harness.chat(key, model="auto", messages=[{"role": "user", "content": "Explain the tides to me please"}])
    assert r.status_code == 200, r.text

    tenant_rows = [row for row in harness.usage_rows if row.get("purpose", "tenant") == "tenant"]
    internal_rows = [row for row in harness.usage_rows if row.get("purpose") == GATEWAY_INTERNAL]
    assert {row["routing_decision"] for row in tenant_rows} >= {"direct", "attempt:unanswered", "embeddings"}
    assert len([row for row in tenant_rows if row.get("part")]) == 1  # the second model's part
    assert internal_rows
    now_spent, now_unknown, now_internal = _metrics(acme)
    assert now_spent - spent == pytest.approx(sum(row["cost_usd"] for row in tenant_rows
                                                  if row["cost_usd"] is not None))
    assert now_unknown - unknown == len([row for row in tenant_rows if row["cost_usd"] is None]) == 1
    assert now_internal - internal == pytest.approx(sum(row["cost_usd"] for row in internal_rows))
