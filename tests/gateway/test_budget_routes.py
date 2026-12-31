"""USD budgets on POST /v1/chat/completions: reserve before the call, settle after it.

meshloop ends a run on a 402 or a 400 at once and retries a 503, so each of
those statuses has to mean exactly one thing here.
"""
import asyncio
import logging

import pytest
from prometheus_client import REGISTRY

from app.auth.keys import Limits
from app.budget.estimate import call_bound
from app.budget.ledger import budget_scopes, to_nanos
from app.core.config import settings
from app.gateway.models import InferRouteRequest, InferRouteUsage
from app.gateway.tenancy import tenant_id_for_name
from app.rag.rag_service import RetrievedDocuments
from tests.gateway.app_harness import FakeAdapter, reply


async def capped_tenant(harness, monthly_usd: float, tenant: str = "acme", **key_fields) -> str:
    harness.keys_mode()
    harness.budgets()
    await harness.keys.set_tenant_limits(tenant, Limits(monthly_usd=monthly_usd))
    return await harness.issue(tenant, **key_fields)


async def month_ledger(harness, tenant: str = "acme") -> tuple[int, int]:
    scope = budget_scopes(tenant_id_for_name(tenant), None, tenant_monthly_usd=None, tenant_daily_usd=None)[0]
    spent, reserved = await harness.redis.hmget(scope.ledger_key, ["spent", "reserved"])
    return int(spent or 0), int(reserved or 0)


@pytest.mark.asyncio
async def test_over_budget_is_a_402_before_any_provider_call(harness):
    adapter = harness.sonnet()
    api_key = await capped_tenant(harness, monthly_usd=0.0001)
    r = await harness.chat(api_key, max_tokens=4000)
    assert r.status_code == 402, r.text
    error = r.json()["error"]
    assert (error["type"], error["code"]) == ("insufficient_quota", "budget_exceeded")
    assert (error["scope"], error["period"], error["cap_usd"]) == ("tenant", "month", 0.0001)
    assert error["requested_usd"] > error["cap_usd"] and error["spent_usd"] == 0.0
    assert isinstance(error["resets_at"], int) and "resets at" in error["message"]
    assert r.headers["x-request-id"]
    assert not adapter.requests
    assert await month_ledger(harness) == (0, 0)  # nothing held after a refusal


@pytest.mark.asyncio
async def test_a_key_cap_is_its_own_402(harness):
    harness.sonnet()
    api_key = await capped_tenant(harness, monthly_usd=100.0, limits=Limits(daily_usd=0.0001))
    r = await harness.chat(api_key, max_tokens=4000)
    assert r.status_code == 402 and (r.json()["error"]["scope"], r.json()["error"]["period"]) == ("key", "day")


@pytest.mark.asyncio
async def test_settling_charges_exactly_the_reported_cost(harness):
    harness.sonnet(reply(usage=InferRouteUsage(input_tokens=12_000, output_tokens=800)))
    api_key = await capped_tenant(harness, monthly_usd=5.0)
    r = await harness.chat(api_key, max_tokens=1000)
    assert r.status_code == 200, r.text
    cost = r.json()["cost_usd"]
    assert cost == pytest.approx((12_000 * 2.0 + 800 * 10.0) / 1e6)
    assert await month_ledger(harness) == (to_nanos(cost), 0)
    assert harness.usage_rows[0]["cost_usd"] == cost


@pytest.mark.asyncio
async def test_a_failed_call_gives_the_whole_reservation_back(harness):
    from app.adapters.errors import FailureKind, ProviderError
    harness.sonnet(ProviderError("anthropic", FailureKind.CALLER, 400, "bad tool schema"))
    api_key = await capped_tenant(harness, monthly_usd=5.0)
    r = await harness.chat(api_key, max_tokens=1000)
    assert r.status_code == 400, r.text
    assert await month_ledger(harness) == (0, 0)


@pytest.mark.asyncio
async def test_a_cache_hit_costs_nothing_and_releases_its_reservation(harness):
    class CacheHit:
        async def process(self, tenant_id, request, **kwargs):
            return reply(), "exact"

    harness.sonnet()
    api_key = await capped_tenant(harness, monthly_usd=5.0)
    harness.set_state(cache_pipeline=CacheHit())
    r = await harness.chat(api_key, max_tokens=1000)
    assert r.status_code == 200 and r.json()["cost_usd"] == 0.0
    assert await month_ledger(harness) == (0, 0)
    assert harness.usage_rows[0]["cache_hit"] is True


@pytest.mark.asyncio
async def test_two_calls_racing_for_the_last_dollars_cannot_both_run(harness):
    gate = asyncio.Event()

    class SlowAdapter(FakeAdapter):
        """Holds every call until the gate opens, so both requests are in flight together."""

        def __init__(self, *replies):
            super().__init__(*replies)
            self.arrived = 0

        async def complete(self, request, extra_headers=None):
            self.arrived += 1
            await gate.wait()
            return await super().complete(request, extra_headers)

    adapter = SlowAdapter(reply(usage=InferRouteUsage(input_tokens=10, output_tokens=10)))
    service = harness.providers(anthropic=("claude-sonnet-5-5", ("claude-*",), adapter))
    probe = InferRouteRequest.model_validate({"model": "claude-sonnet-5-5", "max_tokens": 2000,
                                              "messages": [{"role": "user", "content": "hi"}]})
    bound = call_bound(probe, service._registry.get_all(), bytes_per_token=settings.budget_bytes_per_token,
                       tokens_per_image=settings.budget_tokens_per_image,
                       assumed_output_tokens=settings.budget_assumed_output_tokens).usd
    api_key = await capped_tenant(harness, monthly_usd=bound * 1.5)  # room for one bound, not two

    first = asyncio.create_task(harness.chat(api_key, max_tokens=2000))
    second = asyncio.create_task(harness.chat(api_key, max_tokens=2000))
    async def one_in_flight_one_answered():
        while adapter.arrived + sum(t.done() for t in (first, second)) < 2:
            await asyncio.sleep(0.01)

    await asyncio.wait_for(one_in_flight_one_answered(), timeout=5)
    gate.set()
    statuses = sorted([(await first).status_code, (await second).status_code])
    assert statuses == [200, 402]
    assert len(adapter.requests) == 1


@pytest.mark.asyncio
async def test_a_capped_tenant_cannot_use_a_model_without_a_price(harness):
    adapter = FakeAdapter(reply(model="gpt-9-preview", provider="openai"))
    harness.providers(openai=("gpt-9-preview", ("gpt-*",), adapter))
    api_key = await capped_tenant(harness, monthly_usd=5.0)
    r = await harness.chat(api_key, model="gpt-9-preview")
    assert r.status_code == 400, r.text
    assert (r.json()["error"]["code"], r.json()["error"]["param"]) == ("model_price_unknown", "model")
    assert not adapter.requests


@pytest.mark.asyncio
async def test_an_uncapped_tenant_may_use_an_unpriced_model_and_gets_a_null_cost(harness):
    harness.providers(openai=("gpt-9-preview", ("gpt-*",), FakeAdapter(reply(model="gpt-9-preview",
                                                                             provider="openai"))))
    harness.keys_mode()
    harness.budgets()
    r = await harness.chat(await harness.issue("acme"), model="gpt-9-preview")
    assert r.status_code == 200 and r.json()["cost_usd"] is None


@pytest.mark.asyncio
async def test_a_capped_tenant_streams_and_is_charged_the_true_cost(harness):
    # Changed on purpose: streams are metered now, so a capped tenant may
    # stream (it got 400 streaming_not_metered before) and its budget is
    # settled with the stream's real cost, as for a plain call.
    usage = InferRouteUsage(input_tokens=12_000, output_tokens=800)
    adapter = harness.sonnet(reply(usage=usage))
    api_key = await capped_tenant(harness, monthly_usd=5.0)
    r = await harness.chat(api_key, stream=True, stream_options={"include_usage": True})
    assert r.status_code == 200, r.text
    assert r.text.endswith("data: [DONE]\n\n")
    expected = 12_000 * 2.00 / 1e6 + 800 * 10.00 / 1e6
    assert await month_ledger(harness) == (to_nanos(expected), 0)  # charged exactly, nothing left held
    assert len(adapter.requests) == 1


class DownRedis:
    def register_script(self, _source):
        async def script(keys, args):
            raise ConnectionError("connection refused")
        return script


@pytest.mark.asyncio
async def test_store_down_fails_closed_for_a_capped_tenant(harness, caplog):
    adapter = harness.sonnet()
    api_key = await capped_tenant(harness, monthly_usd=5.0)
    harness.budgets(DownRedis())
    refused_before = REGISTRY.get_sample_value(
        "inferroute_limit_checks_without_store_total", {"limit": "budget", "outcome": "refused"}) or 0.0
    r = await harness.chat(api_key)
    # Changed on purpose (package 7): the one code for a limit that cannot be
    # checked, and a Retry-After for meshloop to wait out.
    assert r.status_code == 503 and r.json()["error"]["code"] == "limits_unavailable"
    assert r.headers["Retry-After"] == "1"
    assert REGISTRY.get_sample_value("inferroute_limit_checks_without_store_total",
                                     {"limit": "budget", "outcome": "refused"}) == refused_before + 1
    assert not adapter.requests
    assert "failing closed" in caplog.text


@pytest.mark.asyncio
async def test_store_down_fails_open_for_an_uncapped_tenant(harness, caplog):
    caplog.set_level(logging.WARNING, logger="inferroute")
    harness.sonnet()
    harness.keys_mode()
    harness.budgets(DownRedis())
    r = await harness.chat(await harness.issue("acme"))
    assert r.status_code == 200, r.text
    assert "failing open" in caplog.text


@pytest.mark.asyncio
async def test_the_gateway_default_caps_tenants_without_a_plan(harness, monkeypatch):
    monkeypatch.setattr(settings, "budget_default_monthly_usd", 0.0001)
    adapter = harness.sonnet()
    harness.keys_mode()
    harness.budgets()
    r = await harness.chat(await harness.issue("acme"), max_tokens=4000)
    assert r.status_code == 402 and r.json()["error"]["cap_usd"] == 0.0001
    assert not adapter.requests


@pytest.mark.asyncio
async def test_an_uncapped_tenants_spend_is_counted_for_later(harness):
    harness.sonnet()
    harness.keys_mode()
    harness.budgets()
    r = await harness.chat(await harness.issue("acme"))
    assert r.status_code == 200
    assert (await month_ledger(harness))[0] == to_nanos(r.json()["cost_usd"])


# ----------------------------------------------------------------------
# Spend that used to slip past the reservation
# ----------------------------------------------------------------------


class Retrieval:
    """A RAG service that returns one large document for every query, with no embedding call (as from its cache)."""

    def __init__(self, size_bytes: int):
        self.queries = 0
        self._content = "x" * size_bytes

    async def query_with_usage(self, tenant_id, namespace, query, top_k=None):
        self.queries += 1
        return RetrievedDocuments([{"doc_id": "d1", "score": 0.9, "source": "s", "content": self._content}],
                                  embedding_call=None)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_retrieved_context_is_reserved_before_the_call_and_can_be_refused(harness, stream):
    # Reserved for "hi" alone, the call fitted; 60 KB of retrieved context
    # (about 30K tokens at $2/M, $0.06) does not fit in the $0.05 cap.
    adapter = harness.sonnet()
    harness.set_state(rag_service=Retrieval(60_000))
    api_key = await capped_tenant(harness, monthly_usd=0.05)
    r = await harness.chat(api_key, max_tokens=100, namespace="docs", stream=stream)
    assert r.status_code == 402 and r.json()["error"]["code"] == "budget_exceeded"
    assert not adapter.requests
    assert await month_ledger(harness) == (0, 0)  # every hold given back


@pytest.mark.asyncio
async def test_retrieved_context_that_fits_is_charged_once(harness):
    adapter = harness.sonnet(reply(usage=InferRouteUsage(input_tokens=5_000, output_tokens=100)))
    harness.set_state(rag_service=Retrieval(10_000))
    api_key = await capped_tenant(harness, monthly_usd=5.0)
    r = await harness.chat(api_key, max_tokens=100, namespace="docs")
    assert r.status_code == 200 and adapter.requests
    assert await month_ledger(harness) == (to_nanos((5_000 * 2.00 + 100 * 10.00) / 1e6), 0)


@pytest.mark.asyncio
async def test_retrieved_context_is_cut_to_its_limit(harness, monkeypatch):
    monkeypatch.setattr(settings, "rag_max_context_bytes", 1_000)
    adapter = harness.sonnet()
    harness.set_state(rag_service=Retrieval(50_000))
    harness.open_mode()
    r = await harness.chat(namespace="docs")
    assert r.status_code == 200
    sent = adapter.requests[0].messages[-1].content
    assert "x" * 1_000 in sent and "x" * 1_001 not in sent


@pytest.mark.asyncio
async def test_a_tenant_over_its_cap_costs_the_gateway_no_classifier_call(harness):
    from app.resilience.circuit_breaker import CircuitBreaker
    from app.routing.complexity_classifier import ComplexityClassifier
    from app.routing.provider_registry import ProviderRegistry
    from app.routing.routing_service import RoutingService
    from app.routing.strategies import IntelligenceAware

    # The LLM classifier is a paid call on the gateway's own key.
    classifier_llm = FakeAdapter(reply(content='{"complexity": "medium", "confidence": 0.9}',
                                       model="llama-3.3-70b-versatile", provider="groq"))
    registry = ProviderRegistry(strategy=IntelligenceAware(
        classifier=ComplexityClassifier(classifier_adapter=classifier_llm, redis_client=None)))
    upstream = FakeAdapter(reply())
    registry.register("anthropic", upstream, base_url="", tier="premium",
                      default_model="claude-sonnet-5-5", model_patterns=("claude-*",))
    service = RoutingService(registry)
    service.register_circuit_breaker("anthropic", CircuitBreaker("anthropic"))
    harness.set_state(registry=registry, routing_service=service)
    api_key = await capped_tenant(harness, monthly_usd=0.000001)
    for i in range(3):
        r = await harness.request("POST", "/v1/chat/completions", key=api_key, json={
            "model": "auto", "max_tokens": 100,
            "messages": [{"role": "user", "content": f"Tell me about Roman aqueduct number {i} in some detail"}]})
        assert r.status_code == 402
    assert classifier_llm.requests == [] and upstream.requests == []


@pytest.mark.asyncio
async def test_a_settle_lost_to_an_outage_still_counts_against_the_cap(harness, monkeypatch):
    # The settle fails (Redis blips at that moment): the reservation used to
    # expire and be given back, so the call's cost never reached the ledger
    # and the next call passed a cap the first had used up.
    from app.budget.ledger import BudgetLedger, BudgetStoreUnavailable

    # Each call: about $0.011 reserved (1000 output tokens, US-only premium included), $0.01 spent.
    adapter = harness.sonnet(reply(usage=InferRouteUsage(input_tokens=10, output_tokens=1_000)))
    api_key = await capped_tenant(harness, monthly_usd=0.015)
    ledger = BudgetLedger(harness.redis, reservation_ttl_s=0.05)
    harness.set_state(budget_ledger=ledger)

    async def lost(*args, **kwargs):
        raise BudgetStoreUnavailable("timed out")

    monkeypatch.setattr(ledger, "settle", lost)
    assert (await harness.chat(api_key, max_tokens=1_000)).status_code == 200
    await asyncio.sleep(0.1)  # the reservation expires unsettled
    r = await harness.chat(api_key, max_tokens=1_000)
    assert r.status_code == 402
    assert len(adapter.requests) == 1
