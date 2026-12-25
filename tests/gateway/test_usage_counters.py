"""Billed tokens and cost as Prometheus counters, by tenant and by the model that billed."""
import pytest
from prometheus_client import REGISTRY

from app.gateway.models import InferRouteUsage, ModelUsage
from app.observability.usage_metrics import record_billed_usage
from app.routing.pricing import PricedPart
from tests.gateway.app_harness import reply

COUNTERS = ("inferroute_input_tokens_total", "inferroute_output_tokens_total", "inferroute_cache_read_tokens_total",
            "inferroute_cache_write_tokens_total", "inferroute_cost_usd_total", "inferroute_cost_unknown_total")


def readings(tenant_id: str, model: str) -> dict[str, float]:
    labels = {"tenant_id": tenant_id, "model": model}
    return {name: REGISTRY.get_sample_value(name, labels) or 0.0 for name in COUNTERS}


def moved(before: dict[str, float], after: dict[str, float]) -> dict[str, float]:
    return {name.removeprefix("inferroute_").removesuffix("_total"): after[name] - before[name] for name in COUNTERS}


@pytest.mark.asyncio
async def test_a_billed_call_counts_its_tokens_and_its_cost(harness):
    harness.open_mode()
    harness.sonnet(reply(usage=InferRouteUsage(input_tokens=3000, output_tokens=100, cache_read_tokens=1000,
                                               cache_write_tokens=500)))
    await harness.chat()  # learn the tenant id the open mode gives this caller
    tenant_id = harness.usage_rows[0]["tenant_id"]
    before = readings(tenant_id, "claude-sonnet-5-5")
    cost = (await harness.chat()).json()["cost_usd"]
    assert moved(before, readings(tenant_id, "claude-sonnet-5-5")) == {
        "input_tokens": 3000, "output_tokens": 100, "cache_read_tokens": 1000, "cache_write_tokens": 500,
        "cost_usd": pytest.approx(cost), "cost_unknown": 0}


@pytest.mark.asyncio
async def test_each_model_that_billed_for_a_fallback_reply_counts_its_own_share(harness):
    harness.open_mode()
    declined = ModelUsage(model="claude-fable-5-2", input_tokens=400, output_tokens=0)
    answered = ModelUsage(model="claude-sonnet-5-5", input_tokens=400, output_tokens=60)
    harness.sonnet(reply(usage=InferRouteUsage(input_tokens=800, output_tokens=60),
                         billed_usage=[declined, answered], fallback_from="claude-fable-5-2"))
    await harness.chat()
    tenant_id = harness.usage_rows[0]["tenant_id"]
    before = {model: readings(tenant_id, model) for model in ("claude-fable-5-2", "claude-sonnet-5-5")}
    await harness.chat()
    fable = moved(before["claude-fable-5-2"], readings(tenant_id, "claude-fable-5-2"))
    sonnet = moved(before["claude-sonnet-5-5"], readings(tenant_id, "claude-sonnet-5-5"))
    assert (fable["input_tokens"], fable["output_tokens"]) == (400, 0)
    assert (sonnet["input_tokens"], sonnet["output_tokens"]) == (400, 60)
    assert fable["cost_usd"] == pytest.approx(400 * 8.00 / 1e6)  # at Fable's rate, not Sonnet's


@pytest.mark.asyncio
async def test_a_cache_hit_bills_nothing_and_counts_nothing(harness):
    class CacheHit:
        async def process(self, tenant_id, request, **kwargs):
            return reply(usage=InferRouteUsage(input_tokens=5000, output_tokens=500)), "exact"

    harness.open_mode()
    harness.sonnet()
    await harness.chat()
    tenant_id = harness.usage_rows[0]["tenant_id"]
    before = readings(tenant_id, "claude-sonnet-5-5")
    harness.set_state(cache_pipeline=CacheHit())
    assert (await harness.chat()).status_code == 200
    assert set(moved(before, readings(tenant_id, "claude-sonnet-5-5")).values()) == {0}


def test_an_unpriced_part_counts_its_tokens_and_one_unknown_cost():
    before = readings("tenant-x", "mystery-model")
    record_billed_usage("tenant-x", [PricedPart("mystery-model", InferRouteUsage(input_tokens=7, output_tokens=3),
                                                None)])
    change = moved(before, readings("tenant-x", "mystery-model"))
    assert (change["input_tokens"], change["output_tokens"], change["cost_usd"], change["cost_unknown"]) == (7, 3, 0, 1)
