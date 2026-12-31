"""Billed tokens and cost as Prometheus counters, by tenant and by the model that billed."""
import pytest
from prometheus_client import REGISTRY

from app.adapters.errors import ProviderError
from app.adapters.stream_events import StreamStart
from app.gateway.models import InferRouteUsage, ModelUsage
from app.observability.usage_metrics import record_billed_usage
from app.routing.pricing import PricedPart
from tests.gateway.app_harness import reply
from tests.gateway.test_see_failures import Counts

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


@pytest.mark.asyncio
@pytest.mark.parametrize("ends, moves", [
    ("finished", {"duration": 1, "first_token": 1, "unusable": 0}),
    ("broken off", {"duration": 0, "first_token": 0, "unusable": 0}),
    ("unusable", {"duration": 0, "first_token": 0, "unusable": 1}),
])
async def test_a_streams_counters_say_what_it_billed_and_how_it_ended(harness, ends, moves):
    usage = InferRouteUsage(input_tokens=3000, output_tokens=100)
    billed = reply(usage=usage)
    failure = {"finished": None, "broken off": ProviderError.unavailable("anthropic", "dropped"),
               "unusable": ProviderError.unusable_reply("anthropic", "broke the schema", billed=billed,
                                                        code="schema_validation_failed")}[ends]
    events = [StreamStart("s", "claude-sonnet-5-5", usage=InferRouteUsage(input_tokens=3000, output_tokens=0)), failure]
    harness.sonnet(*([billed] * 2 if failure is None else [events] * 2))
    harness.open_mode()
    await harness.chat(stream=True)  # learn the tenant id the open mode gives this caller
    tenant_id = harness.usage_rows[0]["tenant_id"]
    provider = {"provider": "anthropic"}
    counts = Counts(("inferroute_request_duration_seconds_count", provider),
                    ("inferroute_time_to_first_token_seconds_count", provider),
                    ("inferroute_unusable_replies_total", {**provider, "code": "schema_validation_failed"}))
    before = readings(tenant_id, "claude-sonnet-5-5")
    await harness.chat(stream=True)
    assert counts.moved() == list(moves.values())
    spent = moved(before, readings(tenant_id, "claude-sonnet-5-5"))
    assert spent["input_tokens"] == 3000 and spent["cost_usd"] == pytest.approx(harness.usage_rows[1]["cost_usd"])


def test_an_unpriced_part_counts_its_tokens_and_one_unknown_cost():
    before = readings("tenant-x", "mystery-model")
    record_billed_usage("tenant-x", [PricedPart("mystery-model", InferRouteUsage(input_tokens=7, output_tokens=3),
                                                None)])
    change = moved(before, readings("tenant-x", "mystery-model"))
    assert (change["input_tokens"], change["output_tokens"], change["cost_usd"], change["cost_unknown"]) == (7, 3, 0, 1)
