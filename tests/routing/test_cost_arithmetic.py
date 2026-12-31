"""What a call costs, in dollars worked out by hand: each sum here was a planted bug the suite let through."""
from types import SimpleNamespace

import pytest

from app.gateway.models import InferRouteUsage
from app.routing import pricing
from app.routing.pricing import CallCost, ModelPrice, Rates, cost_of_call, embedding_cost, prices_for

UNKNOWN = CallCost(usd=None, status="unknown")


def usage(input_tokens=0, output_tokens=0, **more) -> InferRouteUsage:
    return InferRouteUsage(input_tokens=input_tokens, output_tokens=output_tokens, **more)


def test_a_call_with_every_kind_of_token():
    # Sonnet 5.5, per 1M: $2 input, $10 output, $0.10 read, $2.50 5-minute write, $4 1-hour write.
    cost = cost_of_call("claude-sonnet-5-5", usage(1_000_000, 50_000, cache_read_tokens=200_000,
                                                   cache_write_tokens=300_000, cache_write_1h_tokens=100_000))
    # 500k uncached $1.00, 200k read $0.02, 200k written for 5 minutes $0.50, 100k for an hour $0.40, 50k out $0.50
    assert cost == CallCost(usd=2.42, status="priced")


def test_a_prompt_read_whole_from_the_cache_has_no_uncached_token():
    assert cost_of_call("claude-sonnet-5-5", usage(100, cache_read_tokens=100)).usd == 0.00001


@pytest.mark.parametrize("cached", [{"cache_read_tokens": 101}, {"cache_read_tokens": 60, "cache_write_tokens": 41}])
def test_more_cached_tokens_than_prompt_tokens_are_no_counts_to_bill_by(cached):
    assert cost_of_call("claude-sonnet-5-5", usage(100, 10, **cached)) == UNKNOWN


def test_a_cost_is_rounded_to_a_hundred_millionth_of_a_dollar():
    one_write = cost_of_call("claude-haiku-5-5", usage(1, cache_write_tokens=1, cache_write_1h_tokens=0)).usd
    assert one_write in (0.00000012, 0.00000013)  # $0.000000125


@pytest.mark.parametrize("written, rates", [
    ({"cache_write_tokens": 10}, Rates(input=1.0, output=1.0, cache_write_1h=2.0)),
    ({"cache_write_tokens": 10, "cache_write_1h_tokens": 10}, Rates(input=1.0, output=1.0, cache_write=1.25))])
def test_a_cache_write_without_a_published_rate_has_an_unknown_cost(monkeypatch, written, rates):
    monkeypatch.setitem(pricing.MODEL_PRICES, "half-priced", ModelPrice(rates))
    assert cost_of_call("half-priced", usage(20, **written)) == UNKNOWN
    assert cost_of_call("half-priced", usage(1_000_000)).usd == 1.0


@pytest.mark.parametrize("tier, usd", [(None, 2.5), ("default", 2.5), ("standard", 2.5), ("flex", None),
                                       ("priority", None)])
def test_only_the_standard_service_tier_is_priced(tier, usd):
    assert cost_of_call("gpt-4o", usage(1_000_000, service_tier=tier)).usd == usd


def test_the_unit_prices_on_a_row_are_the_ones_it_was_billed_at():
    [part] = pricing.priced_parts("claude-sonnet-5-5", usage(1_000_000, inference_geo="us"))
    assert part.usd == pytest.approx(2.2)
    assert part.unit_prices == {"input": 2.2, "output": 11.0, "cache_read": 0.11, "cache_write_5m": 2.75,
                                "cache_write_1h": 4.4}


def test_embeddings_cost_their_input():
    assert embedding_cost("text-embedding-3-small", 50_000_000) == CallCost(usd=1.0, status="priced")
    assert pricing.embedding_unit_prices("text-embedding-3-small") == {"input": 0.02}
    assert embedding_cost("nobody-prices-this", 10) == UNKNOWN
    assert pricing.embedding_unit_prices("nobody-prices-this") is None


def test_the_input_and_output_price_of_a_model():
    assert prices_for("gpt-4.1") == (2.0, 8.0)
    assert prices_for("nobody-prices-this") is None


def test_a_provider_that_does_not_say_it_is_flat_priced_is_not():
    assert prices_for("some-model", SimpleNamespace(cost_per_1m_input=1.0, cost_per_1m_output=1.0)) is None


def test_the_price_version_names_the_table_and_moves_with_any_rate(monkeypatch):
    assert pricing.PRICE_VERSION == pricing._price_version()
    assert len(pricing.PRICE_VERSION) == len("prices-") + 12
    monkeypatch.setitem(pricing.EMBEDDING_PRICES, "text-embedding-3-small", ModelPrice(Rates(input=0.03, output=0.0)))
    assert pricing._price_version() != pricing.PRICE_VERSION
