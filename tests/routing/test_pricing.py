"""Cost truth: each token class at its own rate, the right rate card, unknown means unknown."""
import pytest

from app.gateway.models import InferRouteUsage, ModelUsage
from app.routing.pricing import (
    MODEL_PRICES,
    SNAPSHOTS,
    CallCost,
    ModelPrice,
    Rates,
    Snapshot,
    cost_of_call,
    price_for,
)
from app.routing.strategies import ProviderHealth


def _usage(input_tokens, output_tokens, read=0, write=0):
    return InferRouteUsage(input_tokens=input_tokens, output_tokens=output_tokens,
                           cache_read_tokens=read, cache_write_tokens=write)


def test_each_token_class_has_its_own_rate():
    # Sonnet 5.5: $2 input, $10 output, $0.10 cache read, $2.50 5-minute write (per 1M).
    cost = cost_of_call("claude-sonnet-5-5", _usage(1_300_000, 100_000, read=1_000_000, write=100_000))
    expected = (200_000 * 2.00 + 1_000_000 * 0.10 + 100_000 * 2.50 + 100_000 * 10.00) / 1e6
    assert cost == CallCost(usd=pytest.approx(expected), status="priced")


def test_haiku_5_5_bills_long_prompts_at_the_higher_rate_card():
    short = cost_of_call("claude-haiku-5-5", _usage(100_000, 0))
    long = cost_of_call("claude-haiku-5-5", _usage(100_001, 0))
    assert short.usd == pytest.approx(100_000 * 0.10 / 1e6)
    assert long.usd == pytest.approx(100_001 * 0.50 / 1e6)


def test_long_prompt_threshold_counts_cached_tokens():
    # The prompt is 150K tokens even though most of it is a cache read.
    cost = cost_of_call("claude-haiku-5-5", _usage(150_000, 0, read=140_000))
    assert cost.usd == pytest.approx((10_000 * 0.50 + 140_000 * 0.05) / 1e6)


def test_unknown_model_has_unknown_cost_never_another_models_rate():
    provider = ProviderHealth(provider_id="openai", adapter=None, base_url="",
                              cost_per_1m_input=0.15, cost_per_1m_output=0.60)
    assert price_for("gpt-5-turbo-ultra", provider) is None
    assert cost_of_call("gpt-5-turbo-ultra", _usage(10, 10), provider) == CallCost(usd=None, status="unknown")


def test_a_listed_snapshot_is_priced_as_its_family_and_a_near_name_is_not():
    assert price_for("claude-haiku-4-5-20251001") is price_for("claude-haiku-4-5")
    assert price_for("gpt-4o-mini-2024-07-18") is price_for("gpt-4o-mini")
    # Changed on purpose (MON-04): claude-opus-5-6 and claude-opus-4-6 are
    # priced now, from the Claude pricing page; a name no row lists still is not.
    assert price_for("claude-opus-5-9") is None  # not Opus 5's price
    assert price_for("claude-opus-4-4") is None  # in no price list: unknown
    assert price_for("claude-opus-4-5-20251101") is price_for("claude-opus-4-5")


def test_cached_tokens_without_a_published_cache_rate_make_the_cost_unknown():
    assert cost_of_call("llama-3.3-70b-versatile", _usage(100, 10)).status == "priced"
    assert cost_of_call("llama-3.3-70b-versatile", _usage(100, 10, read=50)).status == "unknown"


def test_flat_priced_provider_covers_any_model():
    vllm = ProviderHealth(provider_id="vllm", adapter=None, base_url="", flat_price=True)
    assert cost_of_call("email-classifier:latest", _usage(1000, 1000, read=500), vllm) == CallCost(0.0, "priced")


def test_a_fallback_reply_bills_each_model_at_its_own_rate():
    billed = [
        ModelUsage(model="claude-opus-5-5", input_tokens=1_000_000, output_tokens=0),
        ModelUsage(model="claude-opus-5", input_tokens=1_000_000, output_tokens=1_000_000),
    ]
    cost = cost_of_call("claude-opus-5", _usage(2_000_000, 1_000_000), billed_usage=billed)
    assert cost.usd == pytest.approx(4.00 + 5.00 + 25.00)


def test_a_fallback_to_an_unpriced_model_is_unknown():
    billed = [ModelUsage(model="claude-opus-5-5", input_tokens=10, output_tokens=0),
              ModelUsage(model="claude-mystery-9", input_tokens=10, output_tokens=10)]
    assert cost_of_call("claude-mystery-9", _usage(20, 10), billed_usage=billed).status == "unknown"


def test_us_only_inference_bills_claude_at_the_regional_premium():
    # 1000 x $2/M + 100 x $10/M = $0.003 at the global rate; US-only bills 1.1x.
    usage = _usage(1000, 100)
    assert cost_of_call("claude-sonnet-5-5", usage).usd == pytest.approx(0.003)
    usage.inference_geo = "global"
    assert cost_of_call("claude-sonnet-5-5", usage).usd == pytest.approx(0.003)
    usage.inference_geo = "us"
    assert cost_of_call("claude-sonnet-5-5", usage).usd == pytest.approx(0.0033)


def test_a_region_without_a_published_price_has_an_unknown_cost():
    usage = _usage(1000, 100)
    usage.inference_geo = "eu"
    assert cost_of_call("claude-sonnet-5-5", usage) == CallCost(usd=None, status="unknown")
    # A provider that does not bill by region ignores the field.
    assert cost_of_call("gpt-4o-mini", usage).status == "priced"


def test_a_dated_snapshot_is_priced_only_when_the_snapshot_table_lists_it():
    # Round 1 (MS-18): any date after a family's name took the family's price, so
    # gpt-4o-2024-05-13 was billed at gpt-4o's rates, which were never its own.
    assert price_for("gpt-4o-2024-08-06") is price_for("gpt-4o")  # gpt-4o's default snapshot
    assert price_for("gpt-4o-2024-05-13") is None  # shut down; its own price is not published here
    assert price_for("gpt-4o-mini-2025-01-01") is None  # a date nobody published
    assert price_for("claude-sonnet-5-5-20261201") is None  # Claude ids are exact
    assert cost_of_call("gpt-4o-2024-05-13", _usage(10, 10)) == CallCost(usd=None, status="unknown")


def test_a_snapshot_with_a_published_price_of_its_own_is_billed_at_it(monkeypatch):
    own = ModelPrice(Rates(input=5.00, output=15.00))
    monkeypatch.setitem(SNAPSHOTS, "gpt-4o-2024-05-13", Snapshot("gpt-4o", price=own))
    assert price_for("gpt-4o-2024-05-13") is own
    assert cost_of_call("gpt-4o-2024-05-13", _usage(1_000_000, 1_000_000)).usd == pytest.approx(20.00)


def test_every_snapshot_belongs_to_a_family_the_table_prices():
    for name, snapshot in SNAPSHOTS.items():
        assert snapshot.family in MODEL_PRICES and name not in MODEL_PRICES, name
        assert name.startswith(snapshot.family + "-"), name
