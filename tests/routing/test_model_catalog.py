"""The model catalog: what GET /v1/models says about each model, and that its prices are the bill's prices."""
import pytest

from app.routing.model_catalog import LARGEST_IMAGE_TOKENS, MODEL_SPECS, find_model, max_image_tokens, model_list
from app.routing.pricing import MODEL_PRICES
from app.routing.strategies import ProviderHealth


def provider(provider_id: str, default_model: str = "", patterns: tuple[str, ...] = (), **fields) -> ProviderHealth:
    return ProviderHealth(provider_id=provider_id, adapter=None, base_url="", default_model=default_model,
                          model_patterns=patterns, **fields)


ANTHROPIC = provider("anthropic", "claude-sonnet-5-5", ("claude-*",))
OPENAI = provider("openai", "gpt-4o-mini", ("gpt-*",))
GROQ = provider("groq", "llama-3.3-70b-versatile", ("llama-*",), accepts_images=False)


def ids(entries: list[dict]) -> list[str]:
    return [entry["id"] for entry in entries]


def test_every_priced_model_has_a_spec_and_every_spec_a_price():
    # One table bills, the other describes: a model added to one and not the
    # other would be listed without a price, or priced and never listed.
    assert set(MODEL_SPECS) == set(MODEL_PRICES)


def test_every_listed_price_is_the_price_table_s_own():
    for entry in model_list([ANTHROPIC, OPENAI, GROQ]):
        base = MODEL_PRICES[entry["id"]].base
        pricing = entry["pricing"]
        assert (pricing["input"], pricing["output"], pricing["cache_read"], pricing["cache_write"]) == \
            (base.input, base.output, base.cache_read, base.cache_write), entry["id"]


def test_an_entry_is_openai_s_model_object_with_inferroute_s_fields():
    assert find_model("claude-sonnet-5-5", [ANTHROPIC]) == {
        "id": "claude-sonnet-5-5",
        "object": "model",
        "created": 0,
        "owned_by": "anthropic",
        "provider": "anthropic",
        "providers": ["anthropic"],
        "pricing": {"currency": "USD", "unit": "per_million_tokens", "input": 2.0, "output": 10.0,
                    "cache_read": 0.10, "cache_write": 2.50, "cache_write_ttl": "5m", "tiers": []},
        "context_window": 1_000_000,
        "max_output_tokens": 128_000,
        "capabilities": {"tools": True, "json_schema": True, "vision": True, "streaming": True},
    }


def test_a_long_prompt_tier_is_listed_with_its_threshold():
    pricing = find_model("claude-haiku-5-5", [ANTHROPIC])["pricing"]
    assert (pricing["input"], pricing["output"]) == (0.10, 0.50)
    assert pricing["tiers"] == [{"above_prompt_tokens": 100_000, "input": 0.50, "output": 2.50,
                                 "cache_read": 0.05, "cache_write": 0.625}]


def test_limits_come_from_the_reference_and_unknown_ones_are_null():
    haiku = find_model("claude-haiku-4-5", [ANTHROPIC])
    assert (haiku["context_window"], haiku["max_output_tokens"]) == (200_000, 64_000)
    gpt = find_model("gpt-4o", [OPENAI])
    assert (gpt["context_window"], gpt["max_output_tokens"]) == (None, None)


def test_retired_models_are_priced_but_never_listed():
    listed = ids(model_list([ANTHROPIC]))
    assert "claude-sonnet-4-20250514" not in listed and "claude-3-5-haiku-20241022" not in listed
    assert find_model("claude-sonnet-4-20250514", [ANTHROPIC]) is None


def test_a_name_only_a_glob_accepts_is_not_a_listed_model():
    assert find_model("claude-made-up", [ANTHROPIC]) is None


def test_each_provider_lists_its_default_and_the_catalog_models_its_globs_match():
    listed = ids(model_list([ANTHROPIC, OPENAI, GROQ]))
    assert listed[0] == "claude-sonnet-5-5"
    assert {"claude-haiku-5-5", "gpt-4o", "gpt-4o-mini", "llama-3.1-8b-instant"} <= set(listed)
    assert len(listed) == len(set(listed))


def test_a_model_no_serving_provider_can_pass_images_to_is_not_vision_capable():
    text_only_openai = provider("openai", "gpt-4o-mini", ("gpt-*",), accepts_images=False)
    assert find_model("gpt-4o", [text_only_openai])["capabilities"]["vision"] is False
    assert find_model("llama-3.3-70b-versatile", [GROQ])["capabilities"]["vision"] is False


def test_a_self_hosted_default_model_is_listed_at_the_provider_s_flat_rate():
    vllm = provider("vllm", "email-classifier:latest", flat_price=True, accepts_images=False,
                    cost_per_1m_input=0.02, cost_per_1m_output=0.04)
    entry = find_model("email-classifier:latest", [vllm])
    assert (entry["pricing"]["input"], entry["pricing"]["output"]) == (0.02, 0.04)
    assert entry["capabilities"] == {"tools": None, "json_schema": None, "vision": False, "streaming": True}
    assert entry["context_window"] is None


def test_an_unpriced_default_model_lists_a_null_price():
    entry = find_model("my-model", [provider("local", "my-model")])
    assert entry["pricing"] is None


def test_a_provider_that_forwards_any_name_lists_nothing():
    assert model_list([provider("passthrough")]) == []


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_the_provider_whose_default_it_is_is_named_first(order):
    by_glob = provider("anthropic-cheap", "claude-haiku-5-5", ("claude-*",))
    providers = [[by_glob, ANTHROPIC][i] for i in order]
    entry = find_model("claude-sonnet-5-5", providers)
    assert entry["provider"] == entry["owned_by"] == "anthropic"
    assert set(entry["providers"]) == {"anthropic", "anthropic-cheap"}


def test_every_model_that_takes_images_says_the_most_one_image_can_bill():
    for name, spec in MODEL_SPECS.items():
        assert (spec.max_image_tokens is not None) == bool(spec.capabilities.vision), name
    claude_high_res = [n for n in MODEL_SPECS if n.startswith("claude-") and MODEL_SPECS[n].max_image_tokens == 4784]
    assert "claude-haiku-4-5" not in claude_high_res and "claude-haiku-5-5" in claude_high_res
    assert (max_image_tokens("gpt-4o"), max_image_tokens("gpt-4o-mini")) == (1445, 48_169)


def test_a_model_the_catalog_lacks_is_held_at_the_largest_image_figure_it_lists():
    assert LARGEST_IMAGE_TOKENS == max(spec.max_image_tokens or 0 for spec in MODEL_SPECS.values()) == 48_169
    assert max_image_tokens("gpt-4o-mini-2099-01-01") == max_image_tokens("llava-next") == LARGEST_IMAGE_TOKENS


def test_a_listed_snapshot_bills_images_as_its_family():
    assert max_image_tokens("gpt-4o-2024-08-06") == max_image_tokens("gpt-4o") == 1445
    assert max_image_tokens("gpt-4o-2024-05-13") == LARGEST_IMAGE_TOKENS  # unlisted: unknown
