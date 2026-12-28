"""Every row of the model catalog is the one a person read at its source (reviewed_models.py), and is used."""
import pytest

from app.routing.model_catalog import (
    MODEL_SPECS,
    Capabilities,
    ModelSpec,
    capabilities_of,
    context_window,
    find_model,
    max_image_tokens,
    model_list,
    pricing_block,
)
from app.routing.pricing import ModelPrice, Rates
from app.routing.strategies import ProviderHealth
from tests.routing.reviewed_models import MODELS


def test_no_model_is_listed_without_a_review_and_none_reviewed_is_missing():
    assert set(MODEL_SPECS) == set(MODELS)


@pytest.mark.parametrize("model", sorted(MODELS))
def test_a_models_row_is_the_reviewed_one(model):
    row = MODELS[model]
    capabilities = Capabilities(row.tools, row.json_schema, row.vision)
    assert MODEL_SPECS[model] == ModelSpec(row.context_window, row.max_output_tokens, capabilities,
                                           retired=row.retired, max_image_tokens=row.max_image_tokens)
    assert capabilities_of(model) == capabilities and context_window(model) == row.context_window
    assert row.source


def test_a_dated_id_can_do_what_its_family_can():
    assert capabilities_of("gpt-4o-2024-08-06") == Capabilities(True, True, True)
    assert context_window("claude-haiku-4-5-20251001") == 200_000


def test_a_model_the_catalog_lacks_is_not_known_to_do_anything():
    assert capabilities_of("qwen-local") == Capabilities(None, None, None)
    assert context_window("qwen-local") is None


def test_a_model_that_takes_no_images_is_held_at_the_largest_figure_should_one_be_sent():
    assert max_image_tokens("o3-mini") == 48_169


def _provider(provider_id: str, default_model: str = "", patterns: tuple[str, ...] = (), **fields) -> ProviderHealth:
    return ProviderHealth(provider_id=provider_id, adapter=None, base_url="", default_model=default_model,
                          model_patterns=patterns, **fields)


def test_only_the_models_a_provider_serves_are_listed_and_no_retired_one():
    listed = [entry["id"] for entry in model_list([_provider("openai", patterns=("gpt-*",))])]
    assert sorted(listed) == ["gpt-4.1", "gpt-4.1-mini", "gpt-4o", "gpt-4o-mini"]


def test_images_need_one_serving_provider_that_passes_them_on():
    text_only, full = (_provider(name, patterns=("gpt-*",), accepts_images=images)
                       for name, images in (("a", False), ("b", True)))
    assert find_model("gpt-4o", [text_only, full])["capabilities"]["vision"] is True
    # A provider that does not serve the model says nothing about it.
    assert find_model("gpt-4o", [text_only, _provider("c", patterns=("claude-*",))])["capabilities"]["vision"] is False


def test_a_price_without_a_long_prompt_rate_lists_no_tier():
    assert pricing_block(ModelPrice(Rates(input=1.0, output=2.0)))["tiers"] == []
