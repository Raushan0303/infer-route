"""Every price the gateway bills from is the one a person read at its source (reviewed_prices.py)."""
import pytest

from app.routing import pricing
from app.routing.pricing import Rates
from tests.routing import reviewed_prices as reviewed


def rates(row: reviewed.Reviewed) -> Rates:
    return Rates(row.input, row.output, row.cache_read, row.cache_write, row.cache_write_1h)


def test_no_model_is_priced_without_a_review_and_none_reviewed_is_missing():
    assert set(pricing.MODEL_PRICES) == set(reviewed.CHAT)
    assert set(pricing.EMBEDDING_PRICES) == set(reviewed.EMBEDDINGS)


@pytest.mark.parametrize("model", sorted(reviewed.CHAT))
def test_a_models_rates_are_the_reviewed_ones(model):
    price = pricing.MODEL_PRICES[model]
    assert price.base == rates(reviewed.CHAT[model])
    threshold, long_context = reviewed.LONG_CONTEXT.get(model, (None, None))
    assert price.long_context_threshold == threshold
    assert price.long_context == (rates(long_context) if long_context else None)
    assert price.geo_multipliers == (reviewed.CLAUDE_GEO if model.startswith("claude-") else None)


@pytest.mark.parametrize("model", sorted(reviewed.EMBEDDINGS))
def test_an_embedding_models_rate_is_the_reviewed_one(model):
    assert pricing.EMBEDDING_PRICES[model] == pricing.ModelPrice(Rates(input=reviewed.EMBEDDINGS[model][0], output=0.0))


def test_each_dated_id_is_billed_as_the_reviewed_family():
    assert {name: snapshot.family for name, snapshot in pricing.SNAPSHOTS.items()} == reviewed.SNAPSHOTS
    assert all(snapshot.price is None for snapshot in pricing.SNAPSHOTS.values())


def test_every_reviewed_row_says_where_it_was_read():
    rows = [*reviewed.CHAT.values(), *(row for _, row in reviewed.LONG_CONTEXT.values())]
    assert all(row.source for row in rows) and all(source for _, source in reviewed.EMBEDDINGS.values())
