"""Every model the default routes send has a price (MON-04): the CI check.

The default catalogs are globs (gpt-*, claude-*, ...), so they route names
no price row lists. A capped tenant is refused such a model (400
model_price_unknown) and an uncapped one is served it at an unknown cost, so
a model people actually call must be priced. This test lists the models the
providers' own pages named on 25 Dec 2026 (see app/routing/pricing.py) and
fails when one the default globs route has no price, or when a model is
routed by default and neither priced nor on the list of models left
unpriced on purpose.
"""
import pytest

from app.core.config import Settings
from app.main import _globs
from app.routing.pricing import price_for
from app.routing.strategies import ProviderHealth


def _default(setting: str) -> str:
    """The setting's shipped default, whatever this machine's environment sets."""
    return Settings.model_fields[setting].default


# provider -> its default catalog, exactly as app/main.py registers it.
DEFAULT_CATALOGS = {
    "openai": (_default("openai_default_model"), _globs(_default("openai_models"))),
    "groq": (_default("groq_default_model"), _globs(_default("groq_models"))),
    "anthropic": (_default("anthropic_model"), ("claude-*",)),
}

# The models the providers' pages list (and the map's probe found routed),
# with the dated ids their replies carry.
KNOWN_MODELS = {
    "anthropic": [
        "claude-fable-5-2", "claude-mythos-5-2", "claude-fable-5-1", "claude-mythos-5-1", "claude-fable-5",
        "claude-mythos-5", "claude-opus-5-6", "claude-opus-5-5", "claude-opus-5", "claude-opus-4-8",
        "claude-opus-4-7", "claude-opus-4-6", "claude-opus-4-5", "claude-opus-4-5-20251101", "claude-sonnet-5-6",
        "claude-sonnet-5-5", "claude-sonnet-5", "claude-sonnet-4-6", "claude-haiku-5-5", "claude-haiku-4-5",
        "claude-haiku-4-5-20251001",
    ],
    "openai": [
        "gpt-4o", "gpt-4o-2024-08-06", "gpt-4o-2024-11-20", "gpt-4o-mini", "gpt-4o-mini-2024-07-18",
        "gpt-4.1", "gpt-4.1-2025-04-14", "gpt-4.1-mini", "gpt-4.1-mini-2025-04-14",
        "gpt-5", "gpt-5-2025-08-07", "gpt-5-mini", "gpt-5-mini-2025-08-07", "o1", "o1-2024-12-17",
        "o3", "o3-2025-04-16", "o3-mini", "o3-mini-2025-01-31", "o4-mini", "o4-mini-2025-04-16",
        "chatgpt-4o-latest",
    ],
    "groq": ["llama-3.3-70b-versatile", "llama-3.1-8b-instant", "openai/gpt-oss-120b"],
}

# Routed by default, and unpriced on purpose: shut down, with no price
# published to bill them at (sources in app/routing/pricing.py). A capped
# tenant is refused them; an uncapped one gets cost_usd null.
UNPRICED_ON_PURPOSE = {"gpt-4o-2024-05-13", "qwen/qwen3-32b", "moonshotai/kimi-k2-instruct"}


def _catalog(provider_id: str) -> ProviderHealth:
    default_model, patterns = DEFAULT_CATALOGS[provider_id]
    return ProviderHealth(provider_id=provider_id, adapter=None, base_url="", default_model=default_model,
                          model_patterns=patterns)


def _routed_by_default(model: str) -> list[str]:
    return [provider_id for provider_id in DEFAULT_CATALOGS if _catalog(provider_id).serves(model)]


@pytest.mark.parametrize("provider_id", sorted(DEFAULT_CATALOGS))
def test_each_provider_s_default_model_has_a_price(provider_id):
    # "auto" sends these: an unpriced default would leave every capped tenant without a model.
    default_model, _ = DEFAULT_CATALOGS[provider_id]
    assert price_for(default_model) is not None, default_model


@pytest.mark.parametrize("provider_id,model", [(p, m) for p, models in KNOWN_MODELS.items() for m in models])
def test_every_known_model_the_default_routes_send_has_a_price(provider_id, model):
    assert provider_id in _routed_by_default(model), f"{model} is not routed to {provider_id} by default"
    assert price_for(model) is not None, f"{model} is routed by default and has no price"


@pytest.mark.parametrize("model", sorted(UNPRICED_ON_PURPOSE))
def test_a_model_left_unpriced_on_purpose_is_still_unpriced(model):
    # A price added for one of these belongs in KNOWN_MODELS instead.
    assert _routed_by_default(model) and price_for(model) is None, model
