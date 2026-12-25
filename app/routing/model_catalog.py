"""What each priced model can take and do, and the GET /v1/models listing built from it.

One row per row of the price table: prices themselves are NOT kept here but
read from app/routing/pricing.py (price_for), so the catalog and the bill can
never disagree, and tests/routing/test_model_catalog.py keeps the two tables'
keys identical.

A value nobody has published here is None, and the listing says null: a
client must not plan a prompt around a context window someone guessed.

Sources:
  Claude context windows and output limits: the claude-api skill reference,
    shared/models.md, "Current Models" (lines 58-75). Structured outputs
    (json_schema): shared/tool-use-concepts.md line 581. Tool use and image
    input: every current Claude model (the Models API reports both live,
    as capabilities.image_input and the tool features).
  OpenAI gpt-4o, gpt-4o-mini: tools, Structured Outputs and image input per
    OpenAI's model docs. Their limits are not in the reference used here.
  Groq llama-3.x: tool use per Groq's docs; text-only models. Whether Groq
    enforces json_schema on them is not established here, so it is None.
"""
from dataclasses import asdict, dataclass

from app.routing.pricing import ModelPrice, Rates, price_for
from app.routing.strategies import ProviderHealth


@dataclass(frozen=True)
class Capabilities:
    tools: bool | None
    json_schema: bool | None  # response_format json_schema is honoured
    vision: bool | None  # image input


@dataclass(frozen=True)
class ModelSpec:
    context_window: int | None
    max_output_tokens: int | None
    capabilities: Capabilities
    # Retired models stay priced (old usage rows still need a price) but are never listed.
    retired: bool = False


_CLAUDE = Capabilities(tools=True, json_schema=True, vision=True)
_CLAUDE_1M = ModelSpec(1_000_000, 128_000, _CLAUDE)
_GPT_4O = ModelSpec(None, None, Capabilities(tools=True, json_schema=True, vision=True))
_GROQ_LLAMA = ModelSpec(None, None, Capabilities(tools=True, json_schema=None, vision=False))

MODEL_SPECS: dict[str, ModelSpec] = {
    "claude-fable-5-2": _CLAUDE_1M,
    "claude-mythos-5-2": _CLAUDE_1M,
    "claude-fable-5-1": _CLAUDE_1M,
    "claude-mythos-5-1": _CLAUDE_1M,
    "claude-fable-5": _CLAUDE_1M,
    "claude-mythos-5": _CLAUDE_1M,
    "claude-opus-5-5": _CLAUDE_1M,
    "claude-opus-5": _CLAUDE_1M,
    "claude-opus-4-8": _CLAUDE_1M,
    "claude-sonnet-5-5": _CLAUDE_1M,
    "claude-sonnet-5": _CLAUDE_1M,
    "claude-haiku-5-5": _CLAUDE_1M,
    "claude-haiku-4-5": ModelSpec(200_000, 64_000, _CLAUDE),
    # Retired (shared/models.md): Feb 19 2026 and Jun 15 2026.
    "claude-3-5-haiku-20241022": ModelSpec(None, None, _CLAUDE, retired=True),
    "claude-sonnet-4-20250514": ModelSpec(None, None, _CLAUDE, retired=True),
    "gpt-4o-mini": _GPT_4O,
    "gpt-4o": _GPT_4O,
    "llama-3.3-70b-versatile": _GROQ_LLAMA,
    "llama-3.1-8b-instant": _GROQ_LLAMA,
}

UNKNOWN_SPEC = ModelSpec(None, None, Capabilities(tools=None, json_schema=None, vision=None))


def _rates(rates: Rates) -> dict:
    return {"input": rates.input, "output": rates.output,
            "cache_read": rates.cache_read, "cache_write": rates.cache_write}


def pricing_block(price: ModelPrice | None) -> dict | None:
    """USD per 1M tokens, from the price table; null when the price is unknown."""
    if price is None:
        return None
    tiers = []
    if price.long_context is not None:
        # The whole call is billed at these rates when its prompt is longer.
        tiers.append({"above_prompt_tokens": price.long_context_threshold, **_rates(price.long_context)})
    return {
        "currency": "USD",
        "unit": "per_million_tokens",
        **_rates(price.base),
        "cache_write_ttl": "5m",
        "tiers": tiers,
    }


def _listed_models(providers: list[ProviderHealth]) -> list[str]:
    """Every model some provider serves by name: its default, and each live catalog model its globs match.

    A provider without a catalog forwards any name, so it cannot say what it
    serves, and lists nothing.
    """
    names: list[str] = []
    for provider in providers:
        if not provider.has_catalog:
            continue
        candidates = [provider.default_model] if provider.default_model else []
        candidates += [name for name, spec in MODEL_SPECS.items() if not spec.retired and provider.serves(name)]
        for name in candidates:  # a default usually matches its own provider's globs too
            if name not in names:
                names.append(name)
    return names


def _entry(model: str, providers: list[ProviderHealth]) -> dict:
    serving = [p for p in providers if p.has_catalog and p.serves(model)]
    # The provider whose default it is answers first (model_pinning.serving_providers).
    serving.sort(key=lambda p: p.default_model != model)
    primary = serving[0]
    spec = MODEL_SPECS.get(model, UNKNOWN_SPEC)
    capabilities = asdict(spec.capabilities)
    if not any(p.accepts_images for p in serving):
        capabilities["vision"] = False  # no provider serving it here can pass images on
    return {
        "id": model,
        "object": "model",
        "created": 0,  # not known here; OpenAI's field, kept for clients that read it
        "owned_by": primary.provider_id,
        "provider": primary.provider_id,
        "providers": [p.provider_id for p in serving],
        "pricing": pricing_block(price_for(model, primary)),
        "context_window": spec.context_window,
        "max_output_tokens": spec.max_output_tokens,
        "capabilities": {**capabilities, "streaming": True},
    }


def model_list(providers: list[ProviderHealth]) -> list[dict]:
    """GET /v1/models: every model a provider here serves by name."""
    return [_entry(name, providers) for name in _listed_models(providers)]


def find_model(model: str, providers: list[ProviderHealth]) -> dict | None:
    """GET /v1/models/{model}: its entry, or None when it is not in the listing.

    A name a glob would accept ("claude-made-up") is not listed: the gateway
    would forward it, but nothing says such a model exists.
    """
    return _entry(model, providers) if model in _listed_models(providers) else None
