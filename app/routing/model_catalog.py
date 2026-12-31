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
  Rows added 25 Dec 2026 (MON-04), limits read that day from the page each
    price came from (app/routing/pricing.py): Claude Opus 4.7 / 4.6 and Sonnet
    4.6 from shared/models.md lines 69-73; Claude Opus 4.5 has no limits in the
    reference, so they are None. Opus 5.6 and Sonnet 5.6 (1M, 128K): the same
    table, read again 29 Dec 2026. OpenAI's from each
    model's page (developers.openai.com/api/docs/models/<model>); gpt-oss-120b
    from https://console.groq.com/docs/models (text only). The OpenAI models
    those pages list as shut down are retired here: priced, never listed.
  The most one image can bill (max_image_tokens): see the figures below.
"""
from dataclasses import asdict, dataclass

from app.routing.pricing import ModelPrice, Rates, family_of, price_for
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
    # The most input tokens one image can bill: what a budget reserves per image
    # (app/budget/estimate.py). None for a model that takes no images.
    max_image_tokens: int | None = None


# What one image can bill at most, from the providers' own figures.
# Claude: the claude-api skill reference, shared/vision-coordinates.md lines
#   7-10 (read 25 Dec 2026): 4784 visual tokens on the high-resolution tier
#   ("Claude 4.7 and later models"), 1568 on the standard tier (all others).
# OpenAI: https://developers.openai.com/api/docs/guides/images-vision (checked
#   25 Dec 2026), detail "high" or "auto": the image is scaled down to fit
#   2048 x 2048 and its shortest side to 768 px, then each 512-px tile costs
#   the model's tile tokens on top of its base tokens. That is 4 x 2 = 8 tiles
#   at most (a 768 x 2048 image). gpt-4o: 85 base + 170 per tile; gpt-4o-mini:
#   2833 base + 5667 per tile.
_CLAUDE_HIGH_RES_IMAGE_TOKENS = 4784
_CLAUDE_STANDARD_IMAGE_TOKENS = 1568
_OPENAI_MAX_TILES = 8
_GPT_4O_IMAGE_TOKENS = 85 + _OPENAI_MAX_TILES * 170  # 1445
_GPT_4O_MINI_IMAGE_TOKENS = 2833 + _OPENAI_MAX_TILES * 5667  # 48,169
# The OpenAI rows added 25 Dec 2026: their own image figures were not read, so
# each is held at gpt-4o-mini's, the largest above (the same guide's tile and
# patch figures for them are all smaller).
_OPENAI_UNREAD_IMAGE_TOKENS = _GPT_4O_MINI_IMAGE_TOKENS

_CLAUDE = Capabilities(tools=True, json_schema=True, vision=True)
_CLAUDE_BEFORE_STRUCTURED_OUTPUTS = Capabilities(tools=True, json_schema=False, vision=True)
_CLAUDE_1M = ModelSpec(1_000_000, 128_000, _CLAUDE, max_image_tokens=_CLAUDE_HIGH_RES_IMAGE_TOKENS)
_GPT = Capabilities(tools=True, json_schema=True, vision=True)
_GROQ_LLAMA = ModelSpec(None, None, Capabilities(tools=True, json_schema=None, vision=False))
_CLAUDE_4_6 = ModelSpec(1_000_000, 128_000, _CLAUDE, max_image_tokens=_CLAUDE_STANDARD_IMAGE_TOKENS)
_OPENAI_REASONING_RETIRED = ModelSpec(200_000, 100_000, _GPT, retired=True,
                                      max_image_tokens=_OPENAI_UNREAD_IMAGE_TOKENS)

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
    "claude-haiku-4-5": ModelSpec(200_000, 64_000, _CLAUDE, max_image_tokens=_CLAUDE_STANDARD_IMAGE_TOKENS),
    # Retired (shared/models.md): Feb 19 2026 and Jun 15 2026. Neither is among the models with structured outputs.
    "claude-3-5-haiku-20241022": ModelSpec(None, None, _CLAUDE_BEFORE_STRUCTURED_OUTPUTS, retired=True,
                                           max_image_tokens=_CLAUDE_STANDARD_IMAGE_TOKENS),
    "claude-sonnet-4-20250514": ModelSpec(None, None, _CLAUDE_BEFORE_STRUCTURED_OUTPUTS, retired=True,
                                          max_image_tokens=_CLAUDE_STANDARD_IMAGE_TOKENS),
    "claude-opus-5-6": _CLAUDE_1M,
    "claude-sonnet-5-6": _CLAUDE_1M,
    "claude-opus-4-7": _CLAUDE_1M,  # 4.7 and later: the high-resolution image tier
    "claude-opus-4-6": _CLAUDE_4_6,
    "claude-sonnet-4-6": _CLAUDE_4_6,
    "claude-opus-4-5": ModelSpec(None, None, _CLAUDE, max_image_tokens=_CLAUDE_STANDARD_IMAGE_TOKENS),
    "gpt-4o-mini": ModelSpec(None, None, _GPT, max_image_tokens=_GPT_4O_MINI_IMAGE_TOKENS),
    "gpt-4o": ModelSpec(None, None, _GPT, max_image_tokens=_GPT_4O_IMAGE_TOKENS),
    "gpt-4.1": ModelSpec(1_047_576, 32_768, _GPT, max_image_tokens=_OPENAI_UNREAD_IMAGE_TOKENS),
    "gpt-4.1-mini": ModelSpec(1_047_576, 32_768, _GPT, max_image_tokens=_OPENAI_UNREAD_IMAGE_TOKENS),
    "gpt-5": ModelSpec(400_000, 128_000, _GPT, retired=True, max_image_tokens=_OPENAI_UNREAD_IMAGE_TOKENS),
    "gpt-5-mini": ModelSpec(400_000, 128_000, _GPT, retired=True, max_image_tokens=_OPENAI_UNREAD_IMAGE_TOKENS),
    "o1": _OPENAI_REASONING_RETIRED,
    "o3": _OPENAI_REASONING_RETIRED,
    "o3-mini": ModelSpec(200_000, 100_000, Capabilities(tools=True, json_schema=True, vision=False), retired=True),
    "o4-mini": _OPENAI_REASONING_RETIRED,
    "chatgpt-4o-latest": ModelSpec(128_000, 16_384, Capabilities(tools=None, json_schema=None, vision=True),
                                   retired=True, max_image_tokens=_OPENAI_UNREAD_IMAGE_TOKENS),
    "llama-3.3-70b-versatile": _GROQ_LLAMA,
    "llama-3.1-8b-instant": _GROQ_LLAMA,
    "openai/gpt-oss-120b": ModelSpec(131_072, 65_536, Capabilities(tools=True, json_schema=None, vision=False)),
}

UNKNOWN_SPEC = ModelSpec(None, None, Capabilities(tools=None, json_schema=None, vision=None))

# A model the catalog lacks may bill an image as dearly as any model it lists:
# a bound must hold for it too.
LARGEST_IMAGE_TOKENS = max(spec.max_image_tokens for spec in MODEL_SPECS.values() if spec.max_image_tokens)


def capabilities_of(model: str) -> Capabilities:
    """What `model` can do; every value None (not known) for a model the catalog does not list."""
    return MODEL_SPECS.get(family_of(model), UNKNOWN_SPEC).capabilities


def max_image_tokens(model: str) -> int:
    """The most input tokens one image can bill on `model`; for a model the catalog lacks, the largest it lists."""
    spec = MODEL_SPECS.get(family_of(model))  # a listed snapshot bills images as its family
    if spec is None or spec.max_image_tokens is None:
        return LARGEST_IMAGE_TOKENS
    return spec.max_image_tokens


def context_window(model: str) -> int | None:
    """The most tokens `model` reads in one call, or None when the catalog does not know it.

    A prompt past the window is refused by the provider and never billed, so
    it is also the most input one call can bill (app/budget/estimate.py).
    """
    spec = MODEL_SPECS.get(family_of(model))
    return spec.context_window if spec is not None else None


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
