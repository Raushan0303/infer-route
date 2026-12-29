"""List prices per 1M tokens, keyed by the model that actually served the call.

Pricing follows the model, not the provider: one provider serves several
models, and a server-side fallback can hand a reply to a different model.
A model that is not in this table has an UNKNOWN price. It is never billed
at another model's rate: the cost is reported as null and the caller decides
(meshloop stops a budgeted run on a null cost rather than guess). A dated
snapshot is priced only when SNAPSHOTS lists it.

Each row carries five rates: uncached input, output, cache reads, 5-minute
cache writes and 1-hour cache writes. None means the rate is not published
here, and a call that used it has an unknown cost.

Sources (USD per 1M tokens):
  Claude: the claude-api skill reference, shared/models.md (model list and
    Fable/Mythos/Opus 4.8 prices, lines 78-84) and shared/model-migration.md
    (Opus 5.5 line 2056, Sonnet 5.5 and Sonnet 5 line 2104, Haiku 5.5 and
    Haiku 4.5 line 2257, Fable 5.1 cache rates line 1711, Fable 5.2 line 2421).
    Cache reads are 0.1x input and 5-minute writes 1.25x input unless a
    row says otherwise (model-migration.md line 1711: "on every other model").
    1-hour writes are 2x input on every Claude row (shared/prompt-caching.md
    line 144, "2x for 1-hour TTL"; the dollar figures agree: Fable 5.2 $16,
    Fable 5.1 $20, Opus 5.5 $8, Sonnet 5.5 and Sonnet 5 $4, Haiku 5.5 2x).
    No OpenAI or Groq row has one: those providers write no 1-hour entries.
  OpenAI: https://platform.openai.com/docs/pricing (checked 8 Oct 2026);
    cached input is half the input rate on the gpt-4o family. Rechecked on
    https://developers.openai.com/api/docs/pricing (25 Dec 2026): gpt-4o
    $2.50 / $10.00, cached $1.25; gpt-4o-mini $0.15 / $0.60, cached $0.075.
  Dated snapshots: SNAPSHOTS below, each with its own source.
  Groq: https://groq.com/pricing (checked 8 Oct 2026); no prompt caching on these models.
  claude-3-5-haiku-20241022, claude-sonnet-4-20250514: https://www.anthropic.com/pricing (8 Oct 2026).
  Added 25 Dec 2026 (MON-04), each read that day:
    claude-opus-4-7, claude-opus-4-6, claude-opus-4-5 ($5 / $25), claude-sonnet-4-6
      ($3 / $15; also shared/model-migration.md line 1194), claude-opus-5-6 and
      claude-sonnet-5-6 (as Opus 5.5 and Sonnet 5.5, cache reads 0.05x; the
      reference's shared/models.md, read 29 Dec 2026, says the same):
      https://platform.claude.com/docs/en/about-claude/pricing,
      "Model pricing". Every cache rate there is the 0.1x / 1.25x rule unless a row says otherwise.
    gpt-4.1, gpt-4.1-mini: https://developers.openai.com/api/docs/pricing, "legacy and older models".
    gpt-5, gpt-5-mini, o1, o3, o3-mini, o4-mini, chatgpt-4o-latest: not on that
      page any more; each from its own model page,
      https://developers.openai.com/api/docs/models/<model>, which lists the
      model as shut down. Priced so that a reply from one (an account still
      served, an old row re-priced) is never unknown.
    openai/gpt-oss-120b: https://console.groq.com/docs/models.
  Left unpriced on purpose: qwen/qwen3-32b and moonshotai/kimi-k2-instruct.
    Groq shut both down (https://console.groq.com/docs/deprecations, read 25 Dec
    2026) and publishes no price for them, so none is guessed: a capped tenant is
    refused them, an uncapped one gets cost_usd null.
  Service tiers: every rate here is the standard tier's. A call another tier
    served (OpenAI's flex, priority or scale, Claude's priority: the reply's
    service_tier says) has an unknown cost, never the standard one; a request
    may ask only for a tier priced here (models.PRICED_SERVICE_TIERS).
  Web searches: OpenAI charges for each search besides the tokens, and no
    price for one is here, so a call that sent web_search_options has an
    unknown cost (only OpenAI is sent that field, and only its search models
    take it).
  Inference geography: US-only inference (usage.inference_geo "us") bills
    1.1x every rate on the Claude API (shared/google-cloud-anthropic-managed.md
    line 72: "the same 1.1x multiplier as on the Claude API"); "global" is the
    standard rate. A region a row does not list has an unknown cost.
"""
import hashlib
from dataclasses import dataclass
from typing import Literal

from app.gateway.models import InferRouteUsage, ModelUsage


@dataclass(frozen=True)
class Rates:
    input: float
    output: float
    cache_read: float | None = None
    cache_write: float | None = None  # 5-minute TTL writes
    cache_write_1h: float | None = None  # 1-hour TTL writes (Claude)


@dataclass(frozen=True)
class ModelPrice:
    base: Rates
    # Prompts longer than long_context_threshold tokens are billed at
    # long_context rates for the whole call (Claude Haiku 5.5).
    long_context: Rates | None = None
    long_context_threshold: int | None = None
    # Multipliers on every rate, by where the call ran (usage.inference_geo).
    # None: the provider does not bill by region, so any region is the base rate.
    geo_multipliers: dict[str, float] | None = None

    def rates_for(self, prompt_tokens: int) -> Rates:
        if self.long_context and self.long_context_threshold is not None \
                and prompt_tokens > self.long_context_threshold:
            return self.long_context
        return self.base

    def geo_multiplier(self, inference_geo: str | None) -> float | None:
        """The multiplier for a call that ran in `inference_geo`; None when that region's price is unknown."""
        if self.geo_multipliers is None or inference_geo is None:
            return 1.0
        return self.geo_multipliers.get(inference_geo)

    @property
    def dearest_geo_multiplier(self) -> float:
        """The highest multiplier any region can bill: what a budget bound assumes."""
        return max(self.geo_multipliers.values()) if self.geo_multipliers else 1.0


# The tiers the rates here are for: OpenAI calls the standard tier "default",
# Claude "standard". A call with no tier reported is billed as standard.
STANDARD_SERVICE_TIERS = frozenset({"default", "standard"})

# The Claude API's regional premium (sources above).
_CLAUDE_GEO_MULTIPLIERS = {"global": 1.0, "us": 1.1}


def _claude(input_rate: float, output_rate: float, cache_read: float | None = None,
            cache_write: float | None = None) -> ModelPrice:
    """A Claude row; cache rates default to the standard 0.1x / 1.25x of input, and 1-hour writes are 2x."""
    return ModelPrice(Rates(
        input=input_rate,
        output=output_rate,
        cache_read=round(input_rate * 0.1, 6) if cache_read is None else cache_read,
        cache_write=round(input_rate * 1.25, 6) if cache_write is None else cache_write,
        cache_write_1h=round(input_rate * 2, 6),
    ), geo_multipliers=_CLAUDE_GEO_MULTIPLIERS)


MODEL_PRICES: dict[str, ModelPrice] = {
    # Claude (shared/models.md, shared/model-migration.md)
    "claude-fable-5-2": _claude(8.00, 40.00, cache_read=0.20, cache_write=10.00),
    "claude-mythos-5-2": _claude(8.00, 40.00, cache_read=0.20, cache_write=10.00),
    "claude-fable-5-1": _claude(10.00, 50.00, cache_read=0.25, cache_write=12.50),
    "claude-mythos-5-1": _claude(10.00, 50.00, cache_read=0.25, cache_write=12.50),
    "claude-fable-5": _claude(10.00, 50.00, cache_read=1.00, cache_write=12.50),
    "claude-mythos-5": _claude(10.00, 50.00, cache_read=1.00, cache_write=12.50),
    "claude-opus-5-5": _claude(4.00, 20.00, cache_read=0.20, cache_write=5.00),
    "claude-opus-5": _claude(5.00, 25.00),
    "claude-opus-4-8": _claude(5.00, 25.00),
    "claude-sonnet-5-5": _claude(2.00, 10.00, cache_read=0.10, cache_write=2.50),
    "claude-sonnet-5": _claude(2.00, 10.00, cache_read=0.20, cache_write=2.50),
    "claude-haiku-5-5": ModelPrice(
        base=Rates(input=0.10, output=0.50, cache_read=0.01, cache_write=0.125, cache_write_1h=0.20),
        long_context=Rates(input=0.50, output=2.50, cache_read=0.05, cache_write=0.625, cache_write_1h=1.00),
        long_context_threshold=100_000,
        geo_multipliers=_CLAUDE_GEO_MULTIPLIERS,
    ),
    "claude-haiku-4-5": _claude(1.00, 5.00),
    "claude-3-5-haiku-20241022": _claude(0.80, 4.00),
    "claude-sonnet-4-20250514": _claude(3.00, 15.00),
    # Claude, added 25 Dec 2026 (platform.claude.com pricing page; sources above)
    "claude-opus-5-6": _claude(4.00, 20.00, cache_read=0.20, cache_write=5.00),
    "claude-sonnet-5-6": _claude(2.00, 10.00, cache_read=0.10, cache_write=2.50),
    "claude-opus-4-7": _claude(5.00, 25.00),
    "claude-opus-4-6": _claude(5.00, 25.00),
    "claude-opus-4-5": _claude(5.00, 25.00),
    "claude-sonnet-4-6": _claude(3.00, 15.00),
    # OpenAI
    "gpt-4o-mini": ModelPrice(Rates(input=0.15, output=0.60, cache_read=0.075)),
    "gpt-4o": ModelPrice(Rates(input=2.50, output=10.00, cache_read=1.25)),
    "gpt-4.1": ModelPrice(Rates(input=2.00, output=8.00, cache_read=0.50)),
    "gpt-4.1-mini": ModelPrice(Rates(input=0.40, output=1.60, cache_read=0.10)),
    # Shut down per their model pages (25 Dec 2026), priced from them.
    "gpt-5": ModelPrice(Rates(input=1.25, output=10.00, cache_read=0.125)),
    "gpt-5-mini": ModelPrice(Rates(input=0.25, output=2.00, cache_read=0.025)),
    "o1": ModelPrice(Rates(input=15.00, output=60.00, cache_read=7.50)),
    "o3": ModelPrice(Rates(input=2.00, output=8.00, cache_read=0.50)),
    "o3-mini": ModelPrice(Rates(input=1.10, output=4.40, cache_read=0.55)),
    "o4-mini": ModelPrice(Rates(input=1.10, output=4.40, cache_read=0.275)),
    "chatgpt-4o-latest": ModelPrice(Rates(input=5.00, output=15.00)),  # no cached-input rate published
    # Groq
    "llama-3.3-70b-versatile": ModelPrice(Rates(input=0.59, output=0.79)),
    "llama-3.1-8b-instant": ModelPrice(Rates(input=0.05, output=0.08)),
    "openai/gpt-oss-120b": ModelPrice(Rates(input=0.33, output=0.71)),  # no cached-input rate published
}

# Embedding models (input only), for metering /v1/embeddings and /v1/rag/*.
# Kept apart from MODEL_PRICES, which is the chat catalog's price list.
# Source: the OpenAI pricing page's embeddings table, as last known; not
# re-checked when these rows were added.
EMBEDDING_PRICES: dict[str, ModelPrice] = {
    "text-embedding-3-small": ModelPrice(Rates(input=0.02, output=0.0)),
    "text-embedding-3-large": ModelPrice(Rates(input=0.13, output=0.0)),
    "text-embedding-ada-002": ModelPrice(Rates(input=0.10, output=0.0)),
}


@dataclass(frozen=True)
class Snapshot:
    """A dated model id: billed as its family, unless a price of its own is published."""

    family: str
    price: ModelPrice | None = None


# The dated snapshots the price table knows. A date is no promise of the
# family's price (OpenAI billed gpt-4o-2024-05-13 at more than gpt-4o), so any
# snapshot not listed here has an unknown price. OpenAI answers a call to a
# family with the snapshot that served it, so each family's current snapshots
# must be here. Claude ids are matched exactly: only a full ID the reference
# gives is listed.
# Sources (checked 25 Dec 2026):
#   gpt-4o-2024-08-06 (gpt-4o's default snapshot) and gpt-4o-2024-11-20:
#     https://developers.openai.com/api/docs/models/gpt-4o lists both as
#     gpt-4o snapshots, at its one price. gpt-4o-2024-05-13 is shut down there,
#     with no price of its own given, so it stays unpriced.
#   gpt-4o-mini-2024-07-18: https://developers.openai.com/api/docs/models/gpt-4o-mini,
#     its default and only snapshot.
#   claude-haiku-4-5-20251001: the full ID of claude-haiku-4-5, the claude-api
#     skill reference, shared/models.md line 75.
#   claude-opus-4-5-20251101: the full ID of claude-opus-4-5, shared/models.md line 100.
#   The OpenAI rows added 25 Dec 2026: each model's page
#     (https://developers.openai.com/api/docs/models/<model>) lists one snapshot,
#     its default, at the model's one price.
SNAPSHOTS: dict[str, Snapshot] = {
    "gpt-4o-2024-11-20": Snapshot("gpt-4o"),
    "gpt-4o-2024-08-06": Snapshot("gpt-4o"),
    "gpt-4o-mini-2024-07-18": Snapshot("gpt-4o-mini"),
    "gpt-4.1-2025-04-14": Snapshot("gpt-4.1"),
    "gpt-4.1-mini-2025-04-14": Snapshot("gpt-4.1-mini"),
    "gpt-5-2025-08-07": Snapshot("gpt-5"),
    "gpt-5-mini-2025-08-07": Snapshot("gpt-5-mini"),
    "o1-2024-12-17": Snapshot("o1"),
    "o3-2025-04-16": Snapshot("o3"),
    "o3-mini-2025-01-31": Snapshot("o3-mini"),
    "o4-mini-2025-04-16": Snapshot("o4-mini"),
    "claude-haiku-4-5-20251001": Snapshot("claude-haiku-4-5"),
    "claude-opus-4-5-20251101": Snapshot("claude-opus-4-5"),
}


def family_of(model: str) -> str:
    """The catalog name of `model`: its family for a listed snapshot, else the name itself."""
    snapshot = SNAPSHOTS.get(model)
    return snapshot.family if snapshot is not None else model


def price_for(model: str, provider=None) -> ModelPrice | None:
    """The price of `model`, or None when it is unknown.

    A provider registered with flat_price=True (self-hosted vLLM) charges its
    registered rates for every model it serves, cached tokens included.
    """
    if model in MODEL_PRICES:
        return MODEL_PRICES[model]
    snapshot = SNAPSHOTS.get(model)
    if snapshot is not None:
        return snapshot.price or MODEL_PRICES[snapshot.family]
    if provider is not None and getattr(provider, "flat_price", False):
        rate_in, rate_out = provider.cost_per_1m_input, provider.cost_per_1m_output
        return ModelPrice(Rates(input=rate_in, output=rate_out, cache_read=rate_in, cache_write=rate_in,
                                cache_write_1h=rate_in))
    return None


def prices_for(model: str, provider=None) -> tuple[float, float] | None:
    """(input, output) USD per 1M tokens, or None when the model's price is unknown."""
    price = price_for(model, provider)
    if price is None:
        return None
    return price.base.input, price.base.output


# "estimated": the provider never reported the usage (a stream the client
# left), so the cost is the gateway's floor estimate of it.
CostStatus = Literal["priced", "estimated", "unknown", "not_billed"]


@dataclass(frozen=True)
class CallCost:
    usd: float | None
    status: CostStatus

    @classmethod
    def not_billed(cls) -> "CallCost":
        """A reply served from cache or shared with an in-flight call: nobody paid for it again."""
        return cls(usd=0.0, status="not_billed")


def _usage_cost_usd(price: ModelPrice, usage: InferRouteUsage) -> float | None:
    rates = price.rates_for(usage.input_tokens)
    one_hour_writes = min(usage.cache_write_1h_tokens, usage.cache_write_tokens)
    five_minute_writes = usage.cache_write_tokens - one_hour_writes
    if usage.cache_read_tokens and rates.cache_read is None:
        return None
    if five_minute_writes and rates.cache_write is None:
        return None
    if one_hour_writes and rates.cache_write_1h is None:
        return None
    multiplier = price.geo_multiplier(usage.inference_geo)
    if multiplier is None:
        return None
    if usage.service_tier is not None and usage.service_tier not in STANDARD_SERVICE_TIERS:
        return None
    uncached = usage.input_tokens - usage.cache_read_tokens - usage.cache_write_tokens
    if uncached < 0:  # input_tokens counts the cached ones too: these are no counts of one call (MONEY-T1)
        return None
    total = (
        uncached * rates.input
        + usage.cache_read_tokens * (rates.cache_read or 0.0)
        + five_minute_writes * (rates.cache_write or 0.0)
        + one_hour_writes * (rates.cache_write_1h or 0.0)
        + usage.output_tokens * rates.output
    )
    return total * multiplier / 1_000_000


def _price_version() -> str:
    """A fingerprint of every price table here: it changes whenever a rate, a snapshot or a multiplier does.

    Each usage row carries it (usage_log.price_version), so a row says which
    table priced it, and an invoice can be checked against that table even
    after the rates move. Worked out, not written by hand: a hand-kept
    version is the one thing a price change forgets.
    """
    tables = repr((sorted(MODEL_PRICES.items()), sorted(SNAPSHOTS.items()), sorted(EMBEDDING_PRICES.items())))
    return "prices-" + hashlib.sha256(tables.encode()).hexdigest()[:12]


def unit_prices_of(price: ModelPrice, usage: InferRouteUsage) -> dict[str, float | None] | None:
    """The USD per 1M tokens each kind of token was billed at, as charged: long-context tier and region applied.

    None when the region's multiplier is unknown (the cost is unknown too).
    """
    multiplier = price.geo_multiplier(usage.inference_geo)
    if multiplier is None:
        return None
    rates = price.rates_for(usage.input_tokens)

    def scaled(rate: float | None) -> float | None:
        return None if rate is None else round(rate * multiplier, 10)

    return {"input": scaled(rates.input), "output": scaled(rates.output), "cache_read": scaled(rates.cache_read),
            "cache_write_5m": scaled(rates.cache_write), "cache_write_1h": scaled(rates.cache_write_1h)}


def embedding_unit_prices(model: str) -> dict[str, float | None] | None:
    price = EMBEDDING_PRICES.get(model)
    return None if price is None else {"input": price.base.input}


@dataclass(frozen=True)
class PricedPart:
    """One model's share of a call: what it used, and what that cost (None: price unknown).

    unit_prices: the rates it was billed at, USD per 1M tokens (unit_prices_of); None when unpriced.
    """

    model: str
    usage: InferRouteUsage
    usd: float | None
    unit_prices: dict[str, float | None] | None = None


def priced_parts(model: str, usage: InferRouteUsage, provider=None,
                 billed_usage: list[ModelUsage] | None = None, *, web_search: bool = False) -> list[PricedPart]:
    """Every model that billed for one call, each priced at its own rates.

    `billed_usage` lists per-model usage when more than one model billed for
    the reply (a server-side fallback); otherwise `usage` is billed at `model`.
    `web_search`: the call asked for a search, whose fee is not known, so
    neither is its cost.
    """
    parts: list[tuple[str, InferRouteUsage]] = (
        [(entry.model, entry) for entry in billed_usage] if billed_usage else [(model, usage)]
    )
    priced = []
    for part_model, part_usage in parts:
        price = None if web_search else price_for(part_model, provider)
        priced.append(PricedPart(part_model, part_usage,
                                 None if price is None else _usage_cost_usd(price, part_usage),
                                 None if price is None else unit_prices_of(price, part_usage)))
    return priced


def total_cost(parts: list[PricedPart]) -> CallCost:
    """The call's cost: unknown if any part's price is, never a partial sum passed off as the total."""
    if any(part.usd is None for part in parts):
        return CallCost(usd=None, status="unknown")
    return CallCost(usd=round(sum(part.usd for part in parts), 8), status="priced")


def cost_of_call(model: str, usage: InferRouteUsage, provider=None,
                 billed_usage: list[ModelUsage] | None = None) -> CallCost:
    """What one billed upstream call cost: every token at its own model's own rate."""
    return total_cost(priced_parts(model, usage, provider, billed_usage))


# Which price table priced a row (usage_log.price_version). Module level: the tables above never change at run time.
PRICE_VERSION = _price_version()


def embedding_cost(model: str, tokens: int) -> CallCost:
    """What embedding `tokens` with `model` cost; unknown for a model without a price."""
    price = EMBEDDING_PRICES.get(model)
    if price is None:
        return CallCost(usd=None, status="unknown")
    return CallCost(usd=round(tokens * price.base.input / 1_000_000, 8), status="priced")
