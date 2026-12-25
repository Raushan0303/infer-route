"""An upper bound on what one chat call can cost: the amount a budget reserves before the call.

bound = (input estimate x the dearest input rate) + (output cap x the output rate),
priced at the most expensive model that might answer the request and bill.
It is pessimistic on purpose; settling charges the true cost and gives the
rest back.

- Input: UTF-8 bytes of everything the model reads (text, tool calls and
  results, tool definitions, a JSON schema) divided by a bytes-per-token
  setting, plus a fixed allowance per message and for tools, and each image
  at the most one image can bill on the candidate's model (the catalog's
  max_image_tokens, app/routing/model_catalog.py; for a model it lacks, the
  largest it lists), or at the budget_tokens_per_image setting when higher.
  The setting is 1 (and may not be more): a byte-level tokenizer never makes
  more tokens than the text has bytes, so this is a ceiling for every such
  model, dense text (base64, CJK, emoji) included. The total is capped at the
  model's context window where the catalog knows it: a longer prompt is
  refused, not billed.
- Cache writes are priced pessimistically: every input token at the higher
  of the uncached and the cache-write rate (writes cost 1.25x input on Claude),
  or the 1-hour write rate (2x) when the request may write 1-hour entries,
  in the dearest region the model can run in (US-only Claude is 1.1x).
- Output: the request's max_tokens, else the provider's own default (the
  Anthropic adapter's), else a setting.
- Candidates: every registered provider that serves the model, healthy or
  not, so the bound holds whichever one the router picks. A server-side
  refusal fallback adds a second attempt at its dearest target model.
- Retrieval context a namespace request adds inside the gateway is covered
  by a top-up before any provider is called (BudgetHold.cover).
- An attempt the provider got and never answered (a read timeout) is charged
  its own bound, attempt_bound_usd(): no attempt follows it (FailoverChain
  stops there), so the reservation covers it.
"""
import json
import math
from dataclasses import dataclass

from app.gateway.models import ImagePart, InferRouteMessage, InferRouteRequest, TextPart
from app.routing.model_catalog import context_window, max_image_tokens
from app.routing.model_pinning import ModelTarget, parse_model, serving_providers
from app.routing.pricing import ModelPrice, price_for
from app.routing.strategies import ProviderHealth

_TOKENS_PER_REQUEST = 16  # framing around the whole conversation
_TOKENS_PER_MESSAGE = 8  # role markers and separators
_TOKENS_FOR_TOOLS = 600  # the instructions a provider adds when tools are present


class UnpricedModel(LookupError):
    """A model that may answer has no known price, so a USD cap cannot be enforced."""

    def __init__(self, model: str, provider_id: str):
        super().__init__(f"no price is known for {model!r} (provider {provider_id})")
        self.model = model
        self.provider_id = provider_id


@dataclass(frozen=True)
class CallBound:
    usd: float
    input_tokens: int
    output_tokens: int
    model: str  # the candidate the bound was priced at: the dearest
    provider_id: str


def _utf8(text: str | None) -> int:
    return len(text.encode()) if text else 0


def _message_bytes_and_images(message: InferRouteMessage) -> tuple[int, int]:
    size = _utf8(message.role) + _utf8(message.name) + _utf8(message.tool_call_id)
    images = 0
    if isinstance(message.content, str):
        size += _utf8(message.content)
    for part in message.content if isinstance(message.content, list) else ():
        if isinstance(part, TextPart):
            size += _utf8(part.text)
        elif isinstance(part, ImagePart):
            images += 1  # priced by pixels, not by the bytes of its URL
    for call in message.tool_calls or ():
        size += _utf8(call.id) + _utf8(call.function.name) + _utf8(call.function.arguments)
    for detail in message.reasoning_details or ():  # thinking sent back is billed as input
        size += _utf8(detail.text) + _utf8(detail.signature) + _utf8(detail.data)
    return size, images


@dataclass(frozen=True)
class InputBound:
    """The input estimate, with its images kept apart: one image bills a different count on each model."""

    tokens: int  # everything but the images
    images: int
    tokens_per_image: int  # the least one image is held at (the budget_tokens_per_image setting)
    one_hour_cache_writes: bool = False  # the request may write 1-hour cache entries (Claude)

    def for_model(self, model: str) -> int:
        """The estimate on `model`: each image at the most it can bill there, or the setting when higher.

        Never more than the model's context window, when the catalog knows it.
        """
        tokens = self.tokens + self.images * max(self.tokens_per_image, max_image_tokens(model))
        window = context_window(model)
        return min(tokens, window) if window else tokens


def measure_input(request: InferRouteRequest, *, bytes_per_token: float, tokens_per_image: int) -> InputBound:
    size, images = 0, 0
    for message in request.messages:
        message_size, message_images = _message_bytes_and_images(message)
        size += message_size
        images += message_images
    if request.tools:
        size += _utf8(json.dumps([tool.model_dump(mode="json", exclude_none=True) for tool in request.tools]))
    if request.response_format is not None and request.response_format.type == "json_schema":
        size += _utf8(json.dumps(request.response_format.model_dump(mode="json", by_alias=True, exclude_none=True)))
    tokens = math.ceil(size / bytes_per_token) + _TOKENS_PER_REQUEST + _TOKENS_PER_MESSAGE * len(request.messages)
    return InputBound(tokens + (_TOKENS_FOR_TOOLS if request.tools else 0), images, tokens_per_image,
                      one_hour_cache_writes=request.may_write_one_hour_cache)


def input_token_bound(request: InferRouteRequest, *, bytes_per_token: float, tokens_per_image: int) -> int:
    """The input estimate with every image at `tokens_per_image`, whatever the model (see InputBound.for_model)."""
    measured = measure_input(request, bytes_per_token=bytes_per_token, tokens_per_image=tokens_per_image)
    return measured.tokens + measured.images * tokens_per_image


def _class_hint(adapter: object, name: str):
    """An attribute the adapter's class defines. A mock's invented attributes do not count."""
    if getattr(type(adapter), name, None) is None:
        return None
    return getattr(adapter, name)


def output_token_bound(request: InferRouteRequest, adapter: object, assumed_output_tokens: int) -> int:
    if request.output_cap:
        return request.output_cap
    default = _class_hint(adapter, "default_max_tokens")
    return default if isinstance(default, int) and default > 0 else assumed_output_tokens


def attempt_usd(price: ModelPrice, input_tokens: int, output_tokens: int, *,
                one_hour_cache_writes: bool = False) -> float:
    """One attempt at `price`, every input token at the dearest of the uncached and cache-write rates.

    The 1-hour write rate counts only when the request may write 1-hour
    entries. In the dearest region the model bills in: the region a call
    runs in is known only from its reply.
    """
    rates = price.rates_for(input_tokens)
    input_rate = max(rates.input, rates.cache_write or 0.0,
                     (rates.cache_write_1h or 0.0) if one_hour_cache_writes else 0.0)
    usd = (input_tokens * input_rate + output_tokens * rates.output) / 1_000_000
    return usd * price.dearest_geo_multiplier


def _priced(model: str, provider: ProviderHealth) -> ModelPrice:
    price = price_for(model, provider)
    if price is None:
        raise UnpricedModel(model, provider.provider_id)
    return price


def _fallback_models(provider: ProviderHealth, model: str) -> tuple[str, ...]:
    hint = _class_hint(provider.adapter, "server_fallback_models")
    models = hint(model) if callable(hint) else ()
    return tuple(models) if isinstance(models, (tuple, list)) else ()


def _candidate_usd(provider: ProviderHealth, model: str, measured: InputBound, output_tokens: int) -> float:
    one_hour = measured.one_hour_cache_writes
    usd = attempt_usd(_priced(model, provider), measured.for_model(model), output_tokens,
                      one_hour_cache_writes=one_hour)
    fallbacks = _fallback_models(provider, model)
    if fallbacks:
        # A declined attempt can bill, and then the fallback model bills too.
        usd += max(attempt_usd(_priced(m, provider), measured.for_model(m), output_tokens,
                               one_hour_cache_writes=one_hour) for m in fallbacks)
    return usd


def _candidate_model(target: ModelTarget, provider: ProviderHealth, request: InferRouteRequest) -> str:
    model = provider.default_model if target.is_auto else target.model
    return model or request.model  # a provider without a catalog passes the name through


def attempt_bound_usd(request: InferRouteRequest, provider: ProviderHealth, model: str, *, bytes_per_token: float,
                      tokens_per_image: int, assumed_output_tokens: int) -> float:
    """What one attempt at `provider` serving `model` can cost: call_bound() for that candidate alone.

    Raises UnpricedModel when its price, or its fallback's, is unknown.
    """
    measured = measure_input(request, bytes_per_token=bytes_per_token, tokens_per_image=tokens_per_image)
    output_tokens = output_token_bound(request, provider.adapter, assumed_output_tokens)
    return _candidate_usd(provider, model, measured, output_tokens)


def call_bound(request: InferRouteRequest, providers: list[ProviderHealth], *, bytes_per_token: float,
               tokens_per_image: int, assumed_output_tokens: int) -> CallBound | None:
    """The bound, or None when no provider serves the model (the router answers 404 and nothing is spent).

    Raises UnpricedModel when any candidate's price, or its fallback's, is unknown.
    """
    target = parse_model(request.model, providers)
    candidates = serving_providers(target, providers)
    if not candidates:
        return None
    measured = measure_input(request, bytes_per_token=bytes_per_token, tokens_per_image=tokens_per_image)
    best: CallBound | None = None
    for provider in candidates:
        model = _candidate_model(target, provider, request)
        output_tokens = output_token_bound(request, provider.adapter, assumed_output_tokens)
        usd = _candidate_usd(provider, model, measured, output_tokens)
        if best is None or usd > best.usd:
            best = CallBound(usd=usd, input_tokens=measured.for_model(model), output_tokens=output_tokens,
                             model=model, provider_id=provider.provider_id)
    return best


def _window_tokens(measured: InputBound, model: str, output_tokens: int) -> int:
    """Input and output of one attempt on `model`, never more than its context window where the catalog knows it.

    The window holds what a model reads and what it writes, so no attempt
    counts more tokens than it. Without this, a prompt near a 1M window plus
    the output cap was held past the shipped daily quota of 1,000,000 tokens:
    a 400 for a call that fits. A call can make two attempts (see
    _candidate_tokens), so a call can count two windows.
    """
    tokens = measured.for_model(model) + output_tokens
    window = context_window(model)
    return min(tokens, window) if window else tokens


def _candidate_tokens(provider: ProviderHealth, model: str, measured: InputBound, output_tokens: int) -> int:
    """The tokens a call to `provider` serving `model` can count: _candidate_usd() in tokens.

    A server-side refusal fallback adds its largest target's attempt: the
    reply's usage sums every attempt that ran (anthropic._sum_usage), and the
    quota settles to that sum.
    """
    tokens = _window_tokens(measured, model, output_tokens)
    fallbacks = _fallback_models(provider, model)
    if fallbacks:
        tokens += max(_window_tokens(measured, m, output_tokens) for m in fallbacks)
    return tokens


def token_bound(request: InferRouteRequest, providers: list[ProviderHealth], *, bytes_per_token: float,
                tokens_per_image: int, assumed_output_tokens: int) -> int:
    """The most tokens one call can count against a token quota: the largest candidate's input and output cap.

    What a quota holds while the call is in flight: one window-capped attempt
    per candidate, and one more where a refusal fallback can run. A model
    nobody serves is bounded by the request's own cap (the router answers 404
    and nothing is used).
    """
    measured = measure_input(request, bytes_per_token=bytes_per_token, tokens_per_image=tokens_per_image)
    target = parse_model(request.model, providers)
    bounds = [_candidate_tokens(provider, _candidate_model(target, provider, request), measured,
                                output_token_bound(request, provider.adapter, assumed_output_tokens))
              for provider in serving_providers(target, providers)]
    return max(bounds, default=_window_tokens(measured, request.model, request.output_cap or assumed_output_tokens))


def bound_counts_a_fallback(request: InferRouteRequest, providers: list[ProviderHealth]) -> bool:
    """Whether token_bound() counts a server-side refusal fallback's attempt: a candidate for `request` offers one."""
    target = parse_model(request.model, providers)
    return any(_fallback_models(provider, _candidate_model(target, provider, request))
               for provider in serving_providers(target, providers))
