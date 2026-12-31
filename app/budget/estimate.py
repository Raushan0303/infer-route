"""An upper bound on what one chat call can cost: the amount a budget reserves before the call.

bound = (input estimate x the dearest input rate) + (output cap x the output rate),
priced at the most expensive model that might answer the request and bill.
It is pessimistic on purpose; settling charges the true cost and gives the
rest back.

- Input: the bytes of the request as JSON, every field but the few the
  gateway keeps to itself (_KEPT_BACK), divided by a bytes-per-token
  setting, plus a fixed allowance per request, per message and for tools
  (what a provider's own request shape adds), and each image
  at the most one image can bill on the candidate's model (the catalog's
  max_image_tokens, app/routing/model_catalog.py; for a model it lacks, the
  largest it lists), or at the budget_tokens_per_image setting when higher.
  The setting is 1 (and may not be more): a byte-level tokenizer never makes
  more tokens than the text has bytes, so this is a ceiling for every such
  model, dense text (base64, CJK, emoji) included. The total is capped at the
  model's context window where the catalog knows it: a longer prompt is
  refused, not billed. Counting everything but a named few, rather than a
  list of what is read, is what keeps a field nobody thought of from going
  out uncounted: an assistant message's `refusal` did, and $32 was spent on
  a $1 cap (MONEY-N1). tests/budget/test_sent_bytes.py holds each adapter's
  real request body to it, field by field.
- Cache writes are priced pessimistically: every input token at the higher
  of the uncached and the cache-write rate (writes cost 1.25x input on Claude),
  or the 1-hour write rate (2x) when the request may write 1-hour entries,
  in the dearest region the model can run in (US-only Claude is 1.1x).
- Output: the request's max_tokens, else the provider's own default (the
  Anthropic adapter's), else a setting. A `prediction` is counted here too, for
  OpenAI, which is sent it: what the answer does not use of it bills as output.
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
from typing import Any

from app.core.per_object import once_per_object
from app.gateway.models import ImagePart, InferRouteMessage, InferRouteRequest, ResponseFormat, Tool
from app.routing.model_catalog import context_window, max_image_tokens
from app.routing.model_pinning import ModelTarget, parse_model, serving_providers
from app.routing.pricing import ModelPrice, price_for
from app.routing.strategies import ProviderHealth

# What a provider's request shape, and the provider itself, add to the caller's own JSON.
_TOKENS_PER_REQUEST = 384  # the envelope: the end user's ID, Claude's cache scope block and marks, stream options
_TOKENS_PER_MESSAGE = 40  # role markers, and Claude's content blocks and <system-reminder> tags
_TOKENS_FOR_TOOLS = 600  # the instructions a provider adds when tools are present
_BYTES_PER_TOOL = 16  # the empty input schema Claude is sent for a tool without parameters
_BYTES_PER_ENFORCED_OBJECT = 64  # what making a schema enforceable adds to each object in it

# Fields whose value never goes to a provider: the gateway keeps them, or writes its own in their place
# (routes._named_upstream names the end user, and every upstream stream asks for its usage), which is part of
# _TOKENS_PER_REQUEST. Everything else is counted: a field added to the request is held for from the day it is
# accepted, whether or not anyone remembers this file.
_KEPT_BACK = {"metadata", "namespace", "prompt_cache", "store", "user", "safety_identifier", "stream",
              "stream_options"}
_KEPT_BACK_OF_A_MESSAGE: dict[str, Any] = {
    "annotations": True,
    # Where a piece of reasoning sat, for the gateway to put it back; a summary goes to no provider.
    "reasoning_details": {"__all__": {"index", "id", "summary", "text_offset", "tool_call_offset",
                                      "question_digest"}},
}
# The numbers that can be longer once read and written back (_growth_as_an_object): one with an exponent, and
# one with a fraction after 17 digits or more. Python writes any other in its shortest form, never longer.
# Looked for in the text's outline: every digit a 0, e and E an "e", the points kept, the rest blank. That takes
# the same few ms a MiB whatever the text; a regex took 0.8 s for 28 MiB of "e." (SEC-R1).
_OUTLINE = bytes(ord("0") if byte in b"0123456789" else ord("e") if byte in b"eE" else byte if byte in b"." else ord(" ")
                 for byte in range(256))
_GROWING = (b"0e", b"0" * 17 + b".")


class UnpricedModel(LookupError):
    """A model that may answer has no known price, so a USD cap cannot be enforced."""

    def __init__(self, model: str, provider_id: str):
        super().__init__(f"no price is known for {model!r} (provider {provider_id})")
        self.model = model
        self.provider_id = provider_id


class UnpricedSearch(UnpricedModel):
    """The call asks for a web search, whose fee is not known, so a USD cap cannot be enforced either."""

    def __init__(self, model: str, provider_id: str):
        super().__init__(model, provider_id)
        self.args = (f"no price is known for the web search of {model!r} (provider {provider_id})",)


@dataclass(frozen=True)
class CallBound:
    usd: float
    input_tokens: int
    output_tokens: int
    model: str  # the candidate the bound was priced at: the dearest
    provider_id: str


def _json_bytes(value: object) -> int:
    """The bytes of `value` as an adapter's HTTP client writes it: compact JSON, text left as UTF-8."""
    # Arguments can spell out a lone surrogate ("\\ud800"), which has no UTF-8: counted at its three bytes.
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode(errors="surrogatepass"))


def _message_bytes_and_images(message: InferRouteMessage) -> tuple[int, int]:
    """A message's JSON, less its images: those are priced by pixels, not by the bytes of their URLs."""
    images = [index for index, part in enumerate(message.content) if isinstance(part, ImagePart)] \
        if isinstance(message.content, list) else []
    kept_back = _KEPT_BACK_OF_A_MESSAGE
    if images:
        kept_back = {**kept_back, "content": {index: {"image_url": {"url"}} for index in images}}
    # pydantic's own JSON (compact, UTF-8), not json.dumps: this runs on the event loop for every message of
    # every call. A message holds no free-form values, so the two write the same bytes.
    size = len(message.model_dump_json(exclude_none=True, exclude=kept_back).encode())
    return size + sum(_growth_as_an_object(call.function.arguments) for call in message.tool_calls or ()), len(images)


def _may_grow(arguments: str) -> bool:
    outline = arguments.encode(errors="surrogatepass").translate(_OUTLINE)
    return any(number in outline for number in _GROWING)


def _growth_as_an_object(arguments: str) -> int:
    """How many bytes a tool call's arguments gain when they are sent as the object they hold (Claude) again.

    Only a float can grow: 1e15 is written back as 1000000000000000.0. The
    arguments are read only when they may hold such a number: this runs on
    the event loop, and a megabyte of plain ones (coordinates, say) took 57 ms.
    """
    if not _may_grow(arguments):
        return 0
    try:
        as_an_object = _json_bytes(json.loads(arguments))
    except (ValueError, RecursionError):
        return 0  # not JSON: only a provider that takes the text as it is gets it
    return max(0, as_an_object - len(arguments.encode()))


def _enforced_growth(schema_json: str) -> int:
    """The most bytes a schema gains when a provider rewrites it to enforce it (Claude, strict tools and formats).

    Each object gets additionalProperties and may get a description, and a
    keyword the provider cannot enforce moves into that description as text,
    which escapes its backslashes and quotes again.
    """
    return (_BYTES_PER_ENFORCED_OBJECT * schema_json.count("{") + schema_json.count("\\")
            + 2 * schema_json.count("'"))


def _tool_bytes(tool: Tool) -> int:
    text = json.dumps(tool.model_dump(mode="json", exclude_none=True))
    return len(text) + _BYTES_PER_TOOL + (_enforced_growth(text) if tool.function.strict else 0)


def _response_format_bytes(response_format: ResponseFormat) -> int:
    text = json.dumps(response_format.model_dump(mode="json", by_alias=True, exclude_none=True))
    return len(text) + (_enforced_growth(text) if response_format.type == "json_schema" else 0)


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


@once_per_object  # the quota, the budget and each attempt ask for the same request
def measure_input(request: InferRouteRequest, *, bytes_per_token: float, tokens_per_image: int) -> InputBound:
    # Every field but the messages, the tools and the format, which are counted one by one below.
    size = _json_bytes(request.model_dump(mode="json", by_alias=True, exclude_none=True,
                                          exclude=_KEPT_BACK | {"messages", "tools", "response_format"}))
    images = 0
    for message in request.messages:
        message_size, message_images = _message_bytes_and_images(message)
        size += message_size
        images += message_images
    size += sum(_tool_bytes(tool) for tool in request.tools or ())
    if request.response_format is not None:
        size += _response_format_bytes(request.response_format)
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
    default = _class_hint(adapter, "default_max_tokens")
    cap = request.output_cap or (default if isinstance(default, int) and default > 0 else assumed_output_tokens)
    if request.prediction is not None and _class_hint(adapter, "sends_prediction") is True:
        # Its rejected tokens bill at the output rate. Held on top of the cap: whether OpenAI counts them within it
        # has not been seen in a real reply (MONEY-R2). A byte is at least a token, as in the input's estimate.
        cap += _prediction_bytes(request)
    return cap


@once_per_object  # as measure_input: up to 28 MiB, and asked for by the quota, the budget and each attempt
def _prediction_bytes(request: InferRouteRequest) -> int:
    return _json_bytes(request.prediction)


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


def _candidate_usd(request: InferRouteRequest, provider: ProviderHealth, model: str, measured: InputBound,
                   output_tokens: int) -> float:
    one_hour = measured.one_hour_cache_writes
    usd = attempt_usd(_priced(model, provider), measured.for_model(model), output_tokens,
                      one_hour_cache_writes=one_hour)
    if request.searches_the_web and _class_hint(provider.adapter, "searches_the_web") is True:
        raise UnpricedSearch(model, provider.provider_id)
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

    Raises UnpricedModel when its price, its fallback's or its web search's is unknown.
    """
    measured = measure_input(request, bytes_per_token=bytes_per_token, tokens_per_image=tokens_per_image)
    output_tokens = output_token_bound(request, provider.adapter, assumed_output_tokens)
    return _candidate_usd(request, provider, model, measured, output_tokens)


def call_bound(request: InferRouteRequest, providers: list[ProviderHealth], *, bytes_per_token: float,
               tokens_per_image: int, assumed_output_tokens: int) -> CallBound | None:
    """The bound, or None when no provider serves the model (the router answers 404 and nothing is spent).

    Raises UnpricedModel when any candidate's price, its fallback's or its web search's is unknown.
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
        usd = _candidate_usd(request, provider, model, measured, output_tokens)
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
