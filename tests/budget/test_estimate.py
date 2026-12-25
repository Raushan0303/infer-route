"""The upper bound a budget reserves: never less than what the call can bill."""
import json

import pytest

from app.adapters.anthropic import AnthropicAdapter
from app.budget.estimate import (
    UnpricedModel,
    attempt_usd,
    call_bound,
    input_token_bound,
    output_token_bound,
)
from app.gateway.models import InferRouteRequest
from app.routing.pricing import price_for
from app.routing.strategies import ProviderHealth

BOUND = dict(bytes_per_token=2.0, tokens_per_image=5000, assumed_output_tokens=16384)


def request(**fields) -> InferRouteRequest:
    fields.setdefault("messages", [{"role": "user", "content": "hi"}])
    return InferRouteRequest.model_validate({"model": "auto", **fields})


class PlainAdapter:
    """An adapter that declares no output default and no fallbacks."""


def provider(provider_id="p", adapter=None, default_model="claude-sonnet-5-5", patterns=("claude-*",), **kw):
    return ProviderHealth(provider_id=provider_id, adapter=adapter or PlainAdapter(), base_url="",
                          default_model=default_model, model_patterns=patterns, **kw)


def anthropic(model="claude-sonnet-5-5", **options) -> AnthropicAdapter:
    # Never called: the bound only reads its settings.
    return AnthropicAdapter(base_url="https://api.anthropic.com/v1", api_key="test", model=model, **options)


def test_input_bound_counts_every_byte_the_model_reads():
    text = "x" * 1000
    plain = input_token_bound(request(messages=[{"role": "user", "content": text}]),
                              bytes_per_token=2.0, tokens_per_image=5000)
    assert plain == 500 + 2 + 16 + 8  # text/2, the role, the framing, one message
    tool_turns = request(messages=[
        {"role": "user", "content": text},
        {"role": "assistant", "content": None,
         "tool_calls": [{"id": "call_1", "type": "function",
                         "function": {"name": "search", "arguments": json.dumps({"q": "y" * 400})}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": "z" * 2000},
    ])
    assert input_token_bound(tool_turns, bytes_per_token=2.0, tokens_per_image=5000) > plain + 1200


def test_images_and_tool_definitions_add_to_the_bound():
    image = {"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}}
    with_images = request(messages=[{"role": "user", "content": [{"type": "text", "text": "what?"}, image, image]}])
    assert input_token_bound(with_images, bytes_per_token=2.0, tokens_per_image=5000) >= 10_000
    tool = {"type": "function", "function": {"name": "lookup", "description": "d" * 300,
                                             "parameters": {"type": "object", "properties": {}}}}
    with_tools = request(tools=[tool])
    assert input_token_bound(with_tools, bytes_per_token=2.0, tokens_per_image=5000) >= 600 + 150


def test_output_bound_is_max_tokens_else_the_adapters_default_else_the_setting():
    assert output_token_bound(request(max_tokens=300), anthropic(), 16384) == 300
    assert output_token_bound(request(), anthropic(default_max_tokens=8000), 16384) == 8000
    assert output_token_bound(request(), PlainAdapter(), 16384) == 16384


def test_a_mocks_invented_attributes_are_not_hints():
    from unittest.mock import MagicMock
    assert output_token_bound(request(), MagicMock(), 16384) == 16384


def test_cache_writes_are_priced_pessimistically():
    # input $2, cache write $2.50, output $10 per 1M; a Claude call can run
    # US-only at 1.1x, and only its reply says where it ran.
    price = price_for("claude-sonnet-5-5")
    assert attempt_usd(price, 1_000_000, 0) == pytest.approx(2.50 * 1.1)
    assert attempt_usd(price, 0, 1_000_000) == pytest.approx(10.0 * 1.1)


def test_a_provider_that_does_not_bill_by_region_is_bounded_at_its_list_price():
    assert attempt_usd(price_for("gpt-4o-mini"), 1_000_000, 1_000_000) == pytest.approx(0.15 + 0.60)


def test_the_bound_is_priced_at_the_dearest_candidate():
    cheap = provider("cheap", default_model="claude-haiku-5-5")
    dear = provider("dear", default_model="claude-opus-5-5")
    bound = call_bound(request(max_tokens=1000), [cheap, dear], **BOUND)
    assert (bound.provider_id, bound.model) == ("dear", "claude-opus-5-5")
    assert bound.usd == pytest.approx(attempt_usd(price_for("claude-opus-5-5"), bound.input_tokens, 1000))


def test_a_pinned_model_is_priced_as_itself():
    bound = call_bound(request(model="claude-haiku-5-5", max_tokens=100), [provider()], **BOUND)
    assert bound.model == "claude-haiku-5-5"


def test_a_server_side_fallback_adds_its_dearest_targets_attempt():
    with_fallbacks = provider(adapter=anthropic("claude-sonnet-5-5"))
    without = provider(adapter=anthropic("claude-sonnet-5-5", refusal_fallbacks=False))
    opus = provider(adapter=anthropic("claude-opus-5-5"), default_model="claude-opus-5-5")
    plain = call_bound(request(max_tokens=1000), [without], **BOUND)
    sonnet = call_bound(request(max_tokens=1000), [with_fallbacks], **BOUND)
    opus_bound = call_bound(request(max_tokens=1000), [opus], **BOUND)
    tokens = (plain.input_tokens, 1000)
    # Claude Sonnet 5.5 falls back to Claude Sonnet 5; Claude Opus 5.5 to Opus 4.8 / Opus 5.
    assert sonnet.usd == pytest.approx(plain.usd + attempt_usd(price_for("claude-sonnet-5"), *tokens))
    assert opus_bound.usd == pytest.approx(attempt_usd(price_for("claude-opus-5-5"), *tokens)
                                           + attempt_usd(price_for("claude-opus-5"), *tokens))


def test_anthropic_hints_follow_its_settings():
    adapter = anthropic("claude-sonnet-5-5", default_max_tokens=12000)
    assert adapter.default_max_tokens == 12000
    assert adapter.server_fallback_models("auto") == ("claude-sonnet-5",)
    assert adapter.server_fallback_models("claude-fable-5-2") == ("claude-opus-4-8", "claude-opus-5")
    assert adapter.server_fallback_models("claude-haiku-5-5") == ()  # Haiku 5.5 has no fallback
    assert anthropic(refusal_fallbacks=False).server_fallback_models("claude-opus-5-5") == ()


def test_an_unpriced_model_cannot_be_bounded():
    gpt = provider("openai", default_model="gpt-9-preview", patterns=("gpt-*",))
    with pytest.raises(UnpricedModel) as e:
        call_bound(request(model="gpt-9-preview"), [gpt], **BOUND)
    assert e.value.model == "gpt-9-preview" and e.value.provider_id == "openai"


def test_a_model_nobody_serves_has_no_bound():
    assert call_bound(request(model="mistral-large"), [provider()], **BOUND) is None


def test_a_flat_priced_self_hosted_model_is_free():
    vllm = provider("vllm", default_model="llama-3-8b", patterns=("llama-*",), flat_price=True)
    assert call_bound(request(model="llama-3-8b"), [vllm], **BOUND).usd == 0.0
