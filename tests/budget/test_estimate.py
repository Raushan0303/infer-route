"""The upper bound a budget reserves: never less than what the call can bill."""
import json
import math

import pytest

from app.adapters.anthropic import AnthropicAdapter
from app.budget.estimate import (
    UnpricedModel,
    attempt_usd,
    call_bound,
    input_token_bound,
    output_token_bound,
    token_bound,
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
    fields = '{"model":"auto"}'
    message = '{"role":"user","content":""}'
    # The JSON at two bytes a token, then the allowances for the request and for one message.
    assert plain == math.ceil((len(text) + len(message) + len(fields)) / 2) + 384 + 40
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
    # Closer than approx's millionth: a price is per 1,000,000 tokens, not 1,000,001.
    assert attempt_usd(price_for("gpt-4o-mini"), 1_000_000, 1_000_000) == pytest.approx(0.15 + 0.60, rel=1e-9)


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


def test_the_hold_covers_the_fallback_named_for_a_later_system_message():
    adapter = anthropic("claude-sonnet-5-6")
    asked = request(max_tokens=1000, messages=[{"role": "user", "content": "x" * 5000},
                                               {"role": "system", "content": "Be terse."}])
    [named] = adapter.build_params(asked)[0]["fallbacks"]
    bound = call_bound(asked, [provider(adapter=adapter, default_model="claude-sonnet-5-6")], **BOUND)
    both = [attempt_usd(price_for(m), bound.input_tokens, 1000) for m in ("claude-sonnet-5-6", named["model"])]
    assert named["model"] in adapter.server_fallback_models("auto") and bound.usd >= sum(both) > both[0]


def test_anthropic_hints_follow_its_settings():
    adapter = anthropic("claude-sonnet-5-5", default_max_tokens=12000)
    assert adapter.default_max_tokens == 12000
    assert adapter.server_fallback_models("auto") == ("claude-sonnet-5",)
    assert adapter.server_fallback_models("claude-fable-5-1") == ("claude-opus-4-8", "claude-opus-5")
    # Fable 5.1 bills more than either Opus, so a call to 5.2 is held for it.
    assert adapter.server_fallback_models("claude-fable-5-2") == ("claude-fable-5-1", "claude-opus-4-8",
                                                                  "claude-opus-5")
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


def _with_images(model: str, images: int) -> InferRouteRequest:
    picture = {"type": "image_url", "image_url": {"url": "https://example.com/scan.png", "detail": "high"}}
    return request(model=model, max_tokens=1,
                   messages=[{"role": "user", "content": [{"type": "text", "text": "describe"}] + [picture] * images}])


# What an image adds beside its pixels: its part's JSON without the URL, at the byte a token of BYTE_BOUND.
IMAGE_PART_TOKENS = len(',{"type":"image_url","image_url":{"detail":"high"}}')
BYTE_BOUND = {**BOUND, "bytes_per_token": 1.0}


def _gpt_4o_mini_image_tokens(width: int, height: int) -> int:
    # OpenAI's formula (developers.openai.com/api/docs/guides/images-vision): fit in 2048 x 2048,
    # the shortest side down to 768, then 2833 + 5667 per 512-px tile on gpt-4o-mini.
    scale = min(1.0, 2048 / max(width, height))
    width, height = int(width * scale), int(height * scale)
    if min(width, height) > 768:
        scale = 768 / min(width, height)
        width, height = int(width * scale), int(height * scale)
    return 2833 + 5667 * (-(-width // 512)) * (-(-height // 512))


def test_an_image_on_gpt_4o_mini_is_reserved_at_the_most_one_image_can_bill():
    # Round 1 (MS-10): 5000 tokens per image, about a seventh of what gpt-4o-mini bills.
    gpt = provider(default_model="gpt-4o-mini", patterns=("gpt-*",))
    no_images = call_bound(_with_images("gpt-4o-mini", 0), [gpt], **BOUND).input_tokens
    bound = call_bound(_with_images("gpt-4o-mini", 50), [gpt], **BOUND)
    per_image = (bound.input_tokens - no_images) / 50
    assert per_image >= _gpt_4o_mini_image_tokens(1024, 2048) == 36_835
    assert per_image >= max(_gpt_4o_mini_image_tokens(w, h) for w, h in [(768, 2048), (2048, 768), (4000, 4000),
                                                                         (512, 512), (1536, 2048)]) == 48_169


def test_a_model_the_catalog_lacks_is_reserved_at_the_largest_allowance_it_knows():
    vllm = provider("vllm", default_model="llava-next", patterns=("llava-*",), flat_price=True,
                    cost_per_1m_input=1.0, cost_per_1m_output=1.0)
    no_images = call_bound(_with_images("llava-next", 0), [vllm], **BYTE_BOUND).input_tokens
    assert call_bound(_with_images("llava-next", 2), [vllm], **BYTE_BOUND).input_tokens - no_images == \
        2 * (48_169 + IMAGE_PART_TOKENS)


@pytest.mark.parametrize("model,per_image", [
    ("claude-sonnet-5-5", 4784),  # Claude 4.7 and later: the high-resolution tier
    ("claude-haiku-4-5", 1568),  # the standard tier
    ("gpt-4o", 85 + 8 * 170),  # 8 tiles at most: 768 x 2048 after scaling
])
def test_each_model_is_reserved_at_its_own_figure_and_the_setting_is_a_floor(model, per_image):
    serving = provider(default_model=model, patterns=(model,))

    def image_tokens(floor: int) -> int:
        settings = {**BYTE_BOUND, "tokens_per_image": floor}
        return (call_bound(_with_images(model, 1), [serving], **settings).input_tokens
                - call_bound(_with_images(model, 0), [serving], **settings).input_tokens)

    assert image_tokens(0) == per_image + IMAGE_PART_TOKENS
    assert image_tokens(5000) == max(5000, per_image) + IMAGE_PART_TOKENS  # a deployer may hold more, never less


def test_the_token_quota_bound_counts_an_image_at_its_models_figure():
    gpt = provider(default_model="gpt-4o-mini", patterns=("gpt-*",))
    assert token_bound(_with_images("gpt-4o-mini", 1), [gpt], **BOUND) >= 48_169
