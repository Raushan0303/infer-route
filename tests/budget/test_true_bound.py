"""The hold is a true upper bound on input tokens, whatever the text (MON-02).

A byte-level tokenizer (o200k, cl100k, Llama 3's, any BPE over UTF-8 bytes)
never makes more tokens than the text has bytes, so one token per byte is a
ceiling that holds for every such model. The old bound, one token per two
bytes, was beaten by dense text: random base64 makes 1.37 o200k tokens per
guessed token, rare CJK 1.98 (money.md, MON-02).

These tests use the gateway's own bound settings (routes._bound_settings),
so a default that drifts back below one token per byte fails them.
"""
import base64
import json
import random

import pytest

from app.budget.estimate import call_bound, measure_input, token_bound
from app.gateway.models import InferRouteRequest, InferRouteUsage
from app.gateway.routes import _bound_settings
from app.routing.pricing import cost_of_call
from app.routing.strategies import ProviderHealth


def bound_kwargs() -> dict:
    settings = _bound_settings()
    return dict(bytes_per_token=settings.bytes_per_token, tokens_per_image=settings.tokens_per_image,
                assumed_output_tokens=settings.assumed_output_tokens)


def serving(model: str, provider_id: str = "p") -> ProviderHealth:
    return ProviderHealth(provider_id=provider_id, adapter=object(), base_url="", default_model=model,
                          model_patterns=(model,))


def chat(model: str, messages: list[dict], **fields) -> InferRouteRequest:
    return InferRouteRequest.model_validate({"model": model, "messages": messages, **fields})


def test_a_dense_base64_tool_result_is_held_at_no_less_than_it_costs():
    # The map's probe: gpt-4o, a 160,000-byte base64 tool result, max_tokens
    # 1000. o200k counts it at 109,247 input tokens, which cost $0.283118; the
    # old bound held $0.210200.
    blob = base64.b64encode(random.Random(7).randbytes(120_000)).decode()
    assert len(blob) == 160_000
    request = chat("gpt-4o", [
        {"role": "user", "content": "Summarise the attachment."},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "fetch", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": blob},
    ], max_tokens=1000)
    bound = call_bound(request, [serving("gpt-4o")], **bound_kwargs())
    true_cost = cost_of_call("gpt-4o", InferRouteUsage(input_tokens=109_247, output_tokens=1000)).usd
    assert true_cost == pytest.approx(0.2831175)
    assert bound.usd >= true_cost


# Alphabets of dense text: each draws characters that tokenize badly.
_DENSE_ALPHABETS = {
    "base64": [chr(c) for c in b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/="],
    "cjk": [chr(c) for c in range(0x4E00, 0x9FFF)],
    "cjk_ext_b": [chr(c) for c in range(0x20000, 0x2A6DF)],
    "emoji": [chr(c) for c in range(0x1F300, 0x1FAFF)],
    "punctuation": list("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"),
    "devanagari": [chr(c) for c in range(0x0900, 0x097F)],
}


def _dense_text(rng: random.Random) -> str:
    alphabet = _DENSE_ALPHABETS[rng.choice(sorted(_DENSE_ALPHABETS))]
    return "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 3000)))


def _dense_conversation(rng: random.Random) -> tuple[list[dict], int]:
    """A conversation of dense text in every place a model reads it, and the UTF-8 bytes of that text."""
    texts = [_dense_text(rng) for _ in range(5)]
    arguments = json.dumps({"q": texts[2]})
    messages = [
        {"role": "user", "content": texts[0]},
        {"role": "user", "content": [{"type": "text", "text": texts[1]}]},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "search", "arguments": arguments}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": texts[3]},
        {"role": "assistant", "content": texts[4]},
    ]
    read = [texts[0], texts[1], arguments, texts[3], texts[4]]
    return messages, sum(len(text.encode()) for text in read)


@pytest.mark.parametrize("seed", range(200))
def test_the_input_bound_is_never_below_the_bytes_the_model_reads(seed):
    # The property: no byte-level tokenizer makes more tokens than this text
    # has bytes, so a bound at or above the byte count covers every one.
    rng = random.Random(seed)
    messages, content_bytes = _dense_conversation(rng)
    request = chat("gpt-4o", messages, max_tokens=rng.randint(1, 4096))
    kwargs = bound_kwargs()
    measured = measure_input(request, bytes_per_token=kwargs["bytes_per_token"],
                             tokens_per_image=kwargs["tokens_per_image"])
    assert measured.for_model("gpt-4o") >= content_bytes
    worst = cost_of_call("gpt-4o", InferRouteUsage(input_tokens=content_bytes, output_tokens=request.output_cap))
    assert call_bound(request, [serving("gpt-4o")], **kwargs).usd >= worst.usd


def test_input_past_the_context_window_is_held_at_the_window():
    # A prompt over the window is refused by the provider and never billed, so
    # the most a call can bill is the window: a 1.5 MB prompt on a 1M-token
    # Claude model holds 1M input tokens, not 1.5M.
    messages = [{"role": "user", "content": "a" * 1_500_000}]
    sonnet = call_bound(chat("claude-sonnet-5-5", messages, max_tokens=100), [serving("claude-sonnet-5-5")],
                        **bound_kwargs())
    assert sonnet.input_tokens == 1_000_000
    quota = token_bound(chat("claude-sonnet-5-5", messages, max_tokens=100), [serving("claude-sonnet-5-5")],
                        **bound_kwargs())
    assert quota == 1_000_000  # the window holds the output too (see the next test)
    # A model whose window the catalog does not know is held at every byte.
    unknown_window = call_bound(chat("gpt-4o", messages, max_tokens=100), [serving("gpt-4o")], **bound_kwargs())
    assert unknown_window.input_tokens > 1_500_000


def test_a_token_quota_hold_never_exceeds_the_models_window_output_included():
    # The window holds what a model reads and what it writes, so no call can
    # count more tokens than it (SK8-2). A 990 KB prompt with no max_tokens
    # held 990,000 input tokens plus a 16,384 output cap: more than the shipped
    # daily quota of 1,000,000, a 400 that meshloop does not retry.
    messages = [{"role": "user", "content": "a" * 990_000}]
    request = chat("claude-sonnet-5-5", messages)
    assert token_bound(request, [serving("claude-sonnet-5-5")], **bound_kwargs()) == 1_000_000
    # A model whose window the catalog does not know keeps every byte and the whole cap.
    unknown = token_bound(chat("gpt-4o", messages), [serving("gpt-4o")], **bound_kwargs())
    assert unknown > 990_000 + bound_kwargs()["assumed_output_tokens"]


def _anthropic(model: str, *, refusal_fallbacks: bool) -> ProviderHealth:
    from app.adapters.anthropic import AnthropicAdapter
    adapter = AnthropicAdapter(base_url="https://api.anthropic.com/v1", api_key="test", model=model,
                               refusal_fallbacks=refusal_fallbacks)
    return ProviderHealth(provider_id="anthropic", adapter=adapter, base_url="", default_model=model,
                          model_patterns=("claude-*",))


def test_a_refusal_fallback_attempt_is_held_against_the_token_quota_as_the_money_bound_holds_it():
    # A declined attempt counts, then its fallback does: the reply's usage sums
    # both (anthropic._sum_usage) and the quota settles to that sum (RC1-1).
    # The hold counted one attempt, so a fallback near a 1M window could take
    # a scope about a window past its limit.
    model = "claude-opus-5-5"
    request = chat(model, [{"role": "user", "content": "x" * 10_000}], max_tokens=1000)
    one_attempt = token_bound(request, [_anthropic(model, refusal_fallbacks=False)], **bound_kwargs())
    with_fallback = token_bound(request, [_anthropic(model, refusal_fallbacks=True)], **bound_kwargs())
    assert with_fallback == 2 * one_attempt  # every fallback target has a 1M window, so no cap applies
    # Each attempt is capped at its own model's window, so a call counts two windows at most.
    long_request = chat(model, [{"role": "user", "content": "a" * 1_500_000}], max_tokens=100)
    assert token_bound(long_request, [_anthropic(model, refusal_fallbacks=True)], **bound_kwargs()) == 2_000_000


def test_a_bytes_per_token_setting_above_one_is_refused_at_startup():
    # Above 1 the hold would again assume fewer tokens than dense text makes.
    from pydantic import ValidationError

    from app.core.config import Settings
    assert Settings().budget_bytes_per_token == 1.0
    assert Settings(budget_bytes_per_token=0.5).budget_bytes_per_token == 0.5  # a bigger hold is allowed
    with pytest.raises(ValidationError):
        Settings(budget_bytes_per_token=2.0)
