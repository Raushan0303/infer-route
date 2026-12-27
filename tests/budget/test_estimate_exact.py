"""The bound to the token and the cent, for requests whose every part is counted (Q-03).

tests/budget/test_estimate.py checks that the bound is never too low. These pin what it is, exactly, so a
planted bug that drops a part of the request from the count, or prices it at the wrong rate, fails here
(ci/mutate.py found such bugs surviving). Every number is worked out in the comment beside it.
"""
import json
import random

import pytest

from app.budget import estimate
from app.budget.estimate import (
    UnpricedModel,
    attempt_usd,
    call_bound,
    measure_input,
    output_token_bound,
    token_bound,
)
from app.gateway.models import InferRouteRequest
from app.routing.pricing import MODEL_PRICES
from app.routing.strategies import ProviderHealth

CONVERSATION = [
    {"role": "system", "content": "S" * 10},
    {"role": "user", "name": "bob", "content": "hello"},
    {"role": "assistant", "content": None, "tool_calls": [
        {"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": '{"q":1}'}}]},
    {"role": "tool", "tool_call_id": "call_1", "content": "result"},
    {"role": "assistant", "content": "ok",
     "reasoning_details": [{"type": "reasoning.text", "text": "think", "signature": "sig"}]},
    {"role": "user", "content": "go"},
]
# Each message as compact JSON, its null fields left out.
CONVERSATION_BYTES = (
    len('{"role":"system","content":"SSSSSSSSSS"}')  # 40
    + len('{"role":"user","content":"hello","name":"bob"}')  # 46
    + len('{"role":"assistant","tool_calls":[{"id":"call_1","type":"function",'
          '"function":{"name":"lookup","arguments":"{\\"q\\":1}"}}]}')  # 122
    + len('{"role":"tool","content":"result","tool_call_id":"call_1"}')  # 58
    + len('{"role":"assistant","content":"ok","reasoning_details":'
          '[{"type":"reasoning.text","text":"think","signature":"sig"}]}')  # 116
    + len('{"role":"user","content":"go"}'))  # 30
FIELDS = len('{"model":"claude-sonnet-5-5"}')  # 29: the request's other fields
FRAMING = 384 + 40 * len(CONVERSATION)  # per request, and per message
INPUT = CONVERSATION_BYTES + FIELDS + FRAMING
TOOL = {"type": "function", "function": {"name": "lookup", "description": "find",
                                         "parameters": {"type": "object", "properties": {"q": {"type": "integer"}}}}}
SCHEMA = {"type": "json_schema", "json_schema": {"name": "a", "schema": {"type": "object",
                                                                          "properties": {"x": {"type": "string"}}}}}


def request(**fields) -> InferRouteRequest:
    return InferRouteRequest.model_validate({"model": "claude-sonnet-5-5", "messages": CONVERSATION, **fields})


def tokens(req: InferRouteRequest) -> int:
    return measure_input(req, bytes_per_token=1, tokens_per_image=0).tokens


def test_every_part_of_every_message_is_counted():
    assert tokens(request()) == INPUT == 1065


def test_tools_count_their_json_without_empty_fields_and_the_providers_instructions():
    # Each tool as JSON: no "strict": null; 16 bytes for the schema Claude is sent when a tool has none; and the
    # 600 tokens a provider adds for tools.
    assert tokens(request(tools=[TOOL])) - tokens(request()) == len(json.dumps(TOOL)) + 16 + 600 == 767


def test_a_strict_tool_counts_what_making_its_schema_enforceable_adds():
    strict = {**TOOL, "function": {**TOOL["function"], "strict": True}}
    plain = {**TOOL, "function": {**TOOL["function"], "strict": False}}
    # 5 objects in the tool's JSON, 64 bytes each; "true" is one byte shorter than "false".
    assert json.dumps(strict).count("{") == 5
    assert tokens(request(tools=[strict])) - tokens(request(tools=[plain])) == 5 * 64 - 1


def test_a_schemas_escapes_and_quotes_count_again_where_it_is_enforced():
    # A keyword Claude cannot enforce moves into a description, where its backslashes and quotes are escaped again.
    schema = {"type": "string", "pattern": "\\d'"}  # as JSON: two backslashes and one quote
    enforced = {"type": "json_schema", "json_schema": {"name": "a", "schema": schema}}
    assert tokens(request(response_format=enforced)) - tokens(request()) == \
        len(json.dumps(enforced)) + 3 * 64 + 2 + 2 * 1


def test_a_response_format_counts_its_json_by_its_wire_names():
    # 5 objects, 64 bytes each to make them enforceable.
    assert tokens(request(response_format=SCHEMA)) - tokens(request()) == len(json.dumps(SCHEMA)) + 5 * 64 == 444
    json_object = {"type": "json_object"}  # no schema to enforce
    assert tokens(request(response_format=json_object)) - tokens(request()) == len(json.dumps(json_object)) == 23


def test_arguments_that_grow_when_sent_as_an_object_count_what_they_grow_to():
    def with_arguments(arguments: str) -> int:
        return tokens(request(messages=[{"role": "user", "content": "q"}, {"role": "assistant", "tool_calls": [
            {"id": "c", "type": "function", "function": {"name": "f", "arguments": arguments}}]}]))

    # 1e15 goes to Claude as 1000000000000000.0: 14 bytes more. 1.5 stays itself, and nothing is taken off.
    assert with_arguments('{"n":1e15}') - with_arguments('{"n":1000}') == 14
    assert with_arguments('{"n": 1.5}') == with_arguments('{"n": 100}')
    assert with_arguments('{"n": 1.0e+25}') == with_arguments('{"n": 1000000}')  # shorter as 1e+25: not taken off
    assert with_arguments('{"n": 1e15') == with_arguments('{"n": 1000')  # not JSON: the text as it is


def test_only_a_number_with_an_exponent_or_past_17_digits_is_read_to_see_whether_it_grows():
    rng = random.Random(8)
    for _ in range(20_000):
        whole = str(rng.randrange(10 ** rng.randrange(1, 25)))
        number = f"{rng.choice(['', '-'])}{whole}.{'0' * rng.choice([0, 0, 3, 8])}{rng.randrange(10 ** rng.randrange(1, 22))}"
        grows = len(json.dumps(json.loads(number))) > len(number)
        assert not grows or estimate._MAY_GROW.search(number), number
    assert estimate._growth_as_an_object("12345678901234567.0") == 3  # goes out as 1.2345678901234568e+16
    assert not estimate._MAY_GROW.search(json.dumps({"path": [1.5, -0.25, 1234567890123456.5], "id": 12345678901234567}))


def test_text_outside_the_messages_counts_its_utf8_bytes():
    def with_key(key: str) -> int:
        return tokens(request(prompt_cache_key=key))

    assert with_key("\u0928" * 10) - with_key("n" * 10) == 10 * (3 - 1)  # not the six of its \\u0928 escape


def test_a_request_that_writes_no_one_hour_entries_is_not_priced_at_the_one_hour_rate():
    assert not measure_input(request(), bytes_per_token=1, tokens_per_image=0).one_hour_cache_writes


SONNET = MODEL_PRICES["claude-sonnet-5-5"]  # $2 in, $10 out, $2.50 cache write, $4 1-hour write; US 1.1x
MINI = MODEL_PRICES["gpt-4o-mini"]  # $0.15 in, $0.60 out, no cache-write rate, no regions


def test_an_attempt_is_priced_at_the_dearest_input_rate_in_the_dearest_region():
    # 1,000 in at the $2.50 cache-write rate + 100 out at $10, times 1.1 for US-only.
    assert attempt_usd(SONNET, 1000, 100) == pytest.approx((1000 * 2.5 + 100 * 10) / 1e6 * 1.1)
    # 1-hour writes: $4 a million.
    assert attempt_usd(SONNET, 1000, 100, one_hour_cache_writes=True) == pytest.approx(
        (1000 * 4.0 + 100 * 10) / 1e6 * 1.1)


def test_a_model_without_cache_write_prices_is_priced_at_its_input_rate():
    assert attempt_usd(MINI, 1000, 100) == pytest.approx((1000 * 0.15 + 100 * 0.60) / 1e6)  # 0.00021


class Fallbacks:
    """An adapter whose model a server-side refusal fallback may answer too (as AnthropicAdapter's can)."""

    def __init__(self, *models: str):
        self._models = models

    def server_fallback_models(self, requested: str) -> tuple[str, ...]:
        return self._models


def provider(adapter, pid="anthropic") -> ProviderHealth:
    return ProviderHealth(provider_id=pid, adapter=adapter, base_url="", default_model="claude-sonnet-5-5",
                          model_patterns=("claude-*",))


def test_a_refusal_fallback_adds_its_dearest_target():
    plain = call_bound(request(max_tokens=100), [provider(object())], bytes_per_token=1, tokens_per_image=0,
                       assumed_output_tokens=100)
    with_fallbacks = call_bound(request(max_tokens=100),
                                [provider(Fallbacks("claude-haiku-5-5", "claude-opus-4-8"))],
                                bytes_per_token=1, tokens_per_image=0, assumed_output_tokens=100)
    opus = attempt_usd(MODEL_PRICES["claude-opus-4-8"], INPUT + len(',"max_tokens":100'), 100)
    assert with_fallbacks.usd == pytest.approx(plain.usd + opus)


def test_the_dearest_candidate_is_the_bound_and_a_cheaper_one_never_replaces_it():
    dear = ProviderHealth(provider_id="dear", adapter=object(), base_url="", default_model="claude-opus-4-8",
                          model_patterns=("claude-*",))
    cheap = ProviderHealth(provider_id="cheap", adapter=object(), base_url="", default_model="claude-haiku-5-5",
                           model_patterns=("claude-*",))
    auto = InferRouteRequest.model_validate({"model": "auto", "messages": CONVERSATION, "max_tokens": 100})
    for order in ([dear, cheap], [cheap, dear]):
        bound = call_bound(auto, order, bytes_per_token=1, tokens_per_image=0, assumed_output_tokens=100)
        assert (bound.provider_id, bound.model) == ("dear", "claude-opus-4-8")


class Default:
    def __init__(self, value):
        self.value = value

    @property
    def default_max_tokens(self):
        return self.value


@pytest.mark.parametrize("default, expected", [(1, 1), (0, 777), (None, 777), (-5, 777)])
def test_the_output_bound_is_the_adapters_own_positive_default_else_the_setting(default, expected):
    assert output_token_bound(InferRouteRequest.model_validate(
        {"model": "m", "messages": [{"role": "user", "content": "hi"}]}), Default(default), 777) == expected


def test_the_token_bound_is_the_largest_candidates():
    small = ProviderHealth(provider_id="small", adapter=Default(100), base_url="", default_model="claude-sonnet-5-5",
                           model_patterns=("claude-*",))
    large = ProviderHealth(provider_id="large", adapter=Default(5000), base_url="",
                           default_model="claude-sonnet-5-5", model_patterns=("claude-*",))
    req = InferRouteRequest.model_validate({"model": "claude-sonnet-5-5", "messages": CONVERSATION})
    for order in ([small, large], [large, small]):
        assert token_bound(req, order, bytes_per_token=1, tokens_per_image=0, assumed_output_tokens=1) == INPUT + 5000


def test_a_fallback_target_without_a_known_window_counts_whole_in_the_token_bound():
    # 1,200,000 input tokens: the Opus fallback is capped at its 1M window, one the catalog does not know is not.
    big = InferRouteRequest.model_validate(
        {"model": "claude-sonnet-5-5", "max_tokens": 10, "messages": [{"role": "user", "content": "x" * 1_200_000}]})
    counted = token_bound(big, [provider(Fallbacks("claude-opus-4-8", "claude-unlisted-1"))], bytes_per_token=1,
                          tokens_per_image=0, assumed_output_tokens=10)
    one_attempt = 1_000_000  # the requested Sonnet 5.5, capped at its window
    framing = (len('{"role":"user","content":""}') + len('{"model":"claude-sonnet-5-5","max_tokens":10}')
               + 384 + 40)
    assert counted == one_attempt + 1_200_000 + framing + 10  # the unlisted fallback whole, and its output


def test_the_unpriced_model_error_names_the_model_and_the_provider():
    error = UnpricedModel("gpt-9-preview", "openai")
    assert str(error) == "no price is known for 'gpt-9-preview' (provider openai)"
    assert (error.model, error.provider_id) == ("gpt-9-preview", "openai")


def test_reasoning_sent_back_counts_its_text_its_signature_and_its_encrypted_data():
    turn = {"role": "assistant", "content": "ok", "reasoning_details": [
        {"type": "reasoning.text", "text": "think", "signature": "sig", "index": 0, "summary": "never sent"},
        {"type": "reasoning.encrypted", "data": "opaque-blob"},
    ]}
    plain = {"role": "assistant", "content": "ok"}
    with_reasoning = InferRouteRequest.model_validate(
        {"model": "claude-sonnet-5-5", "messages": [{"role": "user", "content": "hi"}, turn]})
    without = InferRouteRequest.model_validate(
        {"model": "claude-sonnet-5-5", "messages": [{"role": "user", "content": "hi"}, plain]})
    # Its JSON, less what stays in the gateway (its index, a summary).
    sent = ('[{"type":"reasoning.text","text":"think","signature":"sig"},'
            '{"type":"reasoning.encrypted","data":"opaque-blob"}]')
    assert tokens(with_reasoning) - tokens(without) == len(',"reasoning_details":') + len(sent)


def test_a_model_with_no_one_hour_write_price_bills_its_input_rate_for_one_hour_writes():
    # gpt-4o-mini: $0.15 in, no cache-write price of either kind. A request that may write 1-hour entries
    # costs it nothing more: there is no rate to be charged at above the input rate.
    price = MODEL_PRICES["gpt-4o-mini"]
    assert attempt_usd(price, 1_000_000, 0, one_hour_cache_writes=True) == pytest.approx(0.15)
    assert attempt_usd(price, 1_000_000, 0, one_hour_cache_writes=False) == pytest.approx(0.15)
