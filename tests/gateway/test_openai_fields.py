"""OpenAI's own fields reach OpenAI, and service_tier is priced or refused (G8).

They used to be dropped in silence: service_tier, safety_identifier and
prompt_cache_key were accepted and never sent (a "flex" call, half price at
OpenAI, ran and was billed at standard rates); the reply lost
system_fingerprint, service_tier and usage.completion_tokens_details; and
verbosity, logit_bias, prediction, web_search_options, modalities and
prompt_cache_retention were a 400 even for a call OpenAI serves. Now each
goes to OpenAI as it came; a provider without it refuses one that changes
the answer (UNSUPPORTED: "auto" moves on, a pinned call gets a 400) and
names one that does not in x_routing.dropped_params.
"""
import json

import httpx
import pytest

from app.adapters.anthropic import AnthropicAdapter
from app.adapters.errors import FailureKind, ProviderError
from app.adapters.openai import OpenAIAdapter
from app.cache.exact_cache import canonical_json, request_hash
from app.cache.semantic_cache import semantic_partition
from app.gateway.errors import from_validation_error
from app.gateway.models import InferRouteRequest, InferRouteUsage
from app.routing.pricing import cost_of_call
from tests.adapters.anthropic_fake import FakeAnthropic, message, text
from tests.gateway.app_harness import FakeAdapter, reply

# The fields OpenAI takes that only it is sent, each with a value a client might send.
OPENAI_FIELDS = {
    "service_tier": "default",
    "safety_identifier": "user-hash-1",
    "prompt_cache_key": "agent-7",
    "prompt_cache_retention": "24h",
    "verbosity": "low",
    "logit_bias": {"50256": -100},
    "prediction": {"type": "content", "content": "def f():"},
    "web_search_options": {"search_context_size": "low"},
    "modalities": ["text"],
}
# Of those, the ones that change the answer: refused where they cannot be honoured.
ANSWER_CHANGING = ("verbosity", "logit_bias", "web_search_options")
# The ones that do not, and that a provider without them leaves out, saying so.
ANSWER_NEUTRAL = ("safety_identifier", "prompt_cache_key", "prompt_cache_retention", "prediction")


class Upstream:
    """An OpenAI-compatible server: records each body, answers `reply`."""

    def __init__(self, reply_body: dict | None = None):
        self.bodies: list[dict] = []
        self._reply = reply_body or _reply_body()

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.bodies.append(json.loads(request.content))
        return httpx.Response(200, json=self._reply)


def _reply_body(**top) -> dict:
    return {"id": "chatcmpl-1", "model": "gpt-4o",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5}, **top}


def _openai(upstream: Upstream, *, openai_fields: bool = True, provider_id: str = "openai") -> OpenAIAdapter:
    return OpenAIAdapter("https://api.openai.test/v1", "sk-test", provider_id=provider_id,
                         transport=httpx.MockTransport(upstream), openai_fields=openai_fields)


def _request(**fields) -> InferRouteRequest:
    return InferRouteRequest.model_validate(
        {"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}], **fields})


# ----------------------------------------------------------------------
# Forwarded when OpenAI serves the call
# ----------------------------------------------------------------------

@pytest.mark.asyncio
async def test_openai_gets_each_of_its_fields_as_it_came():
    upstream = Upstream()
    await _openai(upstream).complete(_request(**OPENAI_FIELDS))
    sent = upstream.bodies[0]
    for field, value in OPENAI_FIELDS.items():
        assert sent[field] == value, field


@pytest.mark.asyncio
async def test_the_reply_keeps_openais_own_fields():
    upstream = Upstream(_reply_body(system_fingerprint="fp_1", service_tier="default", usage={
        "prompt_tokens": 10, "completion_tokens": 50,
        "completion_tokens_details": {"reasoning_tokens": 40, "accepted_prediction_tokens": 0}}))
    response = await _openai(upstream).complete(_request())
    assert (response.system_fingerprint, response.service_tier) == ("fp_1", "default")
    assert response.completion_tokens_details == {"reasoning_tokens": 40, "accepted_prediction_tokens": 0}
    assert response.usage.service_tier == "default"


@pytest.mark.asyncio
async def test_a_stream_keeps_them_too():
    chunks = [
        {"id": "c1", "model": "gpt-4o", "system_fingerprint": "fp_2", "service_tier": "default",
         "choices": [{"index": 0, "delta": {"role": "assistant", "content": "hi"}}]},
        {"id": "c1", "model": "gpt-4o", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        {"id": "c1", "model": "gpt-4o", "choices": [], "usage": {
            "prompt_tokens": 3, "completion_tokens": 9, "completion_tokens_details": {"reasoning_tokens": 7}}},
    ]
    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    adapter = OpenAIAdapter("https://api.openai.test/v1", "sk-test", openai_fields=True, transport=httpx.MockTransport(
        lambda request: httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body.encode())))
    events = [event async for event in adapter.stream(_request())]
    final = events[-1].reply
    assert (final.system_fingerprint, final.service_tier) == ("fp_2", "default")
    assert final.completion_tokens_details == {"reasoning_tokens": 7}
    assert final.usage.service_tier == "default"


# ----------------------------------------------------------------------
# Elsewhere: refused when they change the answer, named when they do not
# ----------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("field", ANSWER_CHANGING)
async def test_a_provider_without_an_answer_changing_field_refuses_it_before_the_call(field):
    upstream = Upstream()
    with pytest.raises(ProviderError) as caught:
        await _openai(upstream, openai_fields=False, provider_id="vllm").complete(
            _request(**{field: OPENAI_FIELDS[field]}))
    assert (caught.value.kind, caught.value.status, caught.value.param) == (FailureKind.UNSUPPORTED, 400, field)
    assert upstream.bodies == []


@pytest.mark.asyncio
async def test_a_provider_without_the_answer_neutral_ones_leaves_them_out_and_says_so():
    upstream = Upstream()
    fields = {field: OPENAI_FIELDS[field] for field in ANSWER_NEUTRAL} | {"service_tier": "auto",
                                                                           "modalities": ["text"]}
    response = await _openai(upstream, openai_fields=False, provider_id="groq").complete(_request(**fields))
    assert set(upstream.bodies[0]) == {"model", "messages"}
    assert sorted(response.dropped_params) == sorted(ANSWER_NEUTRAL)  # service_tier and modalities change nothing
    assert response.usage.service_tier is None  # Groq's own tier names are not OpenAI's


def _claude(fake: FakeAnthropic) -> AnthropicAdapter:
    return AnthropicAdapter("https://api.anthropic.test/v1", "sk-ant-test", http_client=fake.http_client())


@pytest.mark.parametrize("field", ANSWER_CHANGING)
def test_claude_refuses_an_answer_changing_openai_field(field):
    with pytest.raises(ProviderError) as caught:
        _claude(FakeAnthropic()).build_params(_request(model="claude-sonnet-5-5", **{field: OPENAI_FIELDS[field]}))
    assert (caught.value.kind, caught.value.param) == (FailureKind.UNSUPPORTED, field)


@pytest.mark.asyncio
async def test_claude_maps_what_it_has_and_names_what_it_leaves_out():
    fake = FakeAnthropic(message(text("ok")))
    fields = {field: OPENAI_FIELDS[field] for field in ANSWER_NEUTRAL if field != "safety_identifier"}
    response = await _claude(fake).complete(_request(model="claude-sonnet-5-5", safety_identifier="user-hash-1",
                                                     service_tier="default", **fields))
    sent = fake.last_body
    assert sent["metadata"] == {"user_id": "user-hash-1"}  # OpenAI's successor to `user`
    assert sent["service_tier"] == "standard_only"  # "default": standard capacity, at the standard price
    assert sorted(response.dropped_params) == sorted(fields)


@pytest.mark.asyncio
async def test_claude_gets_auto_as_auto():
    fake = FakeAnthropic(message(text("ok")))
    await _claude(fake).complete(_request(model="claude-sonnet-5-5", service_tier="auto"))
    assert fake.last_body["service_tier"] == "auto"


# ----------------------------------------------------------------------
# service_tier: priced, or refused
# ----------------------------------------------------------------------

@pytest.mark.parametrize("tier", ["flex", "priority", "scale", "batch", "standard_only"])
def test_a_tier_the_price_table_cannot_price_is_a_400(tier):
    with pytest.raises(Exception) as caught:
        _request(service_tier=tier)
    error = from_validation_error(caught.value)
    assert (error.status, error.code, error.param) == (400, "unsupported_value", "service_tier")


def test_modalities_other_than_text_are_a_400():
    with pytest.raises(Exception) as caught:
        _request(modalities=["text", "audio"])
    error = from_validation_error(caught.value)
    assert (error.status, error.param) == (400, "modalities")


@pytest.mark.parametrize("tier,status", [(None, "priced"), ("default", "priced"), ("standard", "priced"),
                                         ("priority", "unknown"), ("flex", "unknown"), ("scale", "unknown")])
def test_a_call_is_priced_only_at_a_tier_the_table_has_rates_for(tier, status):
    usage = InferRouteUsage(input_tokens=1000, output_tokens=100, service_tier=tier)
    assert cost_of_call("gpt-4o", usage).status == status


@pytest.mark.asyncio
async def test_a_claude_call_served_at_priority_has_an_unknown_cost():
    fake = FakeAnthropic(message(text("ok"), usage={"input_tokens": 10, "output_tokens": 5,
                                                    "service_tier": "priority"}))
    response = await _claude(fake).complete(_request(model="claude-sonnet-5-5"))
    assert response.usage.service_tier == "priority"
    assert cost_of_call(response.model, response.usage).status == "unknown"


@pytest.mark.asyncio
async def test_the_gateway_reply_carries_openais_fields_and_prices_the_tier(harness):
    harness.open_mode()
    served = reply(model="gpt-4o", provider="openai", system_fingerprint="fp_9", service_tier="default",
                   completion_tokens_details={"reasoning_tokens": 3},
                   usage=InferRouteUsage(input_tokens=10, output_tokens=5, service_tier="default"))
    harness.providers(openai=("gpt-4o", ("gpt-4o*",), FakeAdapter(served)))
    r = await harness.chat(model="gpt-4o", service_tier="default")
    body = r.json()
    assert (body["system_fingerprint"], body["service_tier"]) == ("fp_9", "default")
    assert body["usage"]["completion_tokens_details"] == {"reasoning_tokens": 3}
    assert body["x_routing"]["cost_status"] == "priced"
    flex = await harness.chat(model="gpt-4o", service_tier="flex")
    assert flex.status_code == 400 and flex.json()["error"]["param"] == "service_tier"


@pytest.mark.asyncio
async def test_a_reply_without_openais_fields_has_none_of_them(harness):
    harness.open_mode()
    harness.sonnet(reply())
    body = (await harness.chat()).json()
    assert "system_fingerprint" not in body and "service_tier" not in body
    assert "completion_tokens_details" not in body["usage"]


def test_answer_changing_fields_split_the_response_caches_and_unset_ones_change_no_key():
    plain = _request()
    assert all(field not in canonical_json(plain) for field in ANSWER_CHANGING)  # keys made before still match
    for field in ANSWER_CHANGING:
        asked = _request(**{field: OPENAI_FIELDS[field]})
        assert request_hash(asked) != request_hash(plain), field
        assert semantic_partition(asked) != semantic_partition(plain), field
    neutral = _request(**{field: OPENAI_FIELDS[field] for field in ANSWER_NEUTRAL})
    assert request_hash(neutral) == request_hash(plain)
