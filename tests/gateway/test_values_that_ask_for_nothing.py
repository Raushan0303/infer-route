"""A value that asks for what a model does anyway is no reason to refuse a call, or to pass a provider over (WIRE-N2).

Stock clients and chat UIs send every setting with each call, at its default:
presence_penalty 0, frequency_penalty 0, logit_bias {}, top_logprobs 0. Two
penalties of 0 were a 400 on every Claude model, and with "auto" they took
Claude off the list. Now such a value counts as not sent wherever the provider
has no parameter for it. Any other value is a 400 that names the field, as before.
"""
import json

import httpx
import pytest

from app.adapters.anthropic import AnthropicAdapter
from app.adapters.errors import FailureKind, ProviderError
from app.adapters.openai import OpenAIAdapter
from app.gateway.errors import from_validation_error
from app.gateway.models import NOTHING_ASKED, InferRouteRequest
from tests.adapters.anthropic_fake import FakeAnthropic, message, text

CLAUDE = "claude-sonnet-5-5"
_REPLY = {"id": "chatcmpl-1", "model": "m", "usage": {"prompt_tokens": 1, "completion_tokens": 1}, "choices": [
    {"index": 0, "message": {"role": "assistant", "content": "hi"}, "finish_reason": "stop"}]}
# What a chat UI sends when nobody has touched its settings.
UNTOUCHED = {"temperature": 1, "top_p": 1, "n": 1, "presence_penalty": 0, "frequency_penalty": 0, "logit_bias": {},
             "logprobs": False, "top_logprobs": 0, "stop": None, "seed": None, "user": None, "functions": None}


def _body(**fields) -> dict:
    return {"model": CLAUDE, "messages": [{"role": "user", "content": "hi"}], **fields}


def _request(**fields) -> InferRouteRequest:
    return InferRouteRequest.model_validate(_body(**fields))


def _claude(fake: FakeAnthropic) -> AnthropicAdapter:
    return AnthropicAdapter("https://api.anthropic.test/v1", "sk-ant-test", http_client=fake.http_client())


def _openai_like(bodies: list[dict], provider_id: str = "groq") -> OpenAIAdapter:
    def answer(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json=_REPLY)

    return OpenAIAdapter("https://api.test/v1", "sk-test", provider_id=provider_id,
                         transport=httpx.MockTransport(answer), openai_fields=provider_id == "openai")


@pytest.mark.parametrize("field, value", [
    ("presence_penalty", 0), ("presence_penalty", 0.0), ("presence_penalty", -0.0), ("presence_penalty", None),
    ("frequency_penalty", 0), ("frequency_penalty", 0.0), ("frequency_penalty", -0.0), ("frequency_penalty", None),
    ("logit_bias", {}), ("verbosity", "medium"), ("seed", None), ("top_logprobs", 0), ("functions", None)])
def test_claude_is_asked_as_if_it_had_not_been_sent(field, value):
    adapter = _claude(FakeAnthropic())
    assert adapter.build_params(_request(**{field: value})) == adapter.build_params(_request())


@pytest.mark.parametrize("field, value", [
    ("presence_penalty", 0.01), ("frequency_penalty", -0.01), ("logit_bias", {"5": 0}), ("verbosity", "low"),
    ("seed", 0),  # a seed like any other
    ("web_search_options", {})])  # asks for a search
def test_a_value_that_asks_for_something_is_still_refused_by_name(field, value):
    with pytest.raises(ProviderError) as refusal:
        _claude(FakeAnthropic()).build_params(_request(**{field: value}))
    error = refusal.value
    assert (error.kind, error.status, error.param) == (FailureKind.UNSUPPORTED, 400, field) and field in str(error)


@pytest.mark.asyncio
async def test_an_openai_compatible_server_gets_the_penalties_and_not_openais_own_fields():
    bodies: list[dict] = []
    reply = await _openai_like(bodies).complete(_request(**NOTHING_ASKED))
    assert bodies == [_body(presence_penalty=0, frequency_penalty=0)]
    assert not reply.dropped_params  # nothing was asked for that it did not get
    with pytest.raises(ProviderError) as refusal:
        await _openai_like(bodies).complete(_request(logit_bias={"5": 1}))
    assert refusal.value.param == "logit_bias"


@pytest.mark.asyncio
async def test_openai_gets_every_one_as_it_came():
    bodies: list[dict] = []
    await _openai_like(bodies, "openai").complete(_request(**NOTHING_ASKED))
    assert bodies == [_body(**NOTHING_ASKED)]


@pytest.mark.asyncio
async def test_auto_does_not_pass_claude_over_for_an_untouched_setting(harness):
    fake, elsewhere = FakeAnthropic(message(text("ok"))), []
    harness.open_mode()
    harness.providers(anthropic=(CLAUDE, (), _claude(fake)),
                      groq=("llama-3.3-70b-versatile", (), _openai_like(elsewhere)))
    for _ in range(4):  # in turns
        assert (await harness.chat(model="auto", **UNTOUCHED)).status_code == 200
    assert (len(fake.requests), len(elsewhere)) == (2, 2)
    for _ in range(4):  # a penalty only the other one takes
        assert (await harness.chat(model="auto", **UNTOUCHED | {"presence_penalty": 0.5})).status_code == 200
    assert (len(fake.requests), len(elsewhere)) == (2, 6)


@pytest.mark.parametrize("fields, param", [
    ({"functions": []}, "functions"), ({"temprature": 0}, "temprature"),  # only null sets nothing
    ({"top_logprobs": 1}, "logprobs"), ({"logprobs": True, "top_logprobs": 0}, "logprobs")])
def test_the_reader_still_refuses_what_could_change_the_answer(fields, param):
    with pytest.raises(ValueError) as refusal:
        _request(**fields)
    error = from_validation_error(refusal.value)
    assert (error.status, error.param) == (400, param)
