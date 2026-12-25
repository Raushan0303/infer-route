"""Errors a client can act on, in OpenAI's shape on every endpoint (G7).

- An overloaded Claude (529) was a 502 with no Retry-After, and meshloop
  does not retry a 529 at all; it is now a 503 with Retry-After.
- A prompt over the model's context window came back with code null; OpenAI
  clients look for `context_length_exceeded`.
- Every error off the chat path (FastAPI's HTTPException, an unknown path or
  method) was FastAPI's {"detail": ...}; it is now {"error": {...}} too.
- An extra key inside a content part was reported as "Input should be a
  valid string" (the first branch of the content union), not as the key;
  reporting the deepest error then put a union member's class name in
  `param` (tool_choice.NamedToolChoice.function.name), which it no longer does.
  Labels are told from the caller's own keys by the request's annotations,
  so a logit_bias key that spells a class name is still named.

Providers are fakes: Claude's is the real SDK over a mock transport.
"""
from typing import Annotated, Optional, Union, get_origin

import httpx
import pytest
from pydantic import ValidationError

from app.adapters.anthropic import AnthropicAdapter
from app.adapters.openai import OpenAIAdapter
from app.gateway import errors
from app.gateway.errors import from_validation_error
from app.gateway.models import InferRouteRequest
from tests.adapters.anthropic_fake import FakeAnthropic, error_response
from tests.gateway.app_harness import FakeAdapter, reply

CLAUDE = ("claude-sonnet-5-5", ("claude-*",))


def _claude(harness, *replies) -> FakeAnthropic:
    fake = FakeAnthropic(*replies)
    adapter = AnthropicAdapter("https://api.anthropic.test/v1", "sk-ant-test", model="claude-sonnet-5-5",
                               http_client=fake.http_client())
    harness.providers(anthropic=(*CLAUDE, adapter))
    return fake


def _openai_compatible(harness, status: int, error: dict, provider_id: str = "vllm") -> None:
    def server(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json={"error": error})

    adapter = OpenAIAdapter("https://vllm.test/v1", "", provider_id=provider_id,
                            transport=httpx.MockTransport(server))
    harness.providers(**{provider_id: ("llama-3-8b", ("llama-*",), adapter)})


# ----------------------------------------------------------------------
# An overloaded provider is a 503 with Retry-After
# ----------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("headers,retry_after", [({"retry-after": "7"}, "7"), ({}, "1")])
async def test_an_overloaded_claude_is_a_503_with_retry_after(harness, headers, retry_after):
    harness.open_mode()
    _claude(harness, error_response(529, "overloaded_error", "Overloaded", headers=headers))
    r = await harness.chat()
    assert r.status_code == 503, r.text
    assert r.headers["retry-after"] == retry_after
    error = r.json()["error"]
    assert (error["type"], error["code"]) == ("server_error", "provider_overloaded")


@pytest.mark.asyncio
async def test_a_stream_whose_claude_is_overloaded_before_the_first_byte_is_a_503(harness):
    harness.open_mode()
    _claude(harness, error_response(529, "overloaded_error", "Overloaded", headers={"retry-after": "3"}))
    r = await harness.chat(stream=True)
    assert r.status_code == 503 and r.headers["retry-after"] == "3"


@pytest.mark.asyncio
async def test_every_provider_overloaded_or_rate_limited_is_a_503_after_the_soonest_wait(harness):
    from app.adapters.errors import ProviderError

    harness.open_mode()
    busy = FakeAdapter(ProviderError.from_status("a", 529, "Overloaded", retry_after_s=9))
    limited = FakeAdapter(ProviderError.from_status("b", 429, "Slow down", retry_after_s=4))
    harness.providers(a=("m-1", ("m-*",), busy), b=("m-1", ("m-*",), limited))
    r = await harness.chat(model="auto")
    assert r.status_code == 503 and r.headers["retry-after"] == "4"


@pytest.mark.asyncio
async def test_an_overloaded_provider_with_another_failing_is_still_a_502(harness):
    from app.adapters.errors import ProviderError

    harness.open_mode()
    busy = FakeAdapter(ProviderError.from_status("a", 529, "Overloaded"))
    broken = FakeAdapter(ProviderError.from_status("b", 500, "boom"))
    harness.providers(a=("m-1", ("m-*",), busy), b=("m-1", ("m-*",), broken))
    r = await harness.chat(model="auto")
    assert r.status_code == 502


# ----------------------------------------------------------------------
# A context overflow says so
# ----------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("detail", [
    "prompt is too long: 1050000 tokens > 1000000 maximum",
    "input length and `max_tokens` exceed context limit: 199000 + 16000 > 200000, decrease input length or "
    "`max_tokens` and try again",
])
async def test_a_claude_context_overflow_is_context_length_exceeded(harness, detail):
    harness.open_mode()
    _claude(harness, error_response(400, "invalid_request_error", detail))
    r = await harness.chat()
    assert r.status_code == 400
    error = r.json()["error"]
    assert (error["type"], error["code"], error["param"]) == (
        "invalid_request_error", "context_length_exceeded", "messages")


@pytest.mark.asyncio
async def test_another_claude_400_keeps_its_own_code(harness):
    harness.open_mode()
    _claude(harness, error_response(400, "invalid_request_error", "messages: roles must alternate"))
    r = await harness.chat()
    assert r.status_code == 400 and r.json()["error"]["code"] is None


@pytest.mark.asyncio
async def test_an_openai_compatible_server_that_sends_no_code_for_an_overflow_gets_one(harness):
    harness.open_mode()
    _openai_compatible(harness, 400, {"message": "This model's maximum context length is 8192 tokens. However, you "
                                                "requested 9000 tokens.", "type": "BadRequestError", "code": None})
    r = await harness.chat(model="llama-3-8b")
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "context_length_exceeded"


@pytest.mark.asyncio
async def test_openais_own_overflow_code_passes_through(harness):
    harness.open_mode()
    _openai_compatible(harness, 400, {"message": "too long", "type": "invalid_request_error",
                                      "param": "messages", "code": "context_length_exceeded"}, provider_id="openai")
    r = await harness.chat(model="llama-3-8b")
    assert r.json()["error"]["code"] == "context_length_exceeded"


# ----------------------------------------------------------------------
# OpenAI's error shape everywhere
# ----------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("method,path,body,status", [
    ("POST", "/v1/rag/query", {"query": "q"}, 503),  # no RAG service: an HTTPException in the route
    ("GET", "/v1/no-such-route", None, 404),
    ("DELETE", "/v1/chat/completions", None, 405),
    ("POST", "/v1/feedback", {}, 400),
])
async def test_errors_off_the_chat_path_are_in_openais_shape(harness, method, path, body, status):
    harness.open_mode()
    r = await harness.request(method, path, json=body)
    assert r.status_code == status, r.text
    payload = r.json()
    assert set(payload["error"]) >= {"message", "type", "param", "code"}
    assert isinstance(payload["error"]["message"], str) and payload["error"]["message"]
    assert payload["detail"] == payload["error"]["message"]  # kept for callers written against FastAPI's body


@pytest.mark.asyncio
async def test_a_405_keeps_its_allow_header(harness):
    harness.open_mode()
    r = await harness.request("GET", "/v1/chat/completions")
    assert r.status_code == 405 and "POST" in r.headers["allow"]


@pytest.mark.asyncio
@pytest.mark.parametrize("part,param", [
    ({"type": "text", "text": "x", "foo": 1}, "messages[0].content[0].foo"),
    ({"type": "text", "text": "x", "cache_control": {"type": "persistent"}}, "messages[0].content[0].cache_control.type"),
    ({"type": "image_url", "image_url": {"url": "https://x.test/a.png", "zoom": 2}},
     "messages[0].content[0].image_url.zoom"),
])
async def test_a_bad_key_inside_a_content_part_is_named(harness, part, param):
    harness.open_mode()
    harness.sonnet(reply())
    r = await harness.chat(messages=[{"role": "user", "content": [part]}])
    assert r.status_code == 400
    error = r.json()["error"]
    assert error["param"] == param, error
    assert "valid string" not in error["message"]


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_choice,param,code", [
    ({"type": "function", "function": {}}, "tool_choice.function.name", "missing_required_parameter"),
    ({"type": "function", "function": {"name": "f"}, "x": 1}, "tool_choice.x", "unsupported_parameter"),
    (5, "tool_choice", "invalid_value"),
])
async def test_a_bad_member_of_a_plain_union_is_named_by_its_wire_path(harness, tool_choice, param, code):
    # tool_choice is "auto" | ... | NamedToolChoice, and pydantic puts the
    # member's class name in the location; it is not a field the caller sent.
    harness.open_mode()
    harness.sonnet(reply())
    r = await harness.chat(tool_choice=tool_choice,
                           tools=[{"type": "function", "function": {"name": "f", "parameters": {}}}])
    assert r.status_code == 400
    error = r.json()["error"]
    assert (error["param"], error["code"]) == (param, code), error
    assert "NamedToolChoice" not in error["message"]


def test_an_unknown_key_that_spells_a_class_name_is_still_named():
    with pytest.raises(ValidationError) as caught:
        InferRouteRequest.model_validate({"model": "m", "messages": [{"role": "user", "content": "hi"}],
                                          "TextPart": 1})
    error = from_validation_error(caught.value)
    assert (error.param, error.code) == ("TextPart", "unsupported_parameter")


@pytest.mark.parametrize("key", ["Message", "Usage", "Tool", "NamedToolChoice", "str", "a[b]"])
def test_a_dict_key_the_caller_sent_is_kept_whatever_it_spells(key):
    # logit_bias's keys are the caller's own: a key that spells a model class
    # (any loaded, SDK types included) or a type label is still named.
    with pytest.raises(ValidationError) as caught:
        InferRouteRequest.model_validate({"model": "m", "messages": [{"role": "user", "content": "hi"}],
                                          "logit_bias": {key: "x"}})
    assert from_validation_error(caught.value).param == f"logit_bias.{key}"


def test_a_discriminated_unions_tag_is_not_named_as_a_field():
    # pydantic puts the member's tag ("json_schema") in the location, before
    # the member's own json_schema field.
    with pytest.raises(ValidationError) as caught:
        InferRouteRequest.model_validate({"model": "m", "messages": [{"role": "user", "content": "hi"}],
                                          "response_format": {"type": "json_schema", "json_schema": {"name": 1}}})
    assert from_validation_error(caught.value).param == "response_format.json_schema.name"


@pytest.mark.parametrize("annotation,is_union", [
    (int | str, True), (Union[int, str], True), (int | None, True), (Optional[int], True),
    (list[int], False), (int, False), (Annotated[int | str, "x"], False),
])
def test_both_spellings_of_a_union_are_a_union(annotation, is_union):
    """`A | B` has the origin types.UnionType before Python 3.14 and typing.Union from 3.14 on."""
    assert errors._is_union(get_origin(annotation)) is is_union


def test_the_walk_drops_a_pep_604_unions_labels_without_typing_union(monkeypatch):
    """Before 3.14 `A | B` is not typing.Union, and the walk kept pydantic's labels in `param`
    (messages[0].content.list[tagged-union[TextPart,ImagePart]][0].text.foo). Taking typing.Union
    away makes 3.14 see the models' unions as 3.11-3.13 do, so the newest interpreter catches it too."""
    monkeypatch.setattr(errors, "Union", object())
    with pytest.raises(ValidationError) as caught:
        InferRouteRequest.model_validate({"model": "m", "messages": [
            {"role": "user", "content": [{"type": "text", "text": "x", "foo": 1}]}]})
    assert from_validation_error(caught.value).param == "messages[0].content[0].foo"
