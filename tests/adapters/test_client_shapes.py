"""Shapes ordinary OpenAI clients send that used to be a 400, or to break on another server (WIRE-P8)."""
import json

import httpx
import pytest
from pydantic import ValidationError

from app.adapters.openai import OpenAIAdapter, build_payload
from app.adapters.vllm import VLLMAdapter
from app.core.config import settings
from app.gateway.models import InferRouteRequest
from tests.gateway.app_harness import FakeAdapter, reply
from tests.gateway.conftest import harness  # noqa: F401 - the fixture


def _request(*messages: dict, **fields) -> InferRouteRequest:
    return InferRouteRequest.model_validate({
        "model": "m", "messages": list(messages) or [{"role": "user", "content": "hi"}], **fields})


def test_null_stream_is_a_plain_call():
    assert _request(stream=None).stream is False
    assert _request(stream=True).stream is True


ECHO = {"role": "assistant", "content": "42", "parsed": {"answer": 42}, "reasoning_content": "long thought",
        "reasoning": "long thought", "tool_calls": [
            {"index": 0, "id": "a", "type": "function",
             "function": {"name": "f", "arguments": "{}", "parsed_arguments": {}}}]}


def test_a_reply_replayed_as_it_came_is_taken_and_its_extras_go_nowhere():
    request = _request({"role": "user", "content": "hi"}, ECHO, {"role": "tool", "tool_call_id": "a", "content": "1"})
    assert build_payload(request, "m")["messages"][1] == {
        "role": "assistant", "content": "42",
        "tool_calls": [{"id": "a", "type": "function", "function": {"name": "f", "arguments": "{}"}}]}
    assert ECHO["parsed"] == {"answer": 42}  # the caller's own body is not changed


@pytest.mark.parametrize("message", [
    {"role": "user", "content": "hi", "reasoning_content": "x"},  # only a reply has these
    {"role": "assistant", "content": "hi", "thoughts": "x"},  # anything else is still named, not dropped
    {"role": "assistant", "content": None, "tool_calls": [{"id": "a", "function": {"name": "f", "arguments": "{}"},
                                                           "extra": 1}]},
])
def test_other_unknown_fields_are_still_refused(message):
    with pytest.raises(ValidationError, match="extra_forbidden"):
        _request(message)


def nested(depth: int) -> dict:
    value: dict = {}
    for _ in range(depth):
        value = {"not": value}
    return value


@pytest.mark.asyncio
@pytest.mark.parametrize("field,place", [
    ("tools", lambda deep: {"tools": [{"type": "function", "function": {"name": "f", "parameters": deep}}]}),
    ("response_format", lambda deep: {"response_format": {"type": "json_schema", "json_schema": {
        "name": "x", "schema": deep}}}),
    ("prediction", lambda deep: {"prediction": deep}),
    ("web_search_options", lambda deep: {"web_search_options": deep}),
    ("messages", lambda deep: {"messages": [{"role": "user", "content": "hi"}, {
        "role": "assistant", "content": "x", "annotations": [deep]}, {"role": "user", "content": "hi"}]}),
])
async def test_json_nested_too_deep_to_write_again_is_the_callers_400(harness, monkeypatch, field, place):  # noqa: F811
    monkeypatch.setattr(settings, "max_json_depth", 1000)  # as shipped (100), such a body is refused before it is parsed
    harness.providers(openai=("gpt-4.1", ("gpt-*",), FakeAdapter(reply(model="gpt-4.1"))))
    harness.keys_mode()
    key = await harness.issue("acme")
    refused = await harness.chat(key, model="gpt-4.1", **place(nested(400)))
    assert (refused.status_code, refused.json()["error"]["param"]) == (400, field)
    assert (await harness.chat(key, model="gpt-4.1", **place(nested(200)))).status_code == 200


@pytest.mark.asyncio
@pytest.mark.parametrize("adapter,openai_fields,role", [
    (OpenAIAdapter, True, "developer"), (OpenAIAdapter, False, "system"), (VLLMAdapter, False, "system")])
async def test_the_developer_role_is_openais_own(adapter, openai_fields, role):
    sent = []

    def answer(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]})

    server = adapter("http://t/v1", "", transport=httpx.MockTransport(answer), openai_fields=openai_fields)
    request = _request({"role": "developer", "content": "be brief"}, {"role": "user", "content": "hi"})
    await server.complete(request)
    assert [message["role"] for message in sent[0]["messages"]] == [role, "user"]
    assert request.messages[0].role == "developer"  # the request itself keeps what the caller said
