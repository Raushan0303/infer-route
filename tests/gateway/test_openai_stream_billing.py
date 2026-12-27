"""What a stream from the real OpenAI adapter is booked as, however it ends, over a real connection.

OpenAI reports a stream's usage in its last chunk only. A stream that ended
before it (the provider broke off, the gateway shut down) was booked with 0
input tokens, which for an uncapped tenant is almost free, and its token
quota never heard of the prompt. The fake adapters start a stream the way
Claude does, with the input counted, so none of their tests could see it:
here the adapter, its HTTP client and the server's bytes are the real thing.
"""
import json
import math
from contextlib import asynccontextmanager

import pytest
from opentelemetry.trace import SpanKind

from app.adapters.openai import OpenAIAdapter
from app.gateway import streaming
from app.gateway.input_estimate import estimated_input_tokens
from app.gateway.models import InferRouteRequest
from app.routing.model_catalog import context_window
from tests.adapters.loopback_server import Abrupt, loopback
from tests.gateway.test_see_failures import exported  # noqa: F401 - a fixture
from tests.gateway.test_streaming import PROMPT, PROMPT_ESTIMATE, leave_after, sse_data

MODEL = "gpt-4.1"
INPUT_USD, OUTPUT_USD = 2.00 / 1e6, 8.00 / 1e6
BODY = {"model": MODEL, "messages": [{"role": "user", "content": PROMPT}], "stream": True, "max_tokens": 500}
HEAD = b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\n"


def _chunk(**fields) -> bytes:
    return b"data: " + json.dumps({"id": "chatcmpl-1", "object": "chat.completion.chunk", "model": MODEL,
                                   **fields}).encode() + b"\n\n"


def _said(text: str, finish_reason: str | None = None) -> bytes:
    return _chunk(choices=[{"index": 0, "delta": {"content": text}, "finish_reason": finish_reason}])


TEXT = _said("Hel") + _said("lo")  # 5 bytes: 3 output tokens at the least
USAGE = _chunk(choices=[], usage={"prompt_tokens": 990, "completion_tokens": 7, "total_tokens": 997})


@asynccontextmanager
async def openai_that_streams(harness, sent: bytes):
    """The real adapter as the gateway's provider, before a server that answers every call with `sent`."""
    async with loopback(lambda served, body: sent) as server:
        adapter = OpenAIAdapter(server.url, "k", provider_id="openai", openai_fields=True)
        harness.providers(openai=(MODEL, ("gpt-*",), adapter))
        try:
            yield server
        finally:
            await adapter.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("sent,booked", [
    (TEXT + _said("", "stop") + USAGE + b"data: [DONE]\n\n", ("stream", 990, 7, "priced")),
    (TEXT, ("stream:upstream_error", PROMPT_ESTIMATE, 3, "estimated")),
    (TEXT + _said("", "stop") + b"data: [DONE]\n\n", ("stream", PROMPT_ESTIMATE, 3, "estimated")),
], ids=["finished", "broke_off", "finished_without_usage"])
async def test_a_stream_is_booked_with_its_input_however_it_ended(harness, sent, booked):
    harness.keys_mode()
    quota = harness.quotas()
    api_key = await harness.issue("acme")
    async with openai_that_streams(harness, Abrupt(HEAD + sent)) as server:
        r = await harness.request("POST", "/v1/chat/completions", key=api_key, json=BODY)
    assert server.received[0]["stream_options"] == {"include_usage": True}
    ended = sse_data(r.text)[-1]
    assert ended == "[DONE]" if booked[0] == "stream" else ended["error"]["billed"] == "maybe"
    _, input_tokens, output_tokens, _ = booked
    [row] = harness.usage_rows
    assert (row["routing_decision"], row["input_tokens"], row["output_tokens"], row["cost_status"]) == booked
    assert row["cost_usd"] == pytest.approx(input_tokens * INPUT_USD + output_tokens * OUTPUT_USD)
    counted = (await quota.used(row["tenant_id"]))[0]
    if row["routing_decision"] == "stream" and row["cost_status"] == "estimated":
        # Finished, and nobody said for how much: the row is an estimate, the quota keeps the whole hold (as a plain
        # reply's does), the 500 output tokens it may have used among it.
        assert counted >= input_tokens + BODY["max_tokens"]
    else:
        assert counted == input_tokens + output_tokens


PIXEL = "data:image/png;base64,iVBORw0KGgo="
SHOWN = "word" * 100  # 100 tokens, then 4 for the message and 3 for the request


@pytest.mark.asyncio
@pytest.mark.parametrize("model,detail,images_booked", [
    ("gpt-4.1", "low", 85), ("gpt-4.1", "auto", 85 + 4 * 170), ("gpt-4.1", None, 85 + 4 * 170),
    ("gpt-4o-2024-08-06", "high", 85 + 4 * 170), ("gpt-4o-mini", "low", 2833), ("gpt-4o-mini", "auto", 2833 + 4 * 5667),
])
async def test_an_image_is_booked_as_a_typical_one_not_at_the_most_one_can_bill(harness, model, detail, images_booked):
    """It was booked at the ceiling a budget holds: 48,169 tokens for a one-pixel image on gpt-4.1."""
    harness.open_mode()
    image = {"type": "image_url", "image_url": {"url": PIXEL} | ({"detail": detail} if detail else {})}
    content = [{"type": "text", "text": SHOWN}, image, image]
    text = TEXT.replace(json.dumps(MODEL).encode(), json.dumps(model).encode())  # the reply names the model it is from
    async with openai_that_streams(harness, Abrupt(HEAD + text)):
        await harness.request("POST", "/v1/chat/completions", json=BODY | {
            "model": model, "messages": [{"role": "user", "content": content}]})
    [row] = harness.usage_rows
    assert (row["input_tokens"], row["cost_status"]) == (100 + 4 + 3 + 2 * images_booked, "estimated")


_CALL = {"id": "call_1", "type": "function", "function": {"name": "look", "arguments": '{"q":"atlas"}'}}  # 17 bytes
_TOOL = {"type": "function", "function": {"name": "look", "description": "Suche in Köln"}}
_SCHEMA = {"type": "json_schema", "json_schema": {"name": "answer", "schema": {"type": "object"}}}
_TOOLS_SENT = '[{"type":"function","function":{"name":"look","description":"Suche in Köln"}}]'  # 79 bytes
_SCHEMA_SENT = '{"type":"json_schema","json_schema":{"name":"answer","schema":{"type":"object"}}}'  # 81 bytes
_ANSWERED = [{"role": "user", "content": "hi"}, {"role": "assistant", "tool_calls": [_CALL]},
             {"role": "tool", "tool_call_id": "call_1", "content": "found"}]


@pytest.mark.parametrize("request_fields,tokens", [
    ({"messages": [{"role": "user", "content": "hi"}]}, 1 + 4 + 3),
    ({"messages": [{"role": "user", "content": "ok, thanks a lot"}] * 99}, 99 * (4 + 4) + 3),
    ({"messages": [{"role": "user", "content": "word " * 800}]}, 1000 + 4 + 3),
    ({"messages": [{"role": "assistant", "refusal": "I cannot do that"}] * 2}, 2 * (4 + 4) + 3),
    ({"messages": _ANSWERED}, (2 + 17 + 5) // 4 + 3 * 4 + 3),
    ({"messages": [{"role": "user", "content": "hi"}], "tools": [_TOOL]},
     math.ceil((2 + len(_TOOLS_SENT.encode())) / 4) + 4 + 3),
    ({"messages": [{"role": "user", "content": "hi"}], "response_format": _SCHEMA},
     math.ceil((2 + len(_SCHEMA_SENT.encode())) / 4) + 4 + 3),
    ({"messages": [{"role": "user", "name": "Rajendra", "content": "hello"}]}, 4 + 4 + 3),
], ids=["one_word", "many_short_messages", "one_long", "refusals", "tool_call", "tools", "schema", "name"])
def test_the_estimate_counts_what_the_model_reads_and_no_ceilings(request_fields, tokens):
    """Charged, so pinned to the token: it was built on the budget's bound, which may rise and only be held.

    With the bound's own framing, a one-word prompt was booked at 26 tokens,
    and would have been at 435 once that framing grew.
    """
    request = InferRouteRequest.model_validate({"model": MODEL, **request_fields})
    assert estimated_input_tokens(request, MODEL) == tokens


def test_a_tool_with_half_a_surrogate_pair_in_it_is_estimated_all_the_same():
    """JSON can spell one out. It has no UTF-8, and an error here would lose the stream's charge and its row."""
    tool = {"type": "function", "function": {"name": "look", "parameters": {"title": "\ud83d"}}}
    request = InferRouteRequest.model_validate(BODY | {"tools": [tool]})
    assert estimated_input_tokens(request, MODEL) > PROMPT_ESTIMATE


def test_the_estimate_is_never_more_than_the_models_context_window():
    request = InferRouteRequest.model_validate({"model": "gpt-4.1", "messages": [
        {"role": "user", "content": "word" * 2_000_000}]})
    assert estimated_input_tokens(request, "gpt-4.1") == context_window("gpt-4.1")


@pytest.mark.asyncio
async def test_the_trace_of_a_stream_that_broke_off_has_the_estimated_input(harness, exported):  # noqa: F811
    harness.open_mode()
    async with openai_that_streams(harness, Abrupt(HEAD + TEXT)):
        await harness.request("POST", "/v1/chat/completions", json=BODY)
    [span] = [span for span in exported.get_finished_spans() if span.kind == SpanKind.SERVER]
    assert (span.attributes["gen_ai.usage.input_tokens"], span.attributes["gen_ai.usage.output_tokens"]) == \
        (PROMPT_ESTIMATE, 3)


@pytest.mark.asyncio
async def test_a_graceful_shutdown_that_cuts_a_stream_books_its_input(harness):
    """An ordinary deploy: the server closes the client's connection, and the stream does not end within the grace."""
    harness.keys_mode()
    quota = harness.quotas()
    api_key = await harness.issue("acme")
    async with openai_that_streams(harness, HEAD + TEXT):  # then silence, the connection still open
        received = await leave_after(BODY, chunks=3, spec_version="2.3",
                                     headers=[(b"authorization", f"Bearer {api_key}".encode())])
        assert b"lo" in b"".join(received) and harness.usage_rows == []
        await streaming.drain_finishing_streams(grace_s=0.01)
    [row] = harness.usage_rows
    assert (row["routing_decision"], row["input_tokens"], row["cost_status"]) == \
        ("stream:client_closed", PROMPT_ESTIMATE, "estimated")
    assert (await quota.used(row["tenant_id"]))[0] == PROMPT_ESTIMATE + row["output_tokens"]
