"""OpenAI-compatible adapter (OpenAI, Groq, vLLM): fields forwarded unchanged, replies read in full."""
import json

import httpx
import pytest

from app.adapters.errors import FailureKind, ProviderError, ProviderUnreachable
from app.adapters.openai import OUTPUT_CAP_FIELDS, OpenAIAdapter
from app.adapters.vllm import VLLMAdapter
from app.gateway.models import InferRouteRequest

KEY = "sk-openai-test-key"


class Upstream:
    def __init__(self, *responses):
        self.responses = list(responses) or [_ok()]
        self.requests: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        reply = self.responses.pop(0) if len(self.responses) > 1 else self.responses[0]
        if isinstance(reply, Exception):
            raise reply
        return reply

    @property
    def body(self) -> dict:
        return json.loads(self.requests[-1].content)


def _ok(message=None, finish_reason="stop", usage=None, model="gpt-4o-mini"):
    return httpx.Response(200, json={
        "id": "chatcmpl-1", "model": model,
        "choices": [{"index": 0, "message": message or {"role": "assistant", "content": "hi"},
                     "finish_reason": finish_reason}],
        "usage": usage or {"prompt_tokens": 10, "completion_tokens": 5},
    })


def _adapter(upstream, cls=OpenAIAdapter, **kw):
    return cls(base_url="https://api.openai.test/v1", api_key=KEY,
               transport=httpx.MockTransport(upstream.handler), **kw)


def _req(**fields):
    body = {"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]}
    body.update(fields)
    return InferRouteRequest.model_validate(body)


@pytest.mark.asyncio
async def test_agent_fields_are_forwarded_unchanged():
    up = Upstream()
    schema = {"type": "object", "properties": {"a": {"type": "string"}}}
    tools = [{"type": "function", "function": {"name": "f", "description": "d", "parameters": schema}}]
    await _adapter(up, output_cap_field="max_completion_tokens").complete(_req(  # OpenAI's own setting (main.py)
        messages=[
            {"role": "user", "content": [{"type": "text", "text": "look"},
                                         {"type": "image_url", "image_url": {"url": "https://x.test/a.png"}}]},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{\"a\": \"b\"}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "done"},
        ],
        tools=tools, tool_choice={"type": "function", "function": {"name": "f"}}, parallel_tool_calls=False,
        response_format={"type": "json_schema", "json_schema": {"name": "out", "schema": schema, "strict": True}},
        reasoning_effort="low", max_completion_tokens=50, temperature=0.3, top_p=0.9, stop="END", seed=1,
        user="u1",
    ))
    body = up.body
    assert body["model"] == "gpt-4o"
    assert body["messages"][0]["content"][1] == {"type": "image_url", "image_url": {"url": "https://x.test/a.png"}}
    assert body["messages"][1] == {"role": "assistant", "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{\"a\": \"b\"}"}}]}
    assert body["messages"][2] == {"role": "tool", "tool_call_id": "c1", "content": "done"}
    assert body["tools"] == tools
    assert body["tool_choice"] == {"type": "function", "function": {"name": "f"}}
    assert body["response_format"]["json_schema"]["schema"] == schema  # the wire name, not schema_
    assert (body["parallel_tool_calls"], body["reasoning_effort"], body["max_completion_tokens"]) == (False, "low", 50)
    assert (body["temperature"], body["top_p"], body["stop"], body["seed"], body["user"]) == (0.3, 0.9, ["END"], 1, "u1")


@pytest.mark.asyncio
@pytest.mark.parametrize("sent", ["max_tokens", "max_completion_tokens"])
@pytest.mark.parametrize("field", ["max_tokens", "max_completion_tokens"])
async def test_the_output_cap_goes_out_under_the_one_name_the_provider_takes(sent, field):
    # OpenAI's reasoning models (o4-mini, ...) refuse max_tokens; vLLM, Ollama
    # and Groq read max_tokens. Whatever name the client used, one name goes out.
    up = Upstream()
    await _adapter(up, output_cap_field=field).complete(_req(model="o4-mini", **{sent: 64}))
    assert up.body[field] == 64
    assert [name for name in OUTPUT_CAP_FIELDS if name in up.body] == [field]


@pytest.mark.asyncio
async def test_a_stream_sends_the_output_cap_under_the_same_name():
    up = Upstream(httpx.Response(200, headers={"content-type": "text/event-stream"}, content=b"data: [DONE]\n\n"))
    adapter = _adapter(up, output_cap_field="max_completion_tokens")
    try:
        async for _ in adapter.stream(_req(model="o4-mini", max_tokens=64)):
            pass
    except ProviderError:
        pass  # the empty stream is not the point; the request body is
    assert up.body["max_completion_tokens"] == 64 and "max_tokens" not in up.body


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_a_request_without_a_cap_gets_the_adapters_default_and_one_with_a_cap_keeps_its_own(stream):
    # MON-10: the budget bound assumes an output cap; without one sent, a model
    # that can write more than that could cost more than its hold.
    async def send(adapter, request):
        if not stream:
            return await adapter.complete(request)
        try:
            async for _ in adapter.stream(request):
                pass
        except ProviderError:
            pass  # the empty stream is not the point; the request body is

    sse = httpx.Response(200, headers={"content-type": "text/event-stream"}, content=b"data: [DONE]\n\n")
    up = Upstream(sse if stream else _ok())
    adapter = _adapter(up, output_cap_field="max_completion_tokens", default_max_tokens=16384)
    await send(adapter, _req())
    assert up.body["max_completion_tokens"] == 16384 and "max_tokens" not in up.body
    await send(adapter, _req(max_tokens=64))
    assert up.body["max_completion_tokens"] == 64
    await send(_adapter(up), _req())  # no default: no cap, as before
    assert not [name for name in OUTPUT_CAP_FIELDS if name in up.body]


def test_an_unknown_output_cap_name_is_refused_at_startup():
    with pytest.raises(ValueError):
        OpenAIAdapter("https://api.openai.test/v1", "k", output_cap_field="max_output_tokens")


@pytest.mark.asyncio
async def test_gateway_fields_and_unset_fields_are_not_sent():
    up = Upstream()
    await _adapter(up).complete(_req(metadata={"run": "r"}, namespace="docs", store=True,
                                     service_tier="auto", prompt_cache_key="k"),  # "flex" is a 400 now (G8)
                                extra_headers={"x-tenant-id": "t_1", "traceparent": "00-a-b-01"})
    body = up.body
    assert set(body) == {"model", "messages"}  # nothing the caller did not set; no gateway fields
    assert "x-tenant-id" not in up.requests[-1].headers
    assert up.requests[-1].headers["traceparent"] == "00-a-b-01"


@pytest.mark.asyncio
@pytest.mark.parametrize("requested,sent", [("auto", "gpt-4o-mini"), ("default", "gpt-4o-mini"),
                                            ("gpt-4o", "gpt-4o"), ("llama-3.3-70b-versatile", "llama-3.3-70b-versatile")])
async def test_only_aliases_are_mapped(requested, sent):
    up = Upstream()
    await _adapter(up, model_mapping={"auto": "gpt-4o-mini", "default": "gpt-4o-mini"}).complete(_req(model=requested))
    assert up.body["model"] == sent


@pytest.mark.asyncio
async def test_reply_with_tool_calls_and_cached_tokens():
    up = Upstream(_ok(
        message={"role": "assistant", "content": None, "tool_calls": [
            {"index": 0, "id": "call_9", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
        finish_reason="tool_calls",
        usage={"prompt_tokens": 1200, "completion_tokens": 7, "prompt_tokens_details": {"cached_tokens": 1024}},
    ))
    resp = await _adapter(up).complete(_req())
    assert resp.content is None and resp.finish_reason == "tool_calls"
    assert [(c.id, c.function.name, c.function.arguments) for c in resp.tool_calls] == [("call_9", "f", "{}")]
    assert (resp.usage.input_tokens, resp.usage.cache_read_tokens) == (1200, 1024)


@pytest.mark.asyncio
async def test_exclusive_prompt_counts_are_made_inclusive():
    # Some OpenAI-compatible servers leave cached tokens out of prompt_tokens.
    up = Upstream(_ok(usage={"prompt_tokens": 100, "completion_tokens": 1,
                             "prompt_tokens_details": {"cached_tokens": 800, "cache_write_tokens": 50}}))
    resp = await _adapter(up).complete(_req())
    assert resp.usage.input_tokens == 950


@pytest.mark.asyncio
@pytest.mark.parametrize("raw,finish", [("length", "length"), ("content_filter", "content_filter"),
                                        ("eos", "stop"), (None, "stop")])
async def test_finish_reason(raw, finish):
    resp = await _adapter(Upstream(_ok(finish_reason=raw))).complete(_req())
    assert (resp.finish_reason, resp.stop_reason) == (finish, raw)


@pytest.mark.asyncio
@pytest.mark.parametrize("status,kind", [(400, FailureKind.CALLER), (404, FailureKind.CALLER),
                                         (422, FailureKind.CALLER), (429, FailureKind.RATE_LIMITED),
                                         (401, FailureKind.PROVIDER), (500, FailureKind.PROVIDER),
                                         (503, FailureKind.PROVIDER)])
async def test_http_errors_are_classified(status, kind):
    up = Upstream(httpx.Response(status, headers={"retry-after": "3"}, json={"error": {
        "message": f"failed with {KEY}", "type": "invalid_request_error", "param": "tools", "code": "bad"}}))
    with pytest.raises(ProviderError) as e:
        await _adapter(up).complete(_req())
    err = e.value
    assert (err.kind, err.status, err.param, err.code) == (kind, status, "tools", "bad")
    assert KEY not in err.message
    assert err.retry_after_s == 3


@pytest.mark.asyncio
async def test_connection_refused_is_unreachable_and_timeouts_are_504():
    with pytest.raises(ProviderUnreachable):
        await _adapter(Upstream(httpx.ConnectError("refused"))).complete(_req())
    with pytest.raises(ProviderError) as e:
        await _adapter(Upstream(httpx.ReadTimeout("slow"))).complete(_req())
    assert (e.value.kind, e.value.status) == (FailureKind.PROVIDER, 504)


@pytest.mark.asyncio
async def test_unreadable_reply_is_a_provider_failure():
    with pytest.raises(ProviderError) as e:
        await _adapter(Upstream(httpx.Response(200, content=b"<html>"))).complete(_req())
    assert e.value.kind == FailureKind.PROVIDER


@pytest.mark.asyncio
async def test_vllm_adapter_needs_no_key():
    up = Upstream()
    a = VLLMAdapter(base_url="http://vllm.test/v1", transport=httpx.MockTransport(up.handler))
    await a.complete(_req(model="email-classifier:latest"))
    assert "authorization" not in up.requests[-1].headers


@pytest.mark.asyncio
@pytest.mark.parametrize("failure,status", [
    (httpx.ReadTimeout("slow"), 504),  # the request went out; no reply in read_timeout
    (httpx.ReadError("connection reset"), 502),
    (httpx.RemoteProtocolError("Server disconnected without sending a response."), 502),
])
async def test_a_request_sent_and_never_answered_says_so_and_names_its_model(failure, status):
    with pytest.raises(ProviderError) as e:
        await _adapter(Upstream(failure)).complete(_req())
    assert (e.value.unanswered, e.value.status, e.value.model) == (True, status, "gpt-4o")


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [
    httpx.ConnectError("refused"), httpx.ConnectTimeout("no route"),
    httpx.WriteTimeout("stalled while sending"), httpx.PoolTimeout("no free connection"),
])
async def test_a_request_that_never_fully_went_out_is_not_unanswered(failure):
    # Nothing reached the model, so nothing was billed: failover stays free.
    with pytest.raises(ProviderError) as e:
        await _adapter(Upstream(failure)).complete(_req())
    assert e.value.unanswered is False
