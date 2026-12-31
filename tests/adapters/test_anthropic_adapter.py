"""Anthropic adapter on the official SDK: request translation, reply translation, errors.

Every test talks to tests/adapters/anthropic_fake.py through httpx2.MockTransport:
the real SDK runs, nothing leaves the process.
"""
import json

import httpx2
import pytest

from app.adapters.anthropic import (
    FALLBACK_BETA,
    SDK_API_VERSION,
    AnthropicAdapter,
    accepts_sampling,
)
from app.adapters.errors import FailureKind, ProviderError
from app.gateway.models import InferRouteMessage, InferRouteRequest
from tests.adapters.anthropic_fake import (
    FakeAnthropic,
    error_response,
    fallback,
    message,
    text,
    thinking,
    tool_use,
)

API_KEY = "sk-ant-test-key"


def _adapter(fake: FakeAnthropic, **kw) -> AnthropicAdapter:
    return AnthropicAdapter(base_url="https://api.anthropic.test/v1", api_key=API_KEY,
                            http_client=fake.http_client(), **kw)


def _req(model="claude-sonnet-5-5", content="2+2?", **fields) -> InferRouteRequest:
    return InferRouteRequest(model=model, messages=[InferRouteMessage(role="user", content=content)], **fields)


def _msgs(*messages: dict, model="claude-sonnet-5-5", **fields) -> InferRouteRequest:
    return InferRouteRequest.model_validate({"model": model, "messages": list(messages), **fields})


# ----------------------------------------------------------------------
# Model resolution and sampling
# ----------------------------------------------------------------------

@pytest.mark.parametrize("requested,expected", [
    ("auto", "claude-sonnet-5-5"),          # gateway alias -> configured model
    ("gpt-4o", "claude-sonnet-5-5"),        # another provider's name -> configured model
    ("claude-haiku-5-5", "claude-haiku-5-5"),  # explicit Claude name passes through
])
def test_resolve_model(requested, expected):
    assert _adapter(FakeAnthropic(), model="claude-sonnet-5-5").resolve_model(requested) == expected


def test_mapping_wins():
    a = _adapter(FakeAnthropic(), model="claude-sonnet-5-5", model_mapping={"auto": "claude-opus-5-5"})
    assert a.resolve_model("auto") == "claude-opus-5-5"


@pytest.mark.parametrize("model,ok", [
    ("claude-sonnet-5-5", False), ("claude-haiku-5-5", False), ("claude-opus-5-5", False),
    ("claude-opus-4-7", False), ("claude-sonnet-4-6", True), ("claude-haiku-4-5", True),
    ("claude-3-5-haiku-20241022", True),
])
def test_accepts_sampling_on_the_2023_api_version(model, ok):
    assert accepts_sampling(model, api_version="2023-06-01") is ok


@pytest.mark.parametrize("model", ["claude-sonnet-4-6", "claude-haiku-4-5", "claude-sonnet-5-5"])
def test_no_model_accepts_sampling_on_the_version_the_sdk_sends(model):
    # API version 2026-10-21 rejects temperature/top_p on every model, even at defaults.
    assert SDK_API_VERSION >= "2026-10-21"
    assert accepts_sampling(model) is False


@pytest.mark.asyncio
async def test_complete_sends_resolved_model_without_sampling_and_reports_the_drop():
    fake = FakeAnthropic(message(thinking("let me think"), text("Answer: 4")))
    a = _adapter(fake, model="claude-sonnet-5-5")
    resp = await a.complete(_req("auto", temperature=0.2, top_p=0.9))
    body = fake.last_body
    assert body["model"] == "claude-sonnet-5-5"
    assert "temperature" not in body and "top_p" not in body
    assert resp.dropped_params == ["temperature", "top_p"]
    assert resp.content == "Answer: 4"  # thinking never reaches content
    assert (resp.provider, resp.model) == ("anthropic", "claude-sonnet-5-5")
    await a.close()


@pytest.mark.asyncio
async def test_sdk_client_posts_to_v1_messages_with_no_retries():
    fake = FakeAnthropic(error_response(500, "api_error", "boom"))
    a = _adapter(fake)
    with pytest.raises(ProviderError):
        await a.complete(_req())
    # One attempt: retries belong to the gateway's failover chain, not the SDK.
    assert [(r.method, r.url.path) for r in fake.requests] == [("POST", "/v1/messages")]
    assert fake.requests[0].headers["anthropic-version"] == SDK_API_VERSION


@pytest.mark.asyncio
async def test_provider_id_is_reported():
    fake = FakeAnthropic(message(text("hi"), model="claude-haiku-5-5"))
    a = _adapter(fake, provider_id="anthropic-cheap", model="claude-haiku-5-5")
    resp = await a.complete(_req("auto"))
    assert resp.provider == "anthropic-cheap"


@pytest.mark.asyncio
async def test_health_check_lists_models_and_never_sends_a_message():
    fake = FakeAnthropic(httpx2.Response(200, json={"data": [], "has_more": False, "first_id": None,
                                                     "last_id": None}))
    a = _adapter(fake)
    assert await a.health_check() is True
    assert [(r.method, r.url.path) for r in fake.requests] == [("GET", "/v1/models")]


# ----------------------------------------------------------------------
# Request translation
# ----------------------------------------------------------------------

def test_leading_system_and_developer_messages_become_system():
    a = _adapter(FakeAnthropic())
    params, _ = a.build_params(_msgs(
        {"role": "system", "content": "Be brief."},
        {"role": "developer", "content": "Answer in English."},
        {"role": "user", "content": "hi"},
        {"role": "system", "content": "Now be formal."},
    ))
    # One block, with the gateway's default cache breakpoint after it (G5).
    assert params["system"] == [{"type": "text", "text": "Be brief.\n\nAnswer in English.",
                                 "cache_control": {"type": "ephemeral"}}]
    assert params["messages"] == [
        {"role": "user", "content": "hi"},
        {"role": "system", "content": "Now be formal."},  # a later one stays in place
    ]


def test_tool_turns_become_tool_use_and_one_user_message_of_results():
    a = _adapter(FakeAnthropic())
    params, _ = a.build_params(_msgs(
        {"role": "user", "content": "weather in Paris and Rome?"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "weather", "arguments": '{"city": "Paris"}'}},
            {"id": "call_2", "type": "function", "function": {"name": "weather", "arguments": '{"city": "Rome"}'}},
        ]},
        {"role": "tool", "tool_call_id": "call_1", "content": "18C"},
        {"role": "tool", "tool_call_id": "call_2", "content": [{"type": "text", "text": "21C"}]},
        {"role": "user", "content": "thanks"},
    ))
    assert params["messages"][1] == {"role": "assistant", "content": [
        {"type": "tool_use", "id": "call_1", "name": "weather", "input": {"city": "Paris"}},
        {"type": "tool_use", "id": "call_2", "name": "weather", "input": {"city": "Rome"}},
    ]}
    assert params["messages"][2] == {"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "call_1", "content": "18C"},
        {"type": "tool_result", "tool_use_id": "call_2", "content": "21C"},
    ]}
    assert params["messages"][3] == {"role": "user", "content": "thanks"}


def test_empty_tool_arguments_are_an_empty_object():
    a = _adapter(FakeAnthropic())
    params, _ = a.build_params(_msgs(
        {"role": "user", "content": "now?"},
        {"role": "assistant", "tool_calls": [
            {"id": "c", "type": "function", "function": {"name": "clock", "arguments": ""}}]},
        {"role": "tool", "tool_call_id": "c", "content": "noon"},
    ))
    assert params["messages"][1]["content"][0]["input"] == {}


@pytest.mark.parametrize("arguments", ["{not json", "[1, 2]"])
def test_bad_tool_arguments_are_a_400(arguments):
    a = _adapter(FakeAnthropic())
    with pytest.raises(ProviderError) as e:
        a.build_params(_msgs(
            {"role": "user", "content": "x"},
            {"role": "assistant", "tool_calls": [
                {"id": "c", "type": "function", "function": {"name": "f", "arguments": arguments}}]},
            {"role": "tool", "tool_call_id": "c", "content": "y"},
        ))
    assert (e.value.kind, e.value.status) == (FailureKind.UNSUPPORTED, 400)
    assert e.value.param == "messages[1].tool_calls[0].function.arguments"


TOOLS = [{"type": "function", "function": {
    "name": "weather", "description": "Current weather",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]


@pytest.mark.parametrize("fields,expected", [
    ({}, None),
    ({"tool_choice": "auto"}, {"type": "auto"}),
    ({"tool_choice": "none"}, {"type": "none"}),
    ({"tool_choice": "required"}, {"type": "any"}),
    ({"tool_choice": {"type": "function", "function": {"name": "weather"}}}, {"type": "tool", "name": "weather"}),
    ({"parallel_tool_calls": False}, {"type": "auto", "disable_parallel_tool_use": True}),
    ({"tool_choice": "required", "parallel_tool_calls": False}, {"type": "any", "disable_parallel_tool_use": True}),
])
def test_tools_and_tool_choice(fields, expected):
    # Claude Opus 5 accepts forced tool use; Sonnet 5.5 does not (next test).
    a = _adapter(FakeAnthropic())
    params, _ = a.build_params(_req(model="claude-opus-5", tools=TOOLS, **fields))
    # With no system prompt, the gateway's default cache breakpoint follows the last tool (G5).
    assert params["tools"] == [{"name": "weather", "description": "Current weather",
                                "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
                                "cache_control": {"type": "ephemeral"}}]
    assert params.get("tool_choice") == expected


@pytest.mark.parametrize("model", ["claude-sonnet-5-5", "claude-opus-5-5", "claude-fable-5-2", "claude-mythos-5-1"])
@pytest.mark.parametrize("choice", ["required", {"type": "function", "function": {"name": "weather"}}])
def test_forced_tool_choice_is_refused_before_the_call_on_models_that_reject_it(model, choice):
    # These models answer forced tool use with a 400. Refusing it here, as
    # UNSUPPORTED, costs no call and lets an auto request fail over to a
    # provider that can force the call; it is never rewritten to "auto".
    fake = FakeAnthropic()
    with pytest.raises(ProviderError) as e:
        _adapter(fake).build_params(_req(model=model, tools=TOOLS, tool_choice=choice))
    assert (e.value.kind, e.value.status, e.value.param) == (FailureKind.UNSUPPORTED, 400, "tool_choice")
    assert fake.requests == []


def test_structured_output_and_effort_go_to_output_config():
    schema = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"],
              "additionalProperties": False}
    a = _adapter(FakeAnthropic())
    params, _ = a.build_params(_req(
        response_format={"type": "json_schema", "json_schema": {"name": "answer", "schema": schema}},
        reasoning_effort="high",
    ))
    assert params["output_config"] == {"format": {"type": "json_schema", "schema": schema}, "effort": "high"}


@pytest.mark.parametrize("fields,param", [
    ({"response_format": {"type": "json_object"}}, "response_format"),
    ({"seed": 7}, "seed"),
    ({"presence_penalty": 0.5}, "presence_penalty"),
])
def test_fields_claude_cannot_honour_are_a_400(fields, param):
    a = _adapter(FakeAnthropic())
    with pytest.raises(ProviderError) as e:
        a.build_params(_req(**fields))
    assert (e.value.kind, e.value.status, e.value.param) == (FailureKind.UNSUPPORTED, 400, param)


def test_prompt_caching_is_on_by_default_and_can_be_turned_off():
    params, _ = _adapter(FakeAnthropic()).build_params(_req())
    assert params["cache_control"] == {"type": "ephemeral"}
    params, _ = _adapter(FakeAnthropic(), prompt_caching=False).build_params(_req())
    assert "cache_control" not in params


@pytest.mark.parametrize("model,offered", [
    ("claude-sonnet-5-5", True), ("claude-opus-5-5", True), ("claude-fable-5-2", True),
    ("claude-haiku-5-5", False),  # no server-side fallback: the parameter must not be sent
])
@pytest.mark.asyncio
async def test_refusal_fallbacks_where_the_model_offers_them(model, offered):
    fake = FakeAnthropic(message(text("ok"), model=model))
    await _adapter(fake).complete(_req(model))
    body, headers = fake.last_body, fake.requests[-1].headers
    assert ("fallbacks" in body) is offered
    assert (FALLBACK_BETA in headers.get("anthropic-beta", "")) is offered
    if offered:
        assert body["fallbacks"] == "default"


def test_refusal_fallbacks_can_be_turned_off():
    params, _ = _adapter(FakeAnthropic(), refusal_fallbacks=False).build_params(_req("claude-sonnet-5-5"))
    assert "fallbacks" not in params and "betas" not in params


def test_images_become_image_blocks():
    a = _adapter(FakeAnthropic())
    params, _ = a.build_params(_msgs({"role": "user", "content": [
        {"type": "text", "text": "what is this?"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}},
        {"type": "image_url", "image_url": {"url": "https://example.test/cat.jpg"}},
    ]}))
    assert params["messages"][0]["content"] == [
        {"type": "text", "text": "what is this?"},
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}},
        {"type": "image", "source": {"type": "url", "url": "https://example.test/cat.jpg"}},
    ]


def test_unsupported_image_type_is_a_400():
    a = _adapter(FakeAnthropic())
    with pytest.raises(ProviderError) as e:
        a.build_params(_msgs({"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/tiff;base64,AAAA"}}]}))
    assert e.value.status == 400 and e.value.param == "messages[0].content[0]"


@pytest.mark.asyncio
async def test_gateway_fields_and_headers_never_reach_anthropic():
    fake = FakeAnthropic()
    a = _adapter(fake)
    await a.complete(_req(user="end-user-7", metadata={"run": "r1"}, namespace="docs", max_tokens=64,
                          stop=["END"]),
                     extra_headers={"traceparent": "00-abc-def-01", "x-tenant-id": "t_secret",
                                    "x-config-id": "cfg"})
    body, headers = fake.last_body, fake.requests[-1].headers
    assert body["metadata"] == {"user_id": "end-user-7"}  # the OpenAI `user`, not InferRoute's metadata
    assert "namespace" not in body
    assert body["max_tokens"] == 64 and body["stop_sequences"] == ["END"]
    assert headers["traceparent"] == "00-abc-def-01"
    assert "x-tenant-id" not in headers and "x-config-id" not in headers


@pytest.mark.asyncio
async def test_default_max_tokens_and_max_completion_tokens():
    fake = FakeAnthropic()
    a = _adapter(fake, default_max_tokens=1234)
    await a.complete(_req())
    assert fake.last_body["max_tokens"] == 1234
    await a.complete(_req(max_completion_tokens=99))
    assert fake.last_body["max_tokens"] == 99


# ----------------------------------------------------------------------
# Reply translation
# ----------------------------------------------------------------------

@pytest.mark.asyncio
async def test_tool_use_reply_becomes_tool_calls():
    fake = FakeAnthropic(message(text("Let me check."), tool_use("toolu_1", "weather", {"city": "Paris"}),
                                 stop_reason="tool_use"))
    resp = await _adapter(fake).complete(_req(tools=TOOLS))
    assert resp.finish_reason == "tool_calls"
    assert resp.content == "Let me check."
    [call] = resp.tool_calls
    assert (call.id, call.type, call.function.name) == ("toolu_1", "function", "weather")
    assert json.loads(call.function.arguments) == {"city": "Paris"}


@pytest.mark.parametrize("stop_reason,finish", [
    ("end_turn", "stop"), ("stop_sequence", "stop"), ("max_tokens", "length"),
    ("model_context_window_exceeded", "length"), ("pause_turn", "length"), ("server_timeout", "length"),
    ("one_added_next_year", "length"),
])
@pytest.mark.asyncio
async def test_stop_reasons_map_to_finish_reasons(stop_reason, finish):
    fake = FakeAnthropic(message(text("x"), stop_reason=stop_reason))
    resp = await _adapter(fake).complete(_req())
    assert resp.finish_reason == finish
    assert resp.stop_reason == stop_reason  # the raw value is kept for x_routing
    # Cut off at the cap is what the caller asked for; a reason not known here may be a half answer (WIRE-N3).
    assert resp.unfinished == (stop_reason in ("pause_turn", "server_timeout", "one_added_next_year"))
    assert "unfinished" not in resp.model_dump()


@pytest.mark.asyncio
async def test_no_text_blocks_means_null_content():
    fake = FakeAnthropic(message(tool_use("t", "f", {}), stop_reason="tool_use"))
    resp = await _adapter(fake).complete(_req())
    assert resp.content is None


@pytest.mark.asyncio
async def test_refusal_is_content_filter_with_no_partial_output():
    fake = FakeAnthropic(message(
        text("Here is how to"), stop_reason="refusal",
        stop_details={"type": "refusal", "category": "cyber", "explanation": "Declined for safety."}))
    resp = await _adapter(fake).complete(_req())
    assert resp.finish_reason == "content_filter"
    assert resp.content is None and resp.tool_calls is None
    assert (resp.refusal, resp.refusal_category) == ("Declined for safety.", "cyber")


@pytest.mark.asyncio
async def test_usage_is_inclusive_of_cache_reads_and_writes():
    fake = FakeAnthropic(message(text("x"), usage={
        "input_tokens": 100, "output_tokens": 20,
        "cache_read_input_tokens": 900, "cache_creation_input_tokens": 50}))
    resp = await _adapter(fake).complete(_req())
    assert resp.usage.input_tokens == 1050
    assert (resp.usage.cache_read_tokens, resp.usage.cache_write_tokens) == (900, 50)
    assert resp.usage.output_tokens == 20


@pytest.mark.asyncio
async def test_a_fallback_reply_reports_the_model_that_answered_and_bills_each_attempt():
    fake = FakeAnthropic(message(
        text("Part one. "),
        tool_use("toolu_declined", "run", {"cmd": "x"}),
        fallback("claude-opus-5-5", "claude-opus-5"),
        text("Part two."),
        tool_use("toolu_kept", "run", {"cmd": "y"}),
        model="claude-opus-5-5", stop_reason="tool_use",
        usage={"input_tokens": 300, "output_tokens": 40, "iterations": [
            {"type": "message", "input_tokens": 200, "output_tokens": 10,
             "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0},
            {"type": "fallback_message", "model": "claude-opus-5", "input_tokens": 300, "output_tokens": 40,
             "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0},
        ]},
    ))
    resp = await _adapter(fake).complete(_req("claude-opus-5-5"))
    assert resp.model == "claude-opus-5"  # the model that actually answered
    assert resp.fallback_from == "claude-opus-5-5"
    assert resp.content == "Part one. Part two."
    assert [c.id for c in resp.tool_calls] == ["toolu_kept"]  # the declined model's call never runs
    assert [(u.model, u.input_tokens, u.output_tokens) for u in resp.billed_usage] == [
        ("claude-opus-5-5", 200, 10), ("claude-opus-5", 300, 40)]
    assert (resp.usage.input_tokens, resp.usage.output_tokens) == (500, 50)


# ----------------------------------------------------------------------
# Errors
# ----------------------------------------------------------------------

@pytest.mark.parametrize("reply,kind,status", [
    (error_response(400, "invalid_request_error", "messages: bad"), FailureKind.CALLER, 400),
    (error_response(404, "not_found_error", "model: claude-nope"), FailureKind.CALLER, 404),
    (error_response(413, "request_too_large", "too big"), FailureKind.CALLER, 413),
    (error_response(429, "rate_limit_error", "slow down", headers={"retry-after": "7"}),
     FailureKind.RATE_LIMITED, 429),
    (error_response(429, "rate_limit_error", "cap", error_code="enforced_spend_limit_reached"),
     FailureKind.PROVIDER, 429),
    (error_response(401, "authentication_error", "bad key"), FailureKind.PROVIDER, 401),
    (error_response(529, "overloaded_error", "Overloaded"), FailureKind.PROVIDER, 529),
    (httpx2.ConnectError("refused"), FailureKind.PROVIDER, 502),
    (httpx2.ReadTimeout("slow"), FailureKind.PROVIDER, 504),
])
@pytest.mark.asyncio
async def test_upstream_failures_are_classified(reply, kind, status):
    a = _adapter(FakeAnthropic(reply))
    with pytest.raises(ProviderError) as e:
        await a.complete(_req())
    assert (e.value.kind, e.value.status, e.value.provider_id) == (kind, status, "anthropic")


@pytest.mark.parametrize("failure,status", [
    (httpx2.ReadTimeout("slow"), 504),  # the request went out; no reply in read_timeout
    (httpx2.RemoteProtocolError("Server disconnected without sending a response."), 502),
])
@pytest.mark.asyncio
async def test_a_request_sent_and_never_answered_says_so_and_names_its_model(failure, status):
    with pytest.raises(ProviderError) as e:
        await _adapter(FakeAnthropic(failure)).complete(_req(model="claude-haiku-5-5"))
    assert (e.value.unanswered, e.value.status, e.value.model) == (True, status, "claude-haiku-5-5")


@pytest.mark.parametrize("failure", [httpx2.ConnectError("refused"), httpx2.WriteTimeout("stalled")])
@pytest.mark.asyncio
async def test_a_request_that_never_fully_went_out_is_not_unanswered(failure):
    with pytest.raises(ProviderError) as e:
        await _adapter(FakeAnthropic(failure)).complete(_req())
    assert e.value.unanswered is False


@pytest.mark.asyncio
async def test_rate_limit_carries_retry_after_seconds():
    a = _adapter(FakeAnthropic(error_response(429, "rate_limit_error", "slow", headers={"retry-after": "7"})))
    with pytest.raises(ProviderError) as e:
        await a.complete(_req())
    assert e.value.retry_after_s == 7


@pytest.mark.asyncio
async def test_the_api_key_never_appears_in_an_error():
    a = _adapter(FakeAnthropic(error_response(400, "invalid_request_error", f"bad header {API_KEY}")))
    with pytest.raises(ProviderError) as e:
        await a.complete(_req())
    assert API_KEY not in e.value.message and API_KEY not in str(e.value)


@pytest.mark.asyncio
async def test_stream_yields_translated_events_never_raw_messages_api_events():
    # Changed on purpose: stream_complete() relayed the Messages API events
    # raw; stream() yields provider-neutral events the gateway formats as
    # OpenAI chunks (tests/adapters/test_anthropic_stream.py has the rest).
    fake = FakeAnthropic(message(text("hi")))
    events = [event async for event in _adapter(fake).stream(_req())]
    assert [type(e).__name__ for e in events] == ["StreamStart", "TextDelta", "StreamEnd"]
    assert events[-1].reply.content == "hi"
    assert fake.last_body["stream"] is True


@pytest.mark.asyncio
async def test_stream_errors_are_provider_errors():
    fake = FakeAnthropic(error_response(429, "rate_limit_error", "slow", headers={"retry-after": "2"}))
    with pytest.raises(ProviderError) as e:
        [event async for event in _adapter(fake).stream(_req())]
    assert (e.value.kind, e.value.retry_after_s) == (FailureKind.RATE_LIMITED, 2)


# ----------------------------------------------------------------------
# Replies that must not be handed on as they are
# ----------------------------------------------------------------------

STRICT_TOOL = {"type": "function", "function": {
    "name": "delete_file", "strict": True,
    "parameters": {"type": "object", "properties": {"path": {"type": "string", "minLength": 2}},
                   "required": ["path"], "additionalProperties": False}}}


@pytest.mark.asyncio
async def test_schema_enforcement_failed_is_an_unusable_reply_never_runnable_tool_calls():
    # The API: "Discard the response, and don't run its tool calls."
    fake = FakeAnthropic(message(tool_use("toolu_1", "delete_file", {"path": 42}),
                                 stop_reason="schema_enforcement_failed"))
    with pytest.raises(ProviderError) as e:
        await _adapter(fake).complete(_req(tools=[STRICT_TOOL]))
    assert (e.value.kind, e.value.status, e.value.code) == (FailureKind.PROVIDER, 502, "schema_enforcement_failed")
    assert e.value.provider_answered  # the provider is up: its breaker is left alone


@pytest.mark.asyncio
async def test_a_discarded_reply_still_carries_what_the_provider_billed_for_it():
    # Discarded, but billed: the request pays its usage, and no error path can hand out its content.
    fake = FakeAnthropic(message(tool_use("toolu_1", "delete_file", {"path": 42}), stop_reason="schema_enforcement_failed",
                                 usage={"input_tokens": 2000, "output_tokens": 900, "cache_read_input_tokens": 500}))
    with pytest.raises(ProviderError) as e:
        await _adapter(fake).complete(_req(tools=[STRICT_TOOL]))
    billed = e.value.billed
    assert e.value.billable and (billed.provider, billed.model) == ("anthropic", "claude-sonnet-5-5")
    assert (billed.usage.input_tokens, billed.usage.output_tokens, billed.usage.cache_read_tokens) == (2500, 900, 500)
    assert (billed.content, billed.tool_calls) == (None, None)


@pytest.mark.asyncio
@pytest.mark.parametrize("stop_reason", ["max_tokens", "model_context_window_exceeded", "server_timeout"])
async def test_a_tool_call_the_reply_was_cut_off_in_is_dropped(stop_reason):
    # The SDK's tolerant parse turns the cut-off input into valid JSON, so the
    # arguments cannot show the cut; the last block is the one the limit hit.
    fake = FakeAnthropic(message(tool_use("toolu_1", "read", {"path": "/a"}),
                                 tool_use("toolu_2", "delete_file", {"path": "/var/data/q4-fin"}),
                                 stop_reason=stop_reason))
    reply = await _adapter(fake).complete(_req(tools=TOOLS))
    assert reply.finish_reason == "length"
    assert [c.id for c in reply.tool_calls] == ["toolu_1"]  # closed before the cut: whole


@pytest.mark.asyncio
async def test_a_reply_cut_off_inside_its_only_tool_call_has_none():
    fake = FakeAnthropic(message(text("Deleting it."), tool_use("toolu_1", "delete_file", {"path": "/var"}),
                                 stop_reason="max_tokens"))
    reply = await _adapter(fake).complete(_req(tools=TOOLS))
    assert (reply.finish_reason, reply.tool_calls, reply.content) == ("length", None, "Deleting it.")


SCHEMA_WITH_CONSTRAINTS = {
    "type": "object",
    "properties": {"title": {"type": "string", "minLength": 3},
                   "score": {"type": "integer", "minimum": 0, "maximum": 10},
                   "tags": {"type": "object", "properties": {"k": {"type": "string"}}}},
    "required": ["title", "score"],
}


def _json_schema_request(strict):
    spec = {"name": "review", "schema": SCHEMA_WITH_CONSTRAINTS}
    if strict is not None:
        spec["strict"] = strict
    return _req(response_format={"type": "json_schema", "json_schema": spec})


@pytest.mark.parametrize("strict", [None, False, True])
def test_a_json_schema_is_rewritten_into_what_claude_enforces(strict):
    # Claude refuses objects without additionalProperties false and keywords
    # such as minLength; the SDK's transform_schema moves them into descriptions.
    params, _ = _adapter(FakeAnthropic()).build_params(_json_schema_request(strict))
    sent = params["output_config"]["format"]["schema"]
    assert sent["additionalProperties"] is False
    assert sent["properties"]["tags"]["additionalProperties"] is False
    assert "minLength" not in sent["properties"]["title"] and "minLength: 3" in sent["properties"]["title"]["description"]
    assert "minimum" not in sent["properties"]["score"]
    assert SCHEMA_WITH_CONSTRAINTS["properties"]["title"] == {"type": "string", "minLength": 3}  # caller's copy untouched


def test_a_strict_tool_schema_is_rewritten_and_a_loose_one_is_sent_as_written():
    loose = {"type": "function", "function": {"name": "f", "parameters": SCHEMA_WITH_CONSTRAINTS}}
    params, _ = _adapter(FakeAnthropic()).build_params(_req(model="claude-opus-5", tools=[STRICT_TOOL, loose]))
    strict_schema, loose_schema = (tool["input_schema"] for tool in params["tools"])
    assert "minLength" not in strict_schema["properties"]["path"]
    assert loose_schema == SCHEMA_WITH_CONSTRAINTS


def test_a_schema_claude_cannot_express_is_unsupported():
    request = _req(response_format={"type": "json_schema", "json_schema": {"name": "x", "schema": {
        "properties": {"a": {"type": "string"}}}}})  # no type: transform_schema cannot read it
    with pytest.raises(ProviderError) as e:
        _adapter(FakeAnthropic()).build_params(request)
    assert (e.value.kind, e.value.param) == (FailureKind.UNSUPPORTED, "response_format.json_schema.schema")


@pytest.mark.asyncio
async def test_a_reply_breaking_a_strict_schema_is_refused():
    # The grammar enforced only the rewritten schema; minimum 0 was a hint.
    fake = FakeAnthropic(message(text('{"title": "Good", "score": -4}')))
    with pytest.raises(ProviderError) as e:
        await _adapter(fake).complete(_json_schema_request(True))
    assert (e.value.status, e.value.code) == (502, "schema_validation_failed")
    assert "properties/score/minimum" in e.value.message
    assert e.value.billed.usage.output_tokens == 30 and e.value.billed.content is None


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["response_format", "tool"])
async def test_the_error_for_a_broken_strict_schema_names_the_rule_never_the_answer(kind):
    # jsonschema's own message quotes the value: the discarded answer would come back in the error, free.
    answer = "Canberra, chosen as a compromise between Sydney and Melbourne"
    schema = {"type": "object", "properties": {"answer": {"type": "string", "maxLength": 10}},
              "required": ["answer"], "additionalProperties": False}
    if kind == "tool":
        tool = {"type": "function", "function": {"name": "reply", "strict": True, "parameters": schema}}
        fake = FakeAnthropic(message(tool_use("toolu_1", "reply", {"answer": answer}), stop_reason="tool_use"))
        request = _req(model="claude-opus-5", tools=[tool])
    else:
        fake = FakeAnthropic(message(text(json.dumps({"answer": answer}))))
        request = _req(response_format={"type": "json_schema", "json_schema": {
            "name": "r", "strict": True, "schema": schema}})
    with pytest.raises(ProviderError) as e:
        await _adapter(fake).complete(request)
    assert "properties/answer/maxLength" in e.value.message
    assert "Canberra" not in e.value.message and "Canberra" not in str(e.value)


@pytest.mark.asyncio
async def test_a_tool_call_breaking_its_strict_schema_is_refused():
    fake = FakeAnthropic(message(tool_use("toolu_1", "delete_file", {"path": "/"}), stop_reason="tool_use"))
    with pytest.raises(ProviderError) as e:
        await _adapter(fake).complete(_req(model="claude-opus-5", tools=[STRICT_TOOL]))
    assert e.value.code == "schema_validation_failed"


@pytest.mark.asyncio
@pytest.mark.parametrize("strict", [None, False])
async def test_a_loose_schema_is_guidance_and_its_reply_is_handed_on(strict):
    fake = FakeAnthropic(message(text('{"title": "Good", "score": -4}')))
    reply = await _adapter(fake).complete(_json_schema_request(strict))
    assert reply.content == '{"title": "Good", "score": -4}'


@pytest.mark.asyncio
async def test_a_strict_reply_that_matches_is_handed_on():
    fake = FakeAnthropic(message(text('{"title": "Good", "score": 7}')))
    reply = await _adapter(fake).complete(_json_schema_request(True))
    assert reply.finish_reason == "stop"


@pytest.mark.asyncio
async def test_the_region_a_call_ran_in_is_reported_with_its_usage():
    fake = FakeAnthropic(message(text("ok"), usage={"input_tokens": 10, "output_tokens": 3, "inference_geo": "us"}))
    reply = await _adapter(fake).complete(_req())
    assert reply.usage.inference_geo == "us"


# ----------------------------------------------------------------------
# Conversation shapes Claude refuses
# ----------------------------------------------------------------------

REMINDER = "<system-reminder>\n{}\n</system-reminder>"


def test_a_system_message_after_a_user_turn_and_before_the_reply_stays_a_system_message():
    params, _ = _adapter(FakeAnthropic()).build_params(_msgs(
        {"role": "user", "content": "hi"},
        {"role": "system", "content": "Be terse."},
        model="claude-sonnet-5-5"))
    assert params["messages"] == [{"role": "user", "content": "hi"}, {"role": "system", "content": "Be terse."}]


def test_a_system_message_claude_cannot_place_becomes_a_reminder_in_the_user_turn():
    # Between an assistant turn and a user turn a system message is a 400
    # ("must follow a user message"): its text joins the next user turn.
    params, _ = _adapter(FakeAnthropic()).build_params(_msgs(
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
        {"role": "system", "content": "Be terse."},
        {"role": "user", "content": "and now?"},
        model="claude-sonnet-5-5"))
    assert [m["role"] for m in params["messages"]] == ["user", "assistant", "user"]
    assert params["messages"][2]["content"] == [{"type": "text", "text": REMINDER.format("Be terse.")},
                                                {"type": "text", "text": "and now?"}]


def test_a_model_without_mid_conversation_system_messages_gets_a_reminder():
    params, _ = _adapter(FakeAnthropic()).build_params(_msgs(
        {"role": "user", "content": "hi"},
        {"role": "system", "content": "Be terse."},
        model="claude-sonnet-5"))
    assert params["messages"] == [{"role": "user", "content": [
        {"type": "text", "text": "hi"}, {"type": "text", "text": REMINDER.format("Be terse.")}]}]


def test_a_system_message_inside_a_tool_round_keeps_the_results_in_one_user_turn():
    params, _ = _adapter(FakeAnthropic()).build_params(_msgs(
        {"role": "user", "content": "both?"},
        {"role": "assistant", "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "f", "arguments": "{}"}},
            {"id": "b", "type": "function", "function": {"name": "g", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "a", "content": "1"},
        {"role": "system", "content": "Hurry."},
        {"role": "tool", "tool_call_id": "b", "content": "2"},
        model="claude-sonnet-5"))
    assert [m["role"] for m in params["messages"]] == ["user", "assistant", "user"]
    results = params["messages"][2]["content"]
    assert [b["type"] for b in results] == ["tool_result", "tool_result", "text"]  # tool results first
    assert results[2]["text"] == REMINDER.format("Hurry.")


def test_a_reminder_before_tool_results_goes_after_them():
    params, _ = _adapter(FakeAnthropic()).build_params(_msgs(
        {"role": "user", "content": "go"},
        {"role": "assistant", "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "f", "arguments": "{}"}}]},
        {"role": "system", "content": "Hurry."},
        {"role": "tool", "tool_call_id": "a", "content": "1"},
        model="claude-opus-5"))
    assert [b["type"] for b in params["messages"][2]["content"]] == ["tool_result", "text"]


@pytest.mark.parametrize("messages,param", [
    ([{"role": "assistant", "content": "Hello!"}, {"role": "user", "content": "hi"}], "messages"),
    ([{"role": "system", "content": "You are terse."}], "messages"),
    ([{"role": "user", "content": "hi"}, {"role": "assistant", "content": "{"}], "messages"),
    ([{"role": "user", "content": [{"type": "text", "text": ""}]}], "messages[0].content"),
    ([{"role": "user", "content": "  "}], "messages[0].content"),
])
def test_shapes_claude_refuses_are_unsupported_before_the_call(messages, param):
    with pytest.raises(ProviderError) as e:
        _adapter(FakeAnthropic()).build_params(_msgs(*messages, model="claude-sonnet-5-5"))
    assert (e.value.kind, e.value.status, e.value.param) == (FailureKind.UNSUPPORTED, 400, param)


def test_an_older_model_still_takes_a_trailing_assistant_message_as_a_prefill():
    params, _ = _adapter(FakeAnthropic()).build_params(_msgs(
        {"role": "user", "content": "hi"}, {"role": "assistant", "content": "{"}, model="claude-haiku-4-5"))
    assert params["messages"][-1] == {"role": "assistant", "content": [{"type": "text", "text": "{"}]}
