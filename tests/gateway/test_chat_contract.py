"""The agent contract on POST /v1/chat/completions, through the real route.

What a meshloop agent relies on: OpenAI request and reply shapes (tool turns
included), honest status codes (a caller's mistake is never a 502), Retry-After
in seconds, the model that actually answered, and a cost that is either true
or null. Fake adapters stand in for providers; nothing leaves the process.
"""
import time

import fakeredis
import httpx
import pytest

from app.adapters.errors import FailureKind, ProviderError
from app.gateway import routes
from app.gateway.models import FunctionCall, InferRouteResponse, InferRouteUsage, ToolCall
from app.main import app
from app.ratelimit.quota import QuotaEnforcer, QuotaHold, QuotaPeriod, QuotaResult
from app.resilience.circuit_breaker import CircuitBreaker
from app.routing.provider_registry import ProviderRegistry
from app.routing.routing_service import RoutingService

SECRET = "sk-live-provider-key"


def reply(content="ok", model="claude-sonnet-5-5", provider="anthropic", **fields):
    fields.setdefault("usage", InferRouteUsage(input_tokens=10, output_tokens=5))
    return InferRouteResponse(content=content, model=model, provider=provider, **fields)


class FakeAdapter:
    def __init__(self, *replies):
        self.replies = list(replies) or [reply()]
        self.requests = []

    async def complete(self, request, extra_headers=None):
        self.requests.append(request)
        item = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(item, Exception):
            raise item
        return item

    async def close(self):
        pass


def install(providers: dict, *, quota=None, ab_router=None, classify=None):
    """providers: id -> (default_model, patterns, adapter)."""
    registry = ProviderRegistry(strategy_name="round_robin")
    for pid, (default, patterns, adapter) in providers.items():
        registry.register(pid, adapter, base_url="", default_model=default, model_patterns=patterns)
    if classify is not None:
        registry.strategy_instance.classify_complexity = classify
    service = RoutingService(registry)
    for pid in providers:
        service.register_circuit_breaker(pid, CircuitBreaker(pid, failure_threshold=5, cooldown_seconds=30))
    for attr in ("rate_limiter", "shadow_traffic", "tracing_ctx", "db", "cache_pipeline", "rag_service"):
        setattr(app.state, attr, None)
    app.state.quota_enforcer = quota
    app.state.ab_router = ab_router
    app.state.registry = registry
    app.state.routing_service = service
    return service


async def post(body: dict, headers: dict | None = None) -> httpx.Response:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        return await client.post("/v1/chat/completions", json=body, headers=headers or {})


def chat(model="claude-sonnet-5-5", **fields) -> dict:
    return {"model": model, "messages": [{"role": "user", "content": "hi"}], **fields}


@pytest.fixture
def usage_rows(monkeypatch):
    rows = []

    async def fake_log_usage(tenant_id, provider, model, input_tokens, output_tokens, **kwargs):
        rows.append({"provider": provider, "model": model, "input": input_tokens, "output": output_tokens, **kwargs})

    monkeypatch.setattr(routes, "_log_usage", fake_log_usage)
    return rows


CLAUDE = ("claude-sonnet-5-5", ("claude-*",))


# ----------------------------------------------------------------------
# Request validation: a clear 400, never a silent drop
# ----------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("body,param,code", [
    (chat(frobnicate=1), "frobnicate", "unsupported_parameter"),
    (chat(n=2), "n", "unsupported_value"),
    (chat(logprobs=True), "logprobs", "unsupported_value"),
    (chat(tool_choice="required"), "tool_choice", "invalid_value"),
    (chat(max_tokens=10, max_completion_tokens=20), "max_completion_tokens", "invalid_value"),
    ({"model": "m", "messages": []}, "messages", "missing_required_parameter"),
    ({"model": "m", "messages": [{"role": "user", "content": "a"}, {"role": "tool", "content": "b"}]},
     "messages[1].tool_call_id", "missing_required_parameter"),
    ({"model": "m", "messages": [{"role": "user", "content": [{"type": "input_audio", "input_audio": {}}]}]},
     None, "invalid_value"),
])
async def test_invalid_requests_are_openai_style_400s(body, param, code):
    adapter = FakeAdapter()
    install({"anthropic": (*CLAUDE, adapter)})
    r = await post(body)
    assert r.status_code == 400, r.text
    error = r.json()["error"]
    assert set(error) >= {"message", "type", "param", "code"}
    assert error["type"] == "invalid_request_error" and error["code"] == code
    if param:
        assert error["param"] == param
    assert r.json()["detail"] == error["message"]
    assert not adapter.requests


@pytest.mark.asyncio
@pytest.mark.parametrize("body,code", [
    (b"{nope", "invalid_json"),
    # json.loads refuses each with a ValueError or a RecursionError, which were a 500
    (b'{"model":"m","messages":[],"max_tokens":' + b"9" * 5000 + b"}", "invalid_json"),
    # refused before it is parsed (app/gateway/body.py)
    (b'{"model":"m","messages":[],"x":' + b"[" * 50_000 + b"]" * 50_000 + b"}", "json_too_deep"),
], ids=["not-json", "integer-past-4300-digits", "nested-past-the-parser"])
async def test_body_that_cannot_be_parsed_is_a_400(body, code):
    install({"anthropic": (*CLAUDE, FakeAdapter())})
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r = await client.post("/v1/chat/completions", content=body, headers={"content-type": "application/json"})
    assert r.status_code == 400 and r.json()["error"]["code"] == code


@pytest.mark.asyncio
@pytest.mark.parametrize("body,param", [
    (b'{"model":"claude-sonnet-5-5","messages":[{"role":"user","content":"hi \\ud800"}]}', "messages[0].content"),
    # json.loads reads a surrogate's own UTF-8 bytes too (surrogatepass)
    (b'{"model":"claude-sonnet-5-5","messages":[{"role":"user","content":"hi \xed\xa0\x80"}]}',
     "messages[0].content"),
    (b'{"model":"claude-sonnet-5-5","messages":[{"role":"user","content":"hi"}],"user":"u\\udfff"}', "user"),
    (b'{"model":"claude-sonnet-5-5","messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function",'
     b'"function":{"name":"f","parameters":{"type":"object","properties":{"p\\ud800":{"type":"string"}}}}}]}',
     "tools[0].function.parameters.properties"),
    (b'{"model":"claude-sonnet-5-5","messages":[{"role":"user","content":"hi"}],"x\\ud800":1}', None),
], ids=["content", "content-utf8-bytes", "user", "tool-schema-key", "field-name"])
async def test_a_lone_surrogate_anywhere_in_a_chat_body_is_a_400_not_a_500(body, param):
    # Valid JSON and no text. In a message it failed the budget's size check,
    # a 500 meshloop retries twice before ending the run (SKM-2); elsewhere it
    # reached the provider's body or the 400's own message, which fail the same way.
    adapter = FakeAdapter()
    install({"anthropic": (*CLAUDE, adapter)})
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r = await client.post("/v1/chat/completions", content=body, headers={"content-type": "application/json"})
    assert r.status_code == 400, r.text
    assert (r.json()["error"]["code"], r.json()["error"]["param"]) == ("invalid_value", param)
    assert "lone surrogate" in r.json()["error"]["message"]
    assert not adapter.requests


# ----------------------------------------------------------------------
# The reply
# ----------------------------------------------------------------------

@pytest.mark.asyncio
async def test_tool_call_reply_in_openai_shape_with_inclusive_usage_and_cost(usage_rows):
    adapter = FakeAdapter(reply(
        content=None, finish_reason="tool_calls", stop_reason="tool_use",
        tool_calls=[ToolCall(id="toolu_1", function=FunctionCall(name="weather", arguments='{"city":"Paris"}'))],
        usage=InferRouteUsage(input_tokens=1_000_000, output_tokens=100_000,
                              cache_read_tokens=800_000, cache_write_tokens=100_000),
    ))
    install({"anthropic": (*CLAUDE, adapter)})
    r = await post(chat(tools=[{"type": "function", "function": {"name": "weather", "parameters": {}}}]))
    assert r.status_code == 200, r.text
    body = r.json()
    choice = body["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"] == {"role": "assistant", "content": None, "tool_calls": [
        {"id": "toolu_1", "type": "function", "function": {"name": "weather", "arguments": '{"city":"Paris"}'}}]}
    assert body["usage"] == {"prompt_tokens": 1_000_000, "completion_tokens": 100_000, "total_tokens": 1_100_000,
                             "prompt_tokens_details": {"cached_tokens": 800_000, "cache_write_tokens": 100_000}}
    # Sonnet 5.5: 100K uncached x $2 + 800K reads x $0.10 + 100K writes x $2.50 + 100K out x $10
    assert body["cost_usd"] == pytest.approx(0.2 + 0.08 + 0.25 + 1.0)
    routing = body["x_routing"]
    assert (routing["model"], routing["provider"], routing["cost_status"], routing["stop_reason"]) == (
        "claude-sonnet-5-5", "anthropic", "priced", "tool_use")
    assert usage_rows[0]["cost_usd"] == pytest.approx(body["cost_usd"])


@pytest.mark.asyncio
async def test_an_unknown_price_is_null_never_a_guess(usage_rows):
    install({"vendor": ("mystery-1", ("mystery-*",), FakeAdapter(reply(model="mystery-1", provider="vendor")))})
    body = (await post(chat("mystery-1"))).json()
    assert body["cost_usd"] is None and body["x_routing"]["cost_status"] == "unknown"
    assert usage_rows[0]["cost_usd"] is None  # still logged: the call happened


@pytest.mark.asyncio
async def test_created_is_the_time_of_the_reply(monkeypatch):
    install({"anthropic": (*CLAUDE, FakeAdapter())})
    monkeypatch.setattr(time, "time", lambda: 2_000_000_000.0)
    body = (await post(chat())).json()
    assert body["created"] == 2_000_000_000


@pytest.mark.asyncio
async def test_metadata_and_namespace_stay_in_the_gateway():
    adapter = FakeAdapter()
    install({"anthropic": (*CLAUDE, adapter)})
    r = await post(chat(metadata={"run_id": "r-1"}, user="u-1"))
    assert r.status_code == 200
    # Adapters build upstream payloads from an allow-list; the request they
    # receive still carries metadata for the gateway's own use.
    assert adapter.requests[0].metadata == {"run_id": "r-1"}


# ----------------------------------------------------------------------
# Status codes
# ----------------------------------------------------------------------

@pytest.mark.asyncio
async def test_upstream_400_comes_back_as_400_without_failover():
    first = FakeAdapter(ProviderError("anthropic", FailureKind.CALLER, 400, "tool_choice any is not supported",
                                      error_type="invalid_request_error"))
    second = FakeAdapter()
    install({"anthropic": (*CLAUDE, first), "anthropic-2": ("claude-haiku-5-5", ("claude-*",), second)})
    r = await post(chat())
    assert r.status_code == 400
    assert r.json()["error"]["message"] == "tool_choice any is not supported"
    assert r.json()["error"]["provider"] == "anthropic"
    assert not second.requests


@pytest.mark.asyncio
async def test_every_provider_rate_limited_is_429_with_retry_after_seconds():
    limited = lambda pid, s: ProviderError(pid, FailureKind.RATE_LIMITED, 429, "slow down", retry_after_s=s)
    install({"anthropic": (*CLAUDE, FakeAdapter(limited("anthropic", 10))),
             "anthropic-2": ("claude-haiku-5-5", ("claude-*",), FakeAdapter(limited("anthropic-2", 2.5)))})
    r = await post(chat())
    assert r.status_code == 429
    assert r.headers["retry-after"] == "3"  # the soonest, rounded up, in seconds
    assert r.json()["error"]["code"] == "rate_limit_exceeded"


@pytest.mark.asyncio
async def test_rate_limit_then_success_fails_over():
    limited = ProviderError("anthropic", FailureKind.RATE_LIMITED, 429, "slow down")
    install({"anthropic": (*CLAUDE, FakeAdapter(limited)),
             "anthropic-2": ("claude-haiku-5-5", ("claude-*",), FakeAdapter(reply(provider="anthropic-2")))})
    r = await post(chat())
    assert r.status_code == 200 and r.json()["x_routing"]["provider"] == "anthropic-2"


@pytest.mark.asyncio
async def test_all_providers_down_is_502_with_the_last_reason_and_no_key():
    # A 500: a provider's 503 (like Claude's 529) is an overload now, a 503 with Retry-After (G7).
    down = ProviderError("anthropic", FailureKind.PROVIDER, 500, f"upstream said {SECRET}")
    install({"anthropic": (*CLAUDE, FakeAdapter(down))})
    from app.core.config import settings
    original = settings.anthropic_api_key
    settings.anthropic_api_key = SECRET
    try:
        r = await post(chat())
    finally:
        settings.anthropic_api_key = original
    assert r.status_code == 502
    assert "500" in r.json()["error"]["message"]
    assert SECRET not in r.text


@pytest.mark.asyncio
async def test_no_provider_whose_breaker_lets_a_call_through_is_503():
    service = install({"anthropic": (*CLAUDE, FakeAdapter())})
    breaker = CircuitBreaker("anthropic", failure_threshold=1)
    service.register_circuit_breaker("anthropic", breaker)
    await breaker.record_failure()
    r = await post(chat())
    assert r.status_code == 503 and r.json()["error"]["code"] == "no_provider_available"


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_a_model_nobody_serves_is_404_model_not_found(stream):
    install({"anthropic": (*CLAUDE, FakeAdapter())})
    r = await post(chat("gpt-9-imaginary", stream=stream))
    assert r.status_code == 404
    assert r.json()["error"] == {"message": r.json()["error"]["message"], "type": "invalid_request_error",
                                 "param": "model", "code": "model_not_found"}


# ----------------------------------------------------------------------
# Pinning vs. auto
# ----------------------------------------------------------------------

class AlwaysB:
    def assign_variant(self, tenant_id, user):
        return "B"

    def get_provider_for_variant(self, variant):
        return "other"

    def record_outcome(self, *args, **kwargs):
        self.recorded = True


@pytest.mark.asyncio
async def test_ab_experiments_and_complexity_tiers_only_apply_to_auto():
    classified = []

    async def classify(request):
        classified.append(request.model)
        return "complex", "heuristic"

    claude, other = FakeAdapter(), FakeAdapter(reply(model="other-1", provider="other"))
    install({"anthropic": (*CLAUDE, claude), "other": ("other-1", ("other-*",), other)},
            ab_router=AlwaysB(), classify=classify)

    pinned = (await post(chat("claude-sonnet-5-5"))).json()["x_routing"]
    assert (pinned["provider"], pinned["ab_variant"], pinned["complexity"]) == ("anthropic", None, None)
    assert classified == []  # no paid classifier call for a pinned model

    auto = (await post(chat("auto"))).json()["x_routing"]
    assert (auto["provider"], auto["ab_variant"], auto["complexity"]) == ("other", "B", "complex")


# ----------------------------------------------------------------------
# Quota: the hard stop is before the call; a billed reply is never lost
# ----------------------------------------------------------------------

class FakeQuota:
    """The QuotaEnforcer interface the routes use: reserve() holds tokens, the hold settles them to the used ones."""

    def __init__(self, allowed=True):
        self.allowed = allowed
        self.count = 0  # tokens counted, holds included

    async def reserve(self, tenant_id, tokens, **limits):
        result = QuotaResult(allowed=self.allowed, daily_remaining=0 if not self.allowed else 100,
                             monthly_remaining=100, reset_at=int(time.time()) + 3600)
        if not self.allowed:
            return result, None
        self.count += tokens
        return result, QuotaHold(self, tenant_id, tokens, QuotaPeriod("day", "month", (0, 0)), member="hold")

    async def settle(self, hold, used_tokens):
        self.count += used_tokens - hold.tokens


@pytest.mark.asyncio
async def test_exhausted_quota_stops_before_any_provider_is_called():
    adapter = FakeAdapter()
    install({"anthropic": (*CLAUDE, adapter)}, quota=FakeQuota(allowed=False))
    r = await post(chat())
    assert r.status_code == 429 and r.json()["error"]["code"] == "quota_exceeded"
    assert 3590 <= int(r.headers["retry-after"]) <= 3600  # a delay in seconds, not an epoch
    assert not adapter.requests


@pytest.mark.asyncio
async def test_a_billed_reply_is_returned_and_logged_even_if_counting_it_fails(usage_rows, monkeypatch):
    async def fail(keys, args):
        raise RuntimeError("redis down")

    quota = QuotaEnforcer(fakeredis.FakeAsyncRedis(decode_responses=True))
    monkeypatch.setattr(quota, "_settle", fail)
    install({"anthropic": (*CLAUDE, FakeAdapter())}, quota=quota)
    r = await post(chat())
    assert r.status_code == 200
    assert len(usage_rows) == 1
    assert len(quota.late_closes) == 1  # counted once Redis answers
    await quota.late_closes.stop()


@pytest.mark.asyncio
async def test_served_tokens_are_counted_after_the_call():
    quota = FakeQuota()
    install({"anthropic": (*CLAUDE, FakeAdapter())}, quota=quota)
    await post(chat())
    assert quota.count == 15  # the hold was settled to what the reply used


@pytest.mark.asyncio
async def test_a_field_one_provider_cannot_honour_goes_to_one_that_can():
    claude = FakeAdapter(ProviderError.unsupported("anthropic", "json_object is not supported for Claude",
                                                   param="response_format"))
    openai = FakeAdapter(reply(model="gpt-4o-mini", provider="openai"))
    install({"anthropic": (*CLAUDE, claude), "openai": ("gpt-4o-mini", ("gpt-*",), openai)})
    r = await post(chat("auto", response_format={"type": "json_object"}))
    assert r.status_code == 200, r.text
    # Round robin tries anthropic first; its "cannot honour" is not the caller's fault.
    assert len(claude.requests) == 1
    assert r.json()["x_routing"]["provider"] == "openai"


@pytest.mark.asyncio
async def test_a_field_no_serving_provider_can_honour_is_a_400():
    claude = FakeAdapter(ProviderError.unsupported("anthropic", "json_object is not supported for Claude",
                                                   param="response_format"))
    install({"anthropic": (*CLAUDE, claude)})
    r = await post(chat(response_format={"type": "json_object"}))
    assert r.status_code == 400
    assert r.json()["error"]["param"] == "response_format"


@pytest.mark.asyncio
async def test_a_meshloop_tool_turn_round_trips_through_the_real_anthropic_adapter():
    from app.adapters.anthropic import AnthropicAdapter
    from tests.adapters.anthropic_fake import FakeAnthropic, message, text, tool_use

    fake = FakeAnthropic(message(
        text("Checking."), tool_use("toolu_2", "read_file", {"path": "b.txt"}), stop_reason="tool_use",
        usage={"input_tokens": 20, "output_tokens": 9, "cache_read_input_tokens": 500,
               "cache_creation_input_tokens": 0}))
    adapter = AnthropicAdapter("https://api.anthropic.test/v1", "k", model="claude-sonnet-5-5",
                               http_client=fake.http_client())
    install({"anthropic": (*CLAUDE, adapter)})
    r = await post({
        "model": "claude-sonnet-5-5", "max_tokens": 512,
        "messages": [
            {"role": "system", "content": "You are a file agent."},
            {"role": "user", "content": "read a.txt then b.txt"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "toolu_1", "type": "function", "function": {"name": "read_file", "arguments": "{\"path\": \"a.txt\"}"}}]},
            {"role": "tool", "tool_call_id": "toolu_1", "content": "alpha"},
        ],
        "tools": [{"type": "function", "function": {"name": "read_file", "description": "Read a file",
                                                    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}],
        "metadata": {"run_id": "run-1"},
    })
    assert r.status_code == 200, r.text
    body = r.json()
    sent = fake.last_body
    # The gateway's default cache breakpoint follows the system prompt (G5).
    assert sent["system"] == [{"type": "text", "text": "You are a file agent.", "cache_control": {"type": "ephemeral"}}]
    # InferRoute's metadata stays in the gateway; Claude's metadata names the tenant's upstream ID only (SEC-G12).
    assert list(sent["metadata"]) == ["user_id"] and sent["metadata"]["user_id"].startswith("u_")
    assert sent["messages"][2]["content"][0]["type"] == "tool_result"
    assert body["choices"][0]["finish_reason"] == "tool_calls"
    assert body["choices"][0]["message"]["tool_calls"][0]["function"] == {
        "name": "read_file", "arguments": "{\"path\": \"b.txt\"}"}
    assert body["usage"]["prompt_tokens"] == 520
    assert body["usage"]["prompt_tokens_details"] == {"cached_tokens": 500, "cache_write_tokens": 0}
    assert body["x_routing"]["model"] == "claude-sonnet-5-5" and isinstance(body["cost_usd"], float)
