"""Every row of README's error table, proven on the assembled app (RR-8).

Each test drives the real app (every middleware, the routes, the error handlers) into the condition its
row names and checks what the row promises: the status, error.code, and the Retry-After. The faults are
real where it matters: provider rows run the real OpenAIAdapter against a provider on a 127.0.0.1 socket
(tests/chaos/faults.py), or the real AnthropicAdapter on the official SDK with canned Claude replies; the
limits run their Lua on fakeredis, and on a Redis that refuses connections for the outage row.

The first test reads the table from README.md: a row added there without a test here, or a test left
for a row that is gone, fails the suite. A test proves its row with @proves(statuses, codes), spelled as
the row spells them.
"""
import asyncio
import json
import time
from collections import Counter

import httpx
import pytest

from app.adapters.anthropic import AnthropicAdapter
from app.adapters.schema_check import SchemaChecker, SchemaCheckFailed, SchemaCheckUnavailable
from app.auth.keys import Limits
from app.auth.registry import KeyRegistry
from app.budget.ledger import BudgetLedger
from app.core.config import settings
from app.core.redis_store import redis_client
from app.core.tenant_storage import Held
from app.evals.feedback import FeedbackStore
from app.gateway import routes
from app.gateway.attribution import MetadataAllowance
from app.gateway.tenancy import tenant_id_for_name
from app.main import app
from app.mcp.gateway import MCPNoAnswer, MCPNoRoom, MCPUnavailable
from app.mcp.registry import MCPRegistry
from app.rag.store import RAG_STORE
from tests.adapters.anthropic_fake import FakeAnthropic, error_response, message, text
from tests.adapters.loopback_server import Abrupt
from tests.chaos.faults import (
    GPT,
    GPT_PATTERNS,
    PROVEN,
    completion,
    expect,
    held,
    http,
    openai_upstream,
    provider_error,
    proves,
    readme_error_rows,
)
from tests.gateway.app_harness import ADMIN_TOKEN, SONNET, FakeAdapter, reply
from tests.gateway.test_admin_api import DownStore
from tests.gateway.test_call_deadline import SlowAdapter
from tests.gateway.test_mcp_grants import RecordingTools
from tests.gateway.test_tenant_routing_configs import CFG, _config, _providers
from tests.gateway.test_write_deadline import HeldBody, SlowPostgres

CLAUDE = "claude-sonnet-5-5"
STRICT = {"type": "json_schema", "json_schema": {"name": "answer", "strict": True, "schema": {
    "type": "object", "properties": {"answer": {"type": "string", "maxLength": 10}},
    "required": ["answer"], "additionalProperties": False}}}
TOOL = {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object", "properties": {}}}}


def test_every_row_of_the_readme_error_table_has_its_test():
    rows = Counter(readme_error_rows())
    proven = Counter((statuses, codes) for statuses, codes, _ in PROVEN)
    assert len(rows) > 20  # the table was found and read
    assert rows - proven == Counter(), "README rows with no chaos test"
    assert proven - rows == Counter(), "chaos tests for rows README no longer has"


def claude_adapter(fake: FakeAnthropic, provider_id: str = "anthropic") -> AnthropicAdapter:
    return AnthropicAdapter(base_url="https://api.anthropic.test/v1", api_key="sk-ant-test", provider_id=provider_id,
                            http_client=fake.http_client(), model=CLAUDE, refusal_fallbacks=False)


async def tenant(harness, limits: Limits | None = None, *, name: str = "acme", **issue) -> str:
    harness.keys_mode()
    if limits is not None:
        await harness.keys.set_tenant_limits(name, limits)
    return await harness.issue(name, **issue)


async def until(condition, *, within_s: float = 5.0) -> None:
    deadline = time.monotonic() + within_s
    while not condition():
        assert time.monotonic() < deadline, "never happened"
        await asyncio.sleep(0.005)


# --- 400 -------------------------------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("body, code", [
    (b'{"model": "claude-sonnet-5-5", "messages": [', "invalid_json"),
    ({"frobnicate": 1}, "unsupported_parameter"),
    ({"max_tokens": 10, "max_completion_tokens": 20}, "invalid_value"),
    ({"messages": []}, "missing_required_parameter"),
    ({"n": 2}, "unsupported_value"),
])
@proves(400, ("invalid_json", "unsupported_parameter", "invalid_value", "missing_required_parameter",
              "unsupported_value"))
async def test_400_a_malformed_request_names_its_field(harness, body, code):
    adapter = harness.sonnet()
    key = await tenant(harness)
    if isinstance(body, bytes):
        r = await harness.request("POST", "/v1/chat/completions", key=key, content=body,
                                  headers={"content-type": "application/json"})
    else:
        r = await harness.chat(key, **body)
    error = expect(r, 400, code)
    assert code == "invalid_json" or error["param"]
    assert not adapter.requests


@pytest.mark.asyncio
@proves(400, "unsupported_content")
async def test_400_an_image_no_provider_can_read(harness):
    adapter = FakeAdapter()
    harness.providers(vllm=("llama-3-70b", ("llama-*",), adapter))
    app.state.registry.get_all()[0].accepts_images = False
    key = await tenant(harness)
    image = {"role": "user", "content": [{"type": "text", "text": "what is this?"},
                                         {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBOR"}}]}
    r = await harness.chat(key, model="llama-3-70b", messages=[image])
    assert expect(r, 400, "unsupported_content")["param"] == "messages"
    assert not adapter.requests


@pytest.mark.asyncio
@proves(400, "context_length_exceeded")
async def test_400_claude_says_the_prompt_is_too_long(harness):
    fake = FakeAnthropic(error_response(400, "invalid_request_error", "prompt is too long: 250000 tokens > 200000"))
    harness.providers(anthropic=(CLAUDE, ("claude-*",), claude_adapter(fake)))
    r = await harness.chat(await tenant(harness), model=CLAUDE)
    assert expect(r, 400, "context_length_exceeded")["param"] == "messages"


@pytest.mark.asyncio
@proves(400, "model_price_unknown")
async def test_400_a_capped_tenant_names_a_model_with_no_price(harness):
    adapter = FakeAdapter(reply(model="gpt-9-preview", provider="openai"))
    harness.providers(openai=("gpt-9-preview", GPT_PATTERNS, adapter))
    harness.budgets()
    r = await harness.chat(await tenant(harness, Limits(monthly_usd=5.0)), model="gpt-9-preview")
    assert expect(r, 400, "model_price_unknown")["param"] == "model"
    assert not adapter.requests


@pytest.mark.asyncio
@proves(400, "request_exceeds_quota")
async def test_400_a_call_larger_than_the_whole_quota(harness):
    adapter = harness.sonnet()
    harness.quotas()
    r = await harness.chat(await tenant(harness, Limits(daily_tokens=1000)))  # no max_tokens: 16,000 out
    assert expect(r, 400, "request_exceeds_quota")["requested_tokens"] > 1000
    assert not adapter.requests


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [400, 404, 413, 422])
@proves((400, 404, 413, 422), "*")
async def test_4xx_a_provider_refused_the_request_itself(harness, status):
    async with openai_upstream(provider_error(status, "bad field 'seed'", code="bad_seed", param="seed")) as (
            upstream, adapter):
        harness.providers(openai=(GPT, GPT_PATTERNS, adapter))
        r = await harness.chat(await tenant(harness), model=GPT)
    error = expect(r, status, "bad_seed")
    assert (error["param"], error["provider"]) == ("seed", "openai")
    assert len(upstream.requests) == 1  # a pinned request stops there


@pytest.mark.asyncio
@pytest.mark.parametrize("fields, code, param", [
    ({"tools": [TOOL], "tool_choice": "required"}, "unsupported_value", "tool_choice"),
    ({"messages": [{"role": "assistant", "content": "hello"}, {"role": "user", "content": "hi"}]},
     "unsupported_value", "messages"),
    ({"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "The answer is"}]},
     "unsupported_value", "messages"),
    ({"response_format": {"type": "json_schema", "json_schema": {
        "name": "a", "schema": {"type": "object", "properties": {"a": "not a schema"}}}}},
     "invalid_value", "response_format.json_schema.schema"),
], ids=["forced-tool-choice", "first-turn-not-user", "prefill", "schema-not-enforceable"])
@proves(400, ("unsupported_value", "invalid_value"))
async def test_400_a_shape_the_claude_model_rejects_is_refused_before_any_call(harness, fields, code, param):
    fake = FakeAnthropic(message(text("never sent")))
    harness.providers(anthropic=(CLAUDE, ("claude-*",), claude_adapter(fake)))
    r = await harness.chat(await tenant(harness), model=CLAUDE, **fields)
    assert expect(r, 400, code)["param"] == param
    assert fake.requests == []


# --- 401, 402, 403, 404 ----------------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("key, code", [(None, "missing_api_key"), ("ir_" + "0" * 43, "invalid_api_key")])
@proves(401, ("missing_api_key", "invalid_api_key"))
async def test_401_no_key_or_an_unknown_one(harness, key, code):
    adapter = harness.sonnet()
    harness.keys_mode()
    expect(await harness.chat(key), 401, code)
    assert not adapter.requests


@pytest.mark.asyncio
@proves(402, "budget_exceeded")
async def test_402_the_call_might_cost_more_than_the_budget_has_left(harness):
    adapter = harness.sonnet()
    harness.budgets()
    r = await harness.chat(await tenant(harness, Limits(monthly_usd=0.001)), max_tokens=4000)
    error = expect(r, 402, "budget_exceeded")
    assert (error["type"], error["scope"], error["period"]) == ("insufficient_quota", "tenant", "month")
    assert error["requested_usd"] > error["cap_usd"]
    assert not adapter.requests


@pytest.mark.asyncio
@proves(403, "model_not_allowed")
async def test_403_the_keys_allowlist_leaves_the_model_out(harness):
    adapter = harness.sonnet()
    key = await tenant(harness, allowed_models=["claude-haiku-*"])
    assert expect(await harness.chat(key), 403, "model_not_allowed")["param"] == "model"
    assert not adapter.requests


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["admin_not_a_tenant", "admin_required", "admin_disabled", "other_tenant",
                                  "open_mode_loopback_only"])
@proves(403, ("admin_not_a_tenant", "admin_required", "admin_disabled", "other_tenant", "open_mode_loopback_only"))
async def test_403_a_caller_on_the_wrong_side_of_a_wall(harness, case):
    adapter = harness.sonnet()
    if case == "admin_not_a_tenant":
        harness.keys_mode()
        r = await harness.chat(ADMIN_TOKEN)
    elif case == "admin_required":
        r = await harness.request("GET", "/v1/admin/keys", key=await tenant(harness))
    elif case == "admin_disabled":
        harness.open_mode(admin_token="")
        r = await harness.request("GET", "/v1/admin/keys", key="anything")
    elif case == "other_tenant":
        key = await tenant(harness)
        r = await harness.request("GET", f"/v1/usage?tenant_id={tenant_id_for_name('globex')}", key=key)
    else:
        harness.open_mode()
        # A request from off the machine.
        r = await harness.request("POST", "/v1/chat/completions", key="dev", base_url="http://192.168.1.20:8070",
                                  json={"model": CLAUDE, "messages": [{"role": "user", "content": "hi"}]})
    expect(r, 403, case)
    assert not adapter.requests


@pytest.mark.asyncio
@proves(403, "insufficient_scope")
async def test_403_the_keys_scopes_leave_the_route_out(harness):
    adapter = harness.sonnet()
    harness.keys_mode()
    key, _ = await harness.keys.issue("acme", "embedder", scopes=["embeddings"])
    expect(await harness.chat(key), 403, "insufficient_scope")
    assert not adapter.requests


class HeldDocuments:
    """A RAG service whose tenant has stored and written this much. The count itself is held to a real Postgres
    in tests/gateway/test_storage_limit_postgres.py."""

    def __init__(self, stored: int, written: float):
        self.stored, self.written, self.upserts = stored, written, 0

    async def refuse_past_limit(self, tenant_id, namespace, documents, *, with_vectors, max_stored_bytes):
        Held(RAG_STORE, max_stored_bytes, self.stored, self.written).refuse(2000, 2000)

    async def upsert(self, *args, **kwargs):
        self.upserts += 1


async def _upsert_past_a_limit(harness, rag: HeldDocuments):
    harness.set_state(rag_service=rag, rag_embedding=None)
    key = await tenant(harness, Limits(rag_storage_bytes=20_000))
    r = await harness.request("POST", "/v1/rag/upsert", key=key,
                              json={"namespace": "faq", "documents": [{"id": "1", "content": "refunds"}]})
    assert rag.upserts == 0 and r.headers["x-inferroute-billed"] == "no"
    return r


@pytest.mark.asyncio
@proves(403, "storage_full")
async def test_403_the_tenant_has_stored_as_much_as_it_may(harness):
    error = expect(await _upsert_past_a_limit(harness, HeldDocuments(19_000, 0.0)), 403, "storage_full")
    assert (error["limit_bytes"], error["used_bytes"], error["needed_bytes"]) == (20_000, 19_000, 2000)


@pytest.mark.asyncio
@proves(404, "model_not_found")
async def test_404_no_provider_serves_the_model(harness):
    harness.sonnet()
    assert expect(await harness.chat(await tenant(harness), model="mistral-large-2"), 404,
                  "model_not_found")["param"] == "model"


@pytest.mark.asyncio
@pytest.mark.parametrize("setting, fields, code", [
    ("max_chat_messages", {"messages": [{"role": "user", "content": "hi"}] * 4}, "too_many_messages"),
    ("max_chat_tools", {"tools": [TOOL] * 4}, "too_many_tools"),
    ("max_chat_content_parts", {"messages": [{"role": "user", "content": [{"type": "text", "text": "a"}] * 4}]},
     "too_many_content_parts"),
    ("max_chat_tool_calls", {"messages": [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": f"c{i}", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
            for i in range(4)]}]}, "too_many_tool_calls"),
    ("max_chat_reasoning_details", {"messages": [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "x", "reasoning_details": [{"type": "reasoning.text", "text": "t"}] * 4}]},
     "too_many_reasoning_details"),
])
@proves(400, ("too_many_messages", "too_many_tools", "too_many_content_parts", "too_many_tool_calls",
              "too_many_reasoning_details"))
async def test_400_more_items_than_a_request_may_hold(harness, monkeypatch, setting, fields, code):
    monkeypatch.setattr(settings, setting, 3)
    adapter = harness.sonnet()
    expect(await harness.chat(await tenant(harness), **fields), 400, code)
    assert not adapter.requests


@pytest.mark.asyncio
@pytest.mark.parametrize("setting, limit, parameters, code", [
    ("max_json_values", 40, {f"k{i}": i for i in range(40)}, "too_much_json"),
    ("max_json_depth", 8, {"a": {"b": {"c": {"d": {"e": {}}}}}}, "json_too_deep"),
    ("max_json_values", 100_000, {"k" * 5000: 1}, "json_key_too_long"),
    ("max_chat_schema_bytes", 500, {"description": "x" * 500}, "schemas_too_large"),
])
@proves(400, ("too_much_json", "json_too_deep", "json_key_too_long", "schemas_too_large"))
async def test_400_more_json_than_a_request_may_hold(harness, monkeypatch, setting, limit, parameters, code):
    adapter = harness.sonnet()
    key = await tenant(harness)
    monkeypatch.setattr(settings, setting, limit)
    tool = {"type": "function", "function": {"name": "lookup", "parameters": parameters}}
    expect(await harness.chat(key, tools=[tool]), 400, code)
    assert not adapter.requests


# --- 408, 413 ---------------------------------------------------------------------------------------

@pytest.mark.asyncio
@proves(408, "request_timeout")
async def test_408_a_writes_body_arrives_after_the_write_deadline(harness, monkeypatch):
    monkeypatch.setattr(settings, "tenant_write_deadline_s", 0.2)
    key = await tenant(harness)
    feedback = FeedbackStore()
    feedback._db = database = SlowPostgres()
    harness.set_state(feedback_store=feedback)
    client = HeldBody(json.dumps({"trace_id": "t1", "thumbs": "up"}).encode())
    write = asyncio.create_task(app(client.scope("/v1/feedback", key), client.receive, client.send))
    await asyncio.wait_for(client.started.wait(), 5)  # answered while the body is still held
    client.release.set()
    await asyncio.wait_for(write, 5)
    # The ASGI messages the app sent, read as the row's promise like every other row: status, code, detail
    # and Retry-After (SK-P21-1: the status and header alone let the code change unseen).
    expect(client.response(), 408, "request_timeout", 1)
    assert database.committed == [] and feedback.get_entries() == []


@pytest.mark.asyncio
@proves(413, "request_too_large")
async def test_413_a_body_larger_than_the_endpoint_takes(harness, monkeypatch):
    monkeypatch.setattr(settings, "max_body_bytes_chat", 1024)
    adapter = harness.sonnet()
    expect(await harness.chat(await tenant(harness), messages=[{"role": "user", "content": "x" * 2048}]), 413,
           "request_too_large")
    assert not adapter.requests


@pytest.mark.asyncio
@pytest.mark.parametrize("cause", ["tool_not_found", "mcp_disabled"])
@proves(404, ("tool_not_found", "mcp_disabled"))
async def test_404_a_tool_the_caller_was_not_granted_or_mcp_turned_off(harness, cause):
    tools = RecordingTools()
    if cause == "tool_not_found":  # registered, but the caller's plan does not grant it
        registry = MCPRegistry()
        registry.register("crm_lookup", "crm-1", "http://tools.internal/crm")
        harness.set_state(mcp_registry=registry, mcp_gateway=tools)
    r = await harness.request("POST", "/v1/mcp/tools/crm_lookup/invoke", key=await tenant(harness), json={"payload": {}})
    expect(r, 404, cause)
    assert tools.calls == []


class LostTools:
    """An MCP gateway whose calls end as `error`."""

    def __init__(self, error):
        self.error = error

    async def invoke(self, tool_name, payload, **_):
        raise self.error


async def _lost_tool_call(harness, error):
    harness.set_state(mcp_registry=MCPRegistry(), mcp_gateway=LostTools(error))
    key = await tenant(harness, Limits(mcp_tools=("crm_*",)))
    return await harness.request("POST", "/v1/mcp/tools/crm_lookup/invoke", key=key, json={"payload": {}})


@pytest.mark.asyncio
@pytest.mark.parametrize("timed_out, status", [(True, 504), (False, 502)])
@proves((502, 504), "tool_may_have_run")
async def test_502_504_a_tool_that_got_the_call_and_never_answered(harness, timed_out, status):
    r = await _lost_tool_call(harness, MCPNoAnswer("crm-1 at http://crm.internal/", timed_out=timed_out))
    assert "may have run" in expect(r, status, "tool_may_have_run")["message"]
    assert r.headers["x-should-retry"] == "false" and "crm.internal" not in r.text


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [429, 503])
@proves((429, 503), "tool_may_have_run")
async def test_429_503_a_tool_that_ran_and_whose_result_had_no_room(harness, status):
    r = await _lost_tool_call(harness, MCPNoRoom("Tool 'crm_lookup' ran", status=status))
    assert "Calling it again runs it again" in expect(r, status, "tool_may_have_run")["message"]
    assert r.headers["x-should-retry"] == "false"


@pytest.mark.asyncio
@proves(503, "tool_unavailable")
async def test_503_a_tool_whose_circuit_breakers_are_open(harness):
    r = await _lost_tool_call(harness, MCPUnavailable("Tried: []", retry_after_s=7.2))
    expect(r, 503, "tool_unavailable", 8)


@pytest.mark.asyncio
@proves(404, "routing_config_not_found")
async def test_404_the_tenant_has_no_config_by_that_name(harness):
    adapters = _providers(harness, _config(("anthropic", CLAUDE)))
    r = await harness.chat(await tenant(harness), model="auto", headers={"X-Config-Id": "nope"})
    expect(r, 404, "routing_config_not_found")
    assert not any(adapter.requests for adapter in adapters.values())


@pytest.mark.asyncio
@proves(422, "routing_config_unusable")
async def test_422_the_config_lists_no_target_this_gateway_has(harness):
    adapters = _providers(harness, _config(("nope", CLAUDE)))
    r = await harness.chat(await tenant(harness), model="auto", headers=CFG)
    expect(r, 422, "routing_config_unusable")
    assert not any(adapter.requests for adapter in adapters.values())


# --- 429 --------------------------------------------------------------------------------------------

@pytest.mark.asyncio
@proves(429, "too_many_failed_authentications")
async def test_429_an_address_that_kept_failing_authentication(harness):
    from app.auth.authenticator import Authenticator, FailedAuthThrottle
    harness.sonnet()
    harness.set_state(auth=Authenticator(mode="keys", registry=harness.keys, admin_token=ADMIN_TOKEN,
                                         throttle=FailedAuthThrottle(limit=3, window_s=60)))
    statuses = [(await harness.chat("wrong-admin-token")).status_code for _ in range(3)]
    assert statuses == [401, 401, 401]
    r = await harness.chat("wrong-admin-token")
    expect(r, 429, "too_many_failed_authentications", "seconds")
    assert int(r.headers["retry-after"]) <= 60


@pytest.mark.asyncio
@proves(429, "too_many_unknown_keys")
async def test_429_an_address_that_sent_too_many_unknown_keys(harness):
    from app.auth.authenticator import Authenticator, FailedAuthThrottle
    from app.auth.keys import new_api_key
    harness.sonnet()
    known = await harness.issue("acme")
    harness.set_state(auth=Authenticator(mode="keys", registry=harness.keys, admin_token=ADMIN_TOKEN,
                                         unknown_key_throttle=FailedAuthThrottle(limit=3, window_s=60)))
    assert (await harness.chat(known)).status_code == 200  # seen to exist before the flood
    assert [(await harness.chat(new_api_key())).status_code for _ in range(3)] == [401, 401, 401]
    r = await harness.chat(new_api_key())
    expect(r, 429, "too_many_unknown_keys", "seconds")
    assert int(r.headers["retry-after"]) <= 60
    assert (await harness.chat(known)).status_code == 200  # a key it knows still works from that address


@pytest.mark.asyncio
@proves(429, "rate_limit_exceeded")
async def test_429_the_tenants_request_rate(harness):
    adapter = harness.sonnet()
    harness.rate_limits()
    key = await tenant(harness, Limits(requests_per_minute=2))
    assert [(await harness.chat(key)).status_code for _ in range(2)] == [200, 200]
    expect(await harness.chat(key), 429, "rate_limit_exceeded", "seconds")
    assert len(adapter.requests) == 2


@pytest.mark.asyncio
@proves(429, "quota_exceeded")
async def test_429_the_tenants_token_quota_has_no_room_left(harness):
    harness.sonnet(reply())  # 1,200 tokens a call
    harness.quotas()
    key = await tenant(harness, Limits(daily_tokens=3000))
    statuses = []
    while 429 not in statuses and len(statuses) < 6:
        r = await harness.chat(key, max_tokens=100)
        statuses.append(r.status_code)
    assert statuses[-1] == 429 and set(statuses[:-1]) == {200}
    error = expect(r, 429, "quota_exceeded", "seconds")
    assert error["retry_at"] >= int(time.time()) and error["reset_at"] >= error["retry_at"]


@pytest.mark.asyncio
@proves(429, "rate_limit_exceeded")
async def test_429_every_provider_for_the_request_is_rate_limited(harness):
    throttled = provider_error(429, "Rate limit reached", code="rate_limit_exceeded", error_type="requests",
                               retry_after="7")
    async with openai_upstream(throttled) as (_, first), openai_upstream(throttled) as (_, second):
        harness.providers(openai=(GPT, GPT_PATTERNS, first), openai_eu=(GPT, GPT_PATTERNS, second))
        expect(await harness.chat(await tenant(harness), model=GPT), 429, "rate_limit_exceeded", 7)


class HeldUntilReleased(FakeAdapter):
    def __init__(self):
        super().__init__(reply())
        self.release = asyncio.Event()
        self.held = 0

    async def complete(self, request, extra_headers=None):
        self.held += 1
        await self.release.wait()
        return await super().complete(request, extra_headers)


@pytest.mark.asyncio
@proves(429, "tenant_concurrency_limit")
async def test_429_the_tenant_already_has_its_plans_calls_in_flight(harness):
    adapter = HeldUntilReleased()
    harness.providers(anthropic=(*SONNET, adapter))
    key = await tenant(harness, Limits(max_in_flight=1))
    first = asyncio.create_task(harness.chat(key))
    await until(lambda: adapter.held == 1)
    expect(await harness.chat(key), 429, "tenant_concurrency_limit", 1)
    adapter.release.set()
    assert (await first).status_code == 200


@pytest.mark.asyncio
@proves(429, "upstream_share_exhausted")
async def test_429_the_tenant_used_its_share_of_the_provider_account(harness, monkeypatch):
    monkeypatch.setattr(settings, "upstream_requests_per_minute", "anthropic=5")
    adapter = harness.sonnet()
    key = await tenant(harness)
    statuses = [(await harness.chat(key)).status_code for _ in range(5)]
    assert statuses[:4] == [200] * 4
    expect(await harness.chat(key), 429, "upstream_share_exhausted", "seconds")
    assert len(adapter.requests) == statuses.count(200)


@pytest.mark.asyncio
@proves(429, "storage_write_limit")
async def test_429_the_tenant_wrote_as_much_in_an_hour_as_it_may_hold(harness):
    # A tenth of an hour's 20,000 bytes: six minutes.
    expect(await _upsert_past_a_limit(harness, HeldDocuments(5000, 20_000.0)), 429, "storage_write_limit", 360)


@pytest.mark.asyncio
@proves(429, "metadata_limit")
async def test_429_the_tenants_calls_carried_too_much_metadata(harness, monkeypatch):
    allowance = MetadataAllowance(clock=lambda: 0.0)
    monkeypatch.setattr(routes, "metadata_allowance", allowance)
    adapter = harness.sonnet()
    key = await tenant(harness, Limits(requests_per_minute=1))
    allowance.take(tenant_id_for_name("acme"), {"k": "v" * 1024 * (24 * 60 + 1)}, 1)  # the day's, at once
    metadata = {f"k{i}": "v" * 512 for i in range(4)}
    expect(await harness.chat(key, metadata=metadata), 429, "metadata_limit", 61)  # 1,032 bytes at 1,024 a minute
    assert not adapter.requests
    assert (await harness.chat(key, metadata={"k": "v"})).status_code == 200


# --- 5xx --------------------------------------------------------------------------------------------

@pytest.mark.asyncio
@proves(500, "internal_error")
async def test_500_a_component_the_gateway_depends_on_failed(harness):
    class BrokenRAG:  # the RAG store's Redis refuses the connection
        async def query_with_usage(self, tenant_id, namespace, query, top_k=None):
            raise ConnectionError("Error 111 connecting to redis-rag.internal:6379")

    adapter = harness.sonnet()
    key = await tenant(harness)
    harness.set_state(rag_service=BrokenRAG())
    r = await harness.chat(key, namespace="docs")
    expect(r, 500, "internal_error")
    assert "redis-rag" not in r.text and r.headers.get("x-request-id")
    assert not adapter.requests


@pytest.mark.asyncio
@pytest.mark.parametrize("code", ["upstream_error", "schema_validation_failed", "schema_enforcement_failed",
                                  "schema_check_failed", "unusable_reply"])
@proves(502, ("upstream_error", "schema_validation_failed", "schema_enforcement_failed", "schema_check_failed",
              "unusable_reply"))
async def test_502_every_provider_failed_or_the_reply_broke_the_schema(harness, code, monkeypatch):
    if code == "upstream_error":
        async with openai_upstream(provider_error(500, "boom", error_type="server_error")) as (_, first), \
                openai_upstream(provider_error(500, "boom", error_type="server_error")) as (_, second):
            harness.providers(openai=(GPT, GPT_PATTERNS, first), openai_eu=(GPT, GPT_PATTERNS, second))
            expect(await harness.chat(await tenant(harness), model=GPT), 502, code)
        return
    if code == "unusable_reply":
        empty = http(200, {"id": "c", "object": "chat.completion", "model": GPT, "choices": [],
                           "usage": {"prompt_tokens": 60, "completion_tokens": 12, "total_tokens": 72}})
        async with openai_upstream(empty) as (_, first), openai_upstream(completion()) as (unused, second):
            harness.providers(openai=(GPT, GPT_PATTERNS, first), openai_eu=(GPT, GPT_PATTERNS, second))
            expect(await harness.chat(await tenant(harness), model=GPT), 502, code)
            assert unused.requests == []  # billed once, never sent elsewhere
        return
    if code == "schema_check_failed":
        async def out_of_time(self, replies, caller):
            raise SchemaCheckFailed("the check ran past its limit")
        monkeypatch.setattr(SchemaChecker, "violation", out_of_time)
    billed = {"input_tokens": 2000, "output_tokens": 900}
    answer = (message(text('{"answer": "Canb'), usage=billed, stop_reason="schema_enforcement_failed")
              if code == "schema_enforcement_failed" else
              message(text(json.dumps({"answer": "far longer than ten characters"})), usage=billed))
    first, second = FakeAnthropic(answer), FakeAnthropic(answer)
    harness.providers(anthropic=(CLAUDE, ("claude-*",), claude_adapter(first)),
                      anthropic_eu=(CLAUDE, ("claude-*",), claude_adapter(second, "anthropic_eu")))
    r = await harness.chat(await tenant(harness), model=CLAUDE, max_tokens=1000, response_format=STRICT)
    assert expect(r, 502, code)["provider"] == "anthropic"
    assert (len(first.requests), len(second.requests)) == (1, 0)  # billed once, never sent elsewhere
    (row,) = harness.usage_rows
    assert (row["routing_decision"], row["cost_status"]) == ("attempt:unusable", "priced")


@pytest.mark.asyncio
@pytest.mark.parametrize("overload", ["openai-503", "claude-529"])
@proves(503, "provider_overloaded")
async def test_503_every_provider_tried_is_overloaded(harness, overload):
    if overload == "claude-529":
        fake = FakeAnthropic(error_response(529, "overloaded_error", "Overloaded"))
        harness.providers(anthropic=(CLAUDE, ("claude-*",), claude_adapter(fake)))
        expect(await harness.chat(await tenant(harness), model=CLAUDE), 503, "provider_overloaded", 1)
        return
    async with openai_upstream(provider_error(503, "busy", error_type="server_error", retry_after="4")) as (
            _, adapter):
        harness.providers(openai=(GPT, GPT_PATTERNS, adapter))
        expect(await harness.chat(await tenant(harness), model=GPT), 503, "provider_overloaded", 4)


@pytest.mark.asyncio
@pytest.mark.parametrize("cause", ["no_provider_available", "key_registry_unavailable", "limits_unavailable",
                                   "routing_config_unavailable"])
@proves(503, ("no_provider_available", "key_registry_unavailable", "limits_unavailable",
              "routing_config_unavailable"))
async def test_503_nothing_could_be_tried(harness, monkeypatch, cause):
    if cause == "no_provider_available":
        async with openai_upstream(provider_error(500, "down", error_type="server_error")) as (upstream, adapter):
            harness.providers(openai=(GPT, GPT_PATTERNS, adapter))
            key = await tenant(harness)
            assert {(await harness.chat(key, model=GPT)).status_code for _ in range(5)} == {502}
            expect(await harness.chat(key, model=GPT), 503, cause)  # the breaker is open: nothing is tried
            assert len(upstream.requests) == 5
    elif cause == "key_registry_unavailable":
        adapter = harness.sonnet()
        key = await tenant(harness)  # issued while the store was up, never looked up: not cached
        app.state.auth.registry = KeyRegistry(DownStore())
        expect(await harness.chat(key), 503, cause)
        assert not adapter.requests
    elif cause == "routing_config_unavailable":
        adapters = _providers(harness, failing=True)
        expect(await harness.chat(await tenant(harness), model="auto", headers=CFG), 503, cause)
        assert not any(adapter.requests for adapter in adapters.values())
    else:
        monkeypatch.setattr(settings, "redis_connect_timeout_s", 0.2)
        adapter = harness.sonnet()
        down = redis_client("redis://127.0.0.1:1/0", name="chaos-down")  # nothing listens on port 1
        harness.set_state(budget_ledger=BudgetLedger(down))
        expect(await harness.chat(await tenant(harness, Limits(monthly_usd=5.0))), 503, cause, "seconds")
        assert not adapter.requests
        await down.aclose()


@pytest.mark.asyncio
@proves(503, "schema_check_unavailable")
async def test_503_strict_schemas_cannot_be_checked(harness, monkeypatch):
    async def no_process(self, schemas, caller):
        raise SchemaCheckUnavailable("no process")
    monkeypatch.setattr(SchemaChecker, "schema_problem", no_process)
    fake = FakeAnthropic(message(text('{"answer": "ok"}')))
    harness.providers(anthropic=(CLAUDE, ("claude-*",), claude_adapter(fake)))
    r = await harness.chat(await tenant(harness), model=CLAUDE, response_format=STRICT)
    expect(r, 503, "schema_check_unavailable", 1)
    assert fake.requests == []


@pytest.mark.asyncio
@proves(503, "gateway_overloaded")
async def test_503_the_gateway_is_full(harness, monkeypatch):
    monkeypatch.setattr(settings, "gateway_max_in_flight", 0)
    adapter = harness.sonnet()
    expect(await harness.chat(await tenant(harness)), 503, "gateway_overloaded", 1)
    assert not adapter.requests


@pytest.mark.asyncio
@proves(502, "upstream_disconnected_maybe_billed")
async def test_502_the_connection_dropped_while_the_answer_was_awaited(harness):
    async with openai_upstream(Abrupt(b"")) as (first_upstream, first), \
            openai_upstream(completion()) as (second_upstream, second):
        harness.providers(openai=(GPT, GPT_PATTERNS, first), openai_eu=(GPT, GPT_PATTERNS, second))
        harness.budgets()
        r = await harness.chat(await tenant(harness, Limits(monthly_usd=5.0)), model=GPT, max_tokens=100)
        assert expect(r, 502, "upstream_disconnected_maybe_billed")["billed"] == "maybe"
        assert r.headers["x-inferroute-billed"] == "maybe" and r.headers["x-should-retry"] == "false"
        assert (len(first_upstream.requests), len(second_upstream.requests)) == (1, 0)
    (row,) = harness.usage_rows
    assert (row["cost_usd"], row["cost_status"]) == (None, "unknown")


@pytest.mark.asyncio
@proves(504, "write_deadline_exceeded")
async def test_504_a_write_outlasts_the_write_deadline(harness, monkeypatch):
    monkeypatch.setattr(settings, "tenant_write_deadline_s", 0.2)
    key = await tenant(harness)
    feedback = FeedbackStore()
    feedback._db = database = SlowPostgres(statement_s=0.6)
    harness.set_state(feedback_store=feedback)
    r = await harness.request("POST", "/v1/feedback", key=key, json={"trace_id": "t1", "thumbs": "up"})
    expect(r, 504, "write_deadline_exceeded", 5)
    assert database.committed == [] and database.rolled_back == 1


@pytest.mark.asyncio
@proves(504, "request_deadline_exceeded")
async def test_504_the_deadline_passed_with_nothing_billable_sent(harness):
    waiting = SlowAdapter(went_out=False)  # still connecting: no request has left
    async with openai_upstream(provider_error(503, "overloaded", error_type="server_error")) as (upstream, first):
        harness.providers(openai=(GPT, GPT_PATTERNS, first), openai_eu=(GPT, GPT_PATTERNS, waiting))
        harness.budgets()
        key = await tenant(harness, Limits(monthly_usd=5.0))
        r = await harness.chat(key, model=GPT, max_tokens=100, headers={"X-Request-Timeout": "0.4"})
        expect(r, 504, "request_deadline_exceeded")
        assert r.headers["x-inferroute-billed"] == "no" and "x-should-retry" not in r.headers
        assert len(upstream.requests) == 1 and waiting.cancelled


@pytest.mark.asyncio
@proves(504, "upstream_timeout_maybe_billed")
async def test_504_the_provider_took_the_request_and_never_answered(harness):
    async with openai_upstream(held(3.0, completion()), read_timeout=0.3) as (first_upstream, first), \
            openai_upstream(completion()) as (second_upstream, second):
        harness.providers(openai=(GPT, GPT_PATTERNS, first), openai_eu=(GPT, GPT_PATTERNS, second))
        harness.budgets()
        started = time.monotonic()
        r = await harness.chat(await tenant(harness, Limits(monthly_usd=5.0)), model=GPT, max_tokens=100)
        elapsed = time.monotonic() - started
        assert expect(r, 504, "upstream_timeout_maybe_billed")["provider"] == "openai"
        assert r.headers["x-inferroute-billed"] == "maybe" and r.headers["x-should-retry"] == "false"
        assert elapsed < 2.5, elapsed  # the read timeout, not the provider's 3 s
        # It may still run and bill the call: not sent to the second provider, which would bill again.
        assert (len(first_upstream.requests), len(second_upstream.requests)) == (1, 0)
    (row,) = harness.usage_rows
    assert (row["cost_usd"], row["cost_status"]) == (None, "unknown")



@pytest.fixture
def stop():
    yield app.state.open_calls
    app.state.open_calls.begin()


async def _stopped_in(harness, adapter: SlowAdapter, open_calls) -> httpx.Response:
    harness.providers(anthropic=(*SONNET, adapter))
    harness.budgets()
    key = await tenant(harness, Limits(monthly_usd=5.0))
    call = asyncio.create_task(harness.chat(key, max_tokens=100))
    await asyncio.wait_for(adapter.started.wait(), 5)
    assert open_calls.end() == 1  # the time a stop gives the calls is over
    return await asyncio.wait_for(call, 5)


@pytest.mark.asyncio
@proves(503, "gateway_stopping")
async def test_503_the_gateway_stopped_before_a_provider_had_the_call(harness, stop):
    r = await _stopped_in(harness, SlowAdapter(went_out=False), stop)
    expect(r, 503, "gateway_stopping", 1)
    assert r.headers["x-inferroute-billed"] == "no" and "x-should-retry" not in r.headers
    assert harness.usage_rows == []


@pytest.mark.asyncio
@proves(504, "gateway_stopped_maybe_billed")
async def test_504_the_gateway_stopped_while_a_provider_had_the_call(harness, stop):
    r = await _stopped_in(harness, SlowAdapter(went_out=True), stop)
    assert expect(r, 504, "gateway_stopped_maybe_billed")["billed"] == "maybe"
    assert r.headers["x-inferroute-billed"] == "maybe" and r.headers["x-should-retry"] == "false"
    (row,) = harness.usage_rows
    assert (row["routing_decision"], row["cost_usd"], row["cost_status"]) == ("attempt:unanswered", None, "unknown")


@pytest.mark.asyncio
@proves(504, "gateway_stopped")
async def test_504_the_gateway_stopped_while_a_write_waited_for_postgres(harness, stop):
    key = await tenant(harness)
    feedback = FeedbackStore()
    feedback._db = database = SlowPostgres(statement_s=30)
    harness.set_state(feedback_store=feedback)
    write = asyncio.create_task(harness.request("POST", "/v1/feedback", key=key, json={"trace_id": "t1", "thumbs": "up"}))
    await until(lambda: database.acquire_timeouts)
    assert stop.end() == 0  # it waits for no provider, so the server ends it, a moment later
    write.cancel()
    r = await asyncio.wait_for(write, 5)
    expect(r, 504, "gateway_stopped")
    assert r.headers["x-inferroute-billed"] == "no" and r.headers["x-should-retry"] == "false"
    assert database.committed == []
