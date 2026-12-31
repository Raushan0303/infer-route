"""POST /v1/chat/completions with "stream": true, through the real app.

The client contract is OpenAI's chunk format: chat.completion.chunk objects,
a finish_reason, a usage chunk when stream_options.include_usage is set, and
data: [DONE]. Behind it, a stream keeps the same books as a plain call
(budget, quota, usage_log, metrics, the trace span), however it ends.
Fake adapters stand in for providers (tests/gateway/app_harness.py).
"""
import asyncio
import json

import pytest
from prometheus_client import REGISTRY

from app.adapters.errors import FailureKind, ProviderError
from app.adapters.stream_events import StreamEnd, StreamStart, TextDelta
from app.auth.keys import Limits
from app.budget.estimate import call_bound
from app.budget.ledger import to_nanos
from app.core.config import settings
from app.gateway.models import FunctionCall, InferRouteRequest, InferRouteUsage, ToolCall
from app.gateway.streaming import finishing_streams_done
from app.main import app
from app.observability.tracing import TracingContext
from app.observability.tracing_backend import NoopBackend
from app.rag.fencing import PREAMBLE
from app.rag.rag_service import RetrievedDocuments
from app.resilience.circuit_breaker import CircuitBreaker
from tests.fake_clock import FakeClock
from tests.gateway.app_harness import OPENAI_SHAPE, SONNET, STREAM_SHAPES, FakeAdapter, reply, until
from tests.gateway.test_budget_routes import capped_tenant, month_ledger


def sse_data(body: str) -> list:
    """The data payloads of an SSE body, in order: parsed JSON, or the string "[DONE]"."""
    payloads = []
    for event in body.split("\n\n"):
        if not event.strip():
            continue
        assert event.startswith("data: "), event
        data = event[len("data: "):]
        payloads.append(data if data == "[DONE]" else json.loads(data))
    return payloads


def content_of(payloads: list) -> str:
    return "".join(p["choices"][0]["delta"].get("content") or ""
                   for p in payloads if isinstance(p, dict) and p.get("choices"))


def broke_off(*events) -> list:
    """A provider stream: these events, then a 529 part-way."""
    return [StreamStart("msg_x", "claude-sonnet-5-5", usage=InferRouteUsage(input_tokens=1000, output_tokens=0)),
            *events, ProviderError("anthropic", FailureKind.PROVIDER, 529, "Overloaded", error_type="overloaded_error")]


# A prompt an estimate can be checked against by hand: 4,000 bytes of text at four a token, 4 tokens for the message,
# 3 for the opening of the reply.
PROMPT, PROMPT_ESTIMATE = "word" * 1000, 1000 + 4 + 3


def input_booked(shape: str, counted: int) -> int:
    """The input a stream that ended early is booked with: what the provider had counted, or the estimate."""
    return PROMPT_ESTIMATE if shape == OPENAI_SHAPE else counted


def counter(name: str, **labels) -> float:
    return REGISTRY.get_sample_value(name, labels) or 0.0


# ----------------------------------------------------------------------
# The wire format
# ----------------------------------------------------------------------

@pytest.mark.asyncio
async def test_a_stream_is_openai_chunks_ending_in_done(harness):
    harness.sonnet(reply(content="Hello world", id="msg_1"))
    r = await harness.chat(stream=True)
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    payloads = sse_data(r.text)
    assert payloads[-1] == "[DONE]"
    chunks = payloads[:-1]
    assert {c["object"] for c in chunks} == {"chat.completion.chunk"}
    assert {c["id"] for c in chunks} == {"msg_1"} and {c["model"] for c in chunks} == {"claude-sonnet-5-5"}
    assert len({c["created"] for c in chunks}) == 1
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant", "content": ""}
    assert content_of(chunks) == "Hello world"
    assert chunks[-1]["choices"][0] == {"index": 0, "delta": {}, "finish_reason": "stop"}
    assert all("usage" not in c and "x_routing" not in c for c in chunks)  # not asked for


@pytest.mark.asyncio
async def test_include_usage_ends_with_a_usage_chunk_carrying_cost_and_routing(harness):
    usage = InferRouteUsage(input_tokens=12_000, output_tokens=800, cache_read_tokens=10_000)
    harness.sonnet(reply(content="ok", usage=usage))
    r = await harness.chat(stream=True, stream_options={"include_usage": True})
    payloads = sse_data(r.text)
    *content_chunks, usage_chunk, done = payloads
    assert done == "[DONE]"
    assert all(c["usage"] is None for c in content_chunks)  # OpenAI's null on every other chunk
    assert usage_chunk["choices"] == []
    assert usage_chunk["usage"] == {
        "prompt_tokens": 12_000, "completion_tokens": 800, "total_tokens": 12_800,
        "prompt_tokens_details": {"cached_tokens": 10_000, "cache_write_tokens": 0}}
    # Sonnet 5.5: 2,000 uncached at $2, 10,000 cache reads at $0.10, 800 out at $10 (per 1M).
    assert usage_chunk["cost_usd"] == pytest.approx((2_000 * 2.0 + 10_000 * 0.10 + 800 * 10.0) / 1e6)
    routing = usage_chunk["x_routing"]
    assert (routing["provider"], routing["model"], routing["cost_status"]) == ("anthropic", "claude-sonnet-5-5",
                                                                              "priced")
    assert routing["cache_status"] == "bypass" and routing["time_to_first_token_ms"] >= 0


@pytest.mark.asyncio
async def test_tool_calls_stream_the_openai_way(harness):
    call = ToolCall(id="toolu_1", function=FunctionCall(name="get_weather", arguments='{"city": "Paris"}'))
    harness.sonnet(reply(content=None, tool_calls=[call], finish_reason="tool_calls"))
    payloads = sse_data((await harness.chat(stream=True)).text)
    pieces = [p["choices"][0]["delta"]["tool_calls"][0] for p in payloads[:-1] if "tool_calls" in p["choices"][0]["delta"]]
    assert pieces[0] == {"index": 0, "id": "toolu_1", "type": "function",
                         "function": {"name": "get_weather", "arguments": ""}}
    assert all(set(p) == {"index", "function"} and set(p["function"]) == {"arguments"} for p in pieces[1:])
    assert json.loads("".join(p["function"]["arguments"] for p in pieces[1:])) == {"city": "Paris"}
    assert payloads[-2]["choices"][0]["finish_reason"] == "tool_calls"


@pytest.mark.asyncio
async def test_a_refusal_ends_with_content_filter(harness):
    harness.sonnet(reply(content=None, refusal="Not this one.", finish_reason="content_filter"))
    payloads = sse_data((await harness.chat(stream=True)).text)
    assert {"refusal": "Not this one."} in [p["choices"][0]["delta"] for p in payloads[:-1]]
    assert payloads[-2]["choices"][0]["finish_reason"] == "content_filter"


@pytest.mark.asyncio
async def test_stream_options_are_checked_like_every_other_field(harness):
    harness.sonnet()
    r = await harness.chat(stream=True, stream_options={"include_usage": True, "frobnicate": 1})
    assert r.status_code == 400
    assert (r.json()["error"]["code"], r.json()["error"]["param"]) == ("unsupported_parameter",
                                                                       "stream_options.frobnicate")


# ----------------------------------------------------------------------
# Failures: before the first byte, a status; after it, an error event
# ----------------------------------------------------------------------

@pytest.mark.asyncio
async def test_failover_happens_before_the_first_byte(harness):
    down = FakeAdapter(ProviderError("anthropic", FailureKind.PROVIDER, 529, "Overloaded"))
    up = FakeAdapter(reply(content="from the second", provider="anthropic-2"))
    harness.providers(anthropic=(*SONNET, down), **{"anthropic-2": (*SONNET, up)})
    r = await harness.chat(stream=True, stream_options={"include_usage": True})
    payloads = sse_data(r.text)
    assert r.status_code == 200 and content_of(payloads[:-1]) == "from the second"
    assert payloads[-2]["x_routing"]["provider"] == "anthropic-2"
    assert len(down.requests) == 1 and len(up.requests) == 1


@pytest.mark.asyncio
async def test_a_callers_error_before_the_first_byte_keeps_its_status(harness):
    harness.sonnet(ProviderError("anthropic", FailureKind.CALLER, 400, "messages: bad tool schema",
                                 error_type="invalid_request_error"))
    r = await harness.chat(stream=True)
    assert r.status_code == 400 and r.headers["content-type"].startswith("application/json")
    assert r.json()["error"]["message"] == "messages: bad tool schema"


@pytest.mark.asyncio
async def test_every_provider_rate_limited_is_a_429_with_retry_after_in_seconds(harness):
    harness.sonnet(ProviderError("anthropic", FailureKind.RATE_LIMITED, 429, "slow down", retry_after_s=3.2))
    r = await harness.chat(stream=True)
    assert r.status_code == 429 and r.headers["retry-after"] == "4"


@pytest.mark.asyncio
async def test_an_error_after_the_first_byte_is_an_error_event_and_no_done(harness):
    adapter = harness.sonnet(broke_off(TextDelta("par")))
    breaker = app.state.routing_service._circuit_breakers["anthropic"]
    r = await harness.chat(stream=True, stream_options={"include_usage": True})
    assert r.status_code == 200
    payloads = sse_data(r.text)
    assert "[DONE]" not in payloads
    assert content_of(payloads[:-1]) == "par"
    error = payloads[-1]["error"]
    # Changed on purpose (package 6): the code and the error object say the cut-off reply may be billed.
    assert (error["type"], error["code"], error["provider"], error["billed"]) == \
        ("server_error", "stream_cut_off_maybe_billed", "anthropic", "maybe")
    assert "stopped part-way" in error["message"]
    assert breaker._failure_count == 1  # the provider failed: its breaker hears of it
    assert adapter.open_streams == 0


@pytest.mark.asyncio
async def test_a_reply_that_must_not_be_used_ends_the_stream_with_its_own_code_and_spares_the_breaker(harness):
    unusable = ProviderError.unusable_reply("anthropic", "the reply broke the strict JSON schema it was asked for",
                                            code="schema_validation_failed")
    harness.sonnet([*broke_off(TextDelta("par"))[:-1], unusable])
    breaker = app.state.routing_service._circuit_breakers["anthropic"]
    r = await harness.chat(stream=True)
    error = sse_data(r.text)[-1]["error"]
    assert (error["type"], error["code"], error["provider"]) == ("server_error", "schema_validation_failed",
                                                                 "anthropic")
    # The provider is up and answered, as a plain call's failover treats it.
    assert breaker._failure_count == 0


# ----------------------------------------------------------------------
# The books: usage_log, quota, metrics, budget
# ----------------------------------------------------------------------

@pytest.mark.asyncio
@pytest.mark.parametrize("shape", STREAM_SHAPES)
async def test_a_finished_stream_is_logged_counted_and_metered(harness, shape):
    harness.sonnet(reply(content="ok", usage=InferRouteUsage(input_tokens=1500, output_tokens=40,
                                                             cache_write_tokens=500)), shape=shape)
    quota = harness.quotas()
    r = await harness.chat(stream=True, stream_options={"include_usage": True})
    row = harness.usage_rows[0]
    tenant_id = row["tenant_id"]
    labels = {"tenant_id": tenant_id, "model": "claude-sonnet-5-5"}
    before = {name: counter(name, **labels) for name in (
        "inferroute_input_tokens_total", "inferroute_output_tokens_total",
        "inferroute_cache_write_tokens_total", "inferroute_cost_usd_total")}
    cost = sse_data(r.text)[-2]["cost_usd"]
    assert (row["routing_decision"], row["finish_reason"], row["cost_usd"]) == ("stream", "stop", cost)
    assert (row["input_tokens"], row["output_tokens"], row["cache_write_tokens"]) == (1500, 40, 500)
    assert row["trace_id"] == r.headers["x-trace-id"]
    status = await quota.check(tenant_id)
    assert status.daily_remaining == settings.quota_daily_token_limit - 1540

    await harness.chat(stream=True)  # the same again: the counters move by one call's usage
    assert counter("inferroute_input_tokens_total", **labels) - before["inferroute_input_tokens_total"] == 1500
    assert counter("inferroute_output_tokens_total", **labels) - before["inferroute_output_tokens_total"] == 40
    assert counter("inferroute_cache_write_tokens_total", **labels) - before[
        "inferroute_cache_write_tokens_total"] == 500
    assert counter("inferroute_cost_usd_total", **labels) - before["inferroute_cost_usd_total"] == pytest.approx(cost)


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", STREAM_SHAPES)
async def test_a_stream_that_broke_off_is_logged_with_an_estimated_cost(harness, shape):
    # Changed on purpose: the row used to say NULL, so a stream that broke off
    # cost an uncapped tenant nothing although its input was billed.
    harness.sonnet(broke_off(TextDelta("par")), shape=shape)
    quota = harness.quotas()
    await harness.chat(stream=True, messages=[{"role": "user", "content": PROMPT}])
    row = harness.usage_rows[0]
    assert (row["routing_decision"], row["finish_reason"]) == ("stream:upstream_error", None)
    expected_input = input_booked(shape, counted=1000)
    assert row["input_tokens"] == expected_input  # OpenAI's shape was booked with 0
    # 3 bytes sent at the budget's 2 bytes per token: 2 output tokens, at least.
    assert row["output_tokens"] == 2
    assert row["cost_usd"] == pytest.approx((expected_input * 2.00 + 2 * 10.00) / 1e6)
    assert row["cost_status"] == "estimated"
    # The token quota counts the same tokens as the row.
    assert await quota.used(row["tenant_id"]) == (expected_input + 2, expected_input + 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", STREAM_SHAPES)
async def test_a_stream_finished_without_usage_is_booked_with_an_estimate_of_its_input(harness, shape):
    # A server that ignores stream_options: the reply is whole, and its token counts are zeros, not facts.
    whole = reply(content="done", usage=InferRouteUsage(input_tokens=0, output_tokens=0))
    start = StreamStart("msg_n", "claude-sonnet-5-5", usage=InferRouteUsage(input_tokens=1000, output_tokens=0))
    harness.sonnet([start, TextDelta("done"), StreamEnd(whole, usage_reported=False)], shape=shape)
    await harness.chat(stream=True, messages=[{"role": "user", "content": PROMPT}])
    [row] = harness.usage_rows
    assert (row["routing_decision"], row["cost_status"]) == ("stream", "estimated")
    assert (row["input_tokens"], row["output_tokens"]) == (input_booked(shape, counted=1000), 2)


@pytest.mark.asyncio
async def test_the_input_estimate_counts_the_context_retrieval_added(harness):
    # The provider is sent, and bills, more than the caller wrote.
    class Rag:
        async def query_with_usage(self, tenant_id, namespace, query, top_k=3):
            return RetrievedDocuments([{"content": PROMPT, "doc_id": "d1", "score": 0.9, "source": "atlas"}],
                                      embedding_call=None)

    adapter = harness.sonnet(broke_off(TextDelta("par")), shape=OPENAI_SHAPE)
    harness.set_state(rag_service=Rag())
    await harness.chat(stream=True, namespace="geo")
    [row] = harness.usage_rows
    sent = adapter.requests[0].messages[0].content
    assert row["input_tokens"] == pytest.approx(len(sent.encode()) / 4, abs=30) and row["input_tokens"] > 1000


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", STREAM_SHAPES)
async def test_an_uncapped_tenant_is_charged_the_estimate_of_a_stream_it_left(harness, shape):
    harness.sonnet(broke_off(TextDelta("par")), shape=shape)
    harness.keys_mode()
    harness.budgets()
    api_key = await harness.issue("acme")  # no USD cap: counted, not capped
    r = await harness.request("POST", "/v1/chat/completions", key=api_key, json={
        "model": "claude-sonnet-5-5", "messages": [{"role": "user", "content": PROMPT}], "stream": True})
    assert r.status_code == 200
    spent, reserved = await month_ledger(harness)
    assert (spent, reserved) == (to_nanos((input_booked(shape, counted=1000) * 2.00 + 2 * 10.00) / 1e6), 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", STREAM_SHAPES)
async def test_a_capped_tenant_whose_stream_broke_off_is_charged_its_reservation(harness, shape):
    harness.sonnet(broke_off(TextDelta("par")), shape=shape)
    api_key = await capped_tenant(harness, monthly_usd=5.0)
    body = {"model": "claude-sonnet-5-5", "messages": [{"role": "user", "content": "hi"}], "stream": True,
            "max_tokens": 1000}
    r = await harness.request("POST", "/v1/chat/completions", key=api_key, json=body)
    assert r.status_code == 200
    bound = call_bound(InferRouteRequest.model_validate(body), app.state.registry.get_all(),
                       bytes_per_token=settings.budget_bytes_per_token,
                       tokens_per_image=settings.budget_tokens_per_image,
                       assumed_output_tokens=settings.budget_assumed_output_tokens)
    # The output (thinking included) is never reported for a broken stream, so
    # the cap holds only if the whole reservation is charged.
    assert await month_ledger(harness) == (to_nanos(bound.usd, round_up=True), 0)


@pytest.mark.asyncio
async def test_a_stalled_provider_takes_the_bound_of_a_few_streams_and_nothing_from_the_calls_after_them(harness):
    """One word, and then silence: what it bills is not known, so the cap is charged the most it may be. A silent
    test stream let everybody back in after 5 s, and each paid that again (ROUTE-N1)."""
    clock, given_up, silent = FakeClock(), asyncio.Event(), asyncio.Event()
    start = StreamStart("msg_x", "claude-sonnet-5-5", usage=InferRouteUsage(input_tokens=10, output_tokens=0))
    stalled = ProviderError.no_answer("anthropic", "said nothing for 240 s", model="claude-sonnet-5-5")
    adapter = harness.sonnet(*[[start, TextDelta("The"), given_up, stalled]] * 5, [start, TextDelta("The"), silent, stalled])
    breaker = CircuitBreaker("anthropic", failure_threshold=5, cooldown_seconds=15, half_open_max_calls=1, clock=clock)
    app.state.routing_service.register_circuit_breaker("anthropic", breaker)
    harness.keys_mode()
    harness.budgets()
    keys = []
    for tenant in ("acme", "beta"):
        await harness.keys.set_tenant_limits(tenant, Limits(monthly_usd=5.0))
        keys.append(await harness.issue(tenant))
    body = {"model": "claude-sonnet-5-5", "messages": [{"role": "user", "content": "hi"}], "stream": True,
            "max_tokens": 1000}
    bound = to_nanos(call_bound(InferRouteRequest.model_validate(body), app.state.registry.get_all(),
                                bytes_per_token=settings.budget_bytes_per_token,
                                tokens_per_image=settings.budget_tokens_per_image,
                                assumed_output_tokens=settings.budget_assumed_output_tokens).usd, round_up=True)

    async def call(number: int) -> int:
        return (await harness.request("POST", "/v1/chat/completions", key=keys[number % 2], json=body)).status_code

    first = [asyncio.create_task(call(number)) for number in range(5)]
    await until(lambda: len(given_up._waiters) == 5)
    clock.advance(240)
    given_up.set()
    assert await asyncio.gather(*first) == [200] * 5
    clock.advance(15)
    test = asyncio.create_task(call(5))
    await until(lambda: silent._waiters)  # it has said its word, and the gateway waits for more
    for number in range(40):
        clock.advance(3)
        assert await call(number) == 503
    silent.set()
    await test
    assert len(adapter.requests) == 6
    assert await month_ledger(harness) == (3 * bound, 0)  # its three of the five, and none of the 20 refused


@pytest.mark.asyncio
async def test_a_capped_tenant_refused_before_the_stream_gets_a_402_not_a_stream(harness):
    adapter = harness.sonnet()
    api_key = await capped_tenant(harness, monthly_usd=0.0001)
    r = await harness.chat(api_key, stream=True, max_tokens=4000)
    assert r.status_code == 402 and r.json()["error"]["code"] == "budget_exceeded"
    assert not adapter.requests


# ----------------------------------------------------------------------
# The client goes away mid-stream
# ----------------------------------------------------------------------

def _scope(spec_version: str, headers: list[tuple[bytes, bytes]]) -> dict:
    return {"type": "http", "asgi": {"version": "3.0", "spec_version": spec_version}, "http_version": "1.1",
            "method": "POST", "scheme": "http", "path": "/v1/chat/completions",
            "raw_path": b"/v1/chat/completions", "query_string": b"", "root_path": "",
            "headers": [(b"host", b"test"), (b"content-type", b"application/json"), *headers],
            "client": ("127.0.0.1", 50000), "server": ("127.0.0.1", 8070)}


async def leave_after(body: dict, chunks: int, *, spec_version: str, headers=()) -> list[bytes]:
    """Drive the app by hand, as uvicorn does, and leave once `chunks` SSE chunks have arrived.

    spec_version 2.3 (what uvicorn reports): the server sends http.disconnect.
    2.4: the next send to the gone client raises OSError, and while the
    provider is silent the next one is a keep-alive. Either way the
    request must end then, not when something times out.
    """
    payload, received, gone = json.dumps(body).encode(), [], asyncio.Event()
    asked = False

    async def receive():
        nonlocal asked
        if not asked:
            asked = True
            return {"type": "http.request", "body": payload, "more_body": False}
        await gone.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if gone.is_set():
            raise OSError("the client went away")
        if message["type"] == "http.response.body" and message.get("body"):
            received.append(message["body"])
            if b"".join(received).count(b"data: ") >= chunks:  # chunks that waited come in one write
                gone.set()

    try:
        await asyncio.wait_for(app(_scope(spec_version, list(headers)), receive, send), timeout=5)
    except TimeoutError:
        pytest.fail("the request kept running after its client left")
    except Exception:
        pass  # the server's own disconnect error (OSError, ClientDisconnect)
    return received


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", STREAM_SHAPES)
@pytest.mark.parametrize("spec_version", ["2.3", "2.4"])
async def test_a_client_that_leaves_mid_stream_settles_the_stream(harness, spec_version, shape, monkeypatch):
    # With finish_after_client_leaves off (package 6), as every stream was before: the provider's stream is
    # closed when the client leaves, and the call is charged an estimate.
    monkeypatch.setattr(settings, "finish_after_client_leaves", False)
    monkeypatch.setattr(settings, "stream_keepalive_s", 0.1)
    still_writing = asyncio.Event()  # never set: the provider is still generating when the client leaves
    adapter = harness.sonnet([StreamStart("msg_y", "claude-sonnet-5-5",
                                          usage=InferRouteUsage(input_tokens=700, output_tokens=0)),
                              TextDelta("Hel"), TextDelta("lo"), TextDelta(" wor"), still_writing, TextDelta("ld")],
                             shape=shape)
    api_key = await capped_tenant(harness, monthly_usd=5.0)
    body = {"model": "claude-sonnet-5-5", "messages": [{"role": "user", "content": PROMPT}], "stream": True,
            "max_tokens": 1000}
    received = await leave_after(body, chunks=2, spec_version=spec_version,
                                 headers=[(b"authorization", f"Bearer {api_key}".encode())])
    assert b"Hel" in b"".join(received)
    assert adapter.open_streams == 0  # the provider's stream was closed, not left running
    assert app.state.registry.get_all()[0].in_flight == 0
    spent, reserved = await month_ledger(harness)
    assert reserved == 0 and spent > 0  # settled (at the reservation: the cost is only estimated), not left held
    row = harness.usage_rows[0]
    expected_input = input_booked(shape, counted=700)
    assert (row["routing_decision"], row["input_tokens"]) == ("stream:client_closed", expected_input)
    # "Hello" reached the client (5 bytes, so 3 tokens at least): the row has the floor estimate, not NULL.
    assert row["output_tokens"] >= 3
    assert row["cost_usd"] == pytest.approx((expected_input * 2.00 + row["output_tokens"] * 10.00) / 1e6)


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", STREAM_SHAPES)
@pytest.mark.parametrize("spec_version", ["2.3", "2.4"])
async def test_a_stream_whose_client_left_is_finished_and_billed_from_the_providers_usage(harness, spec_version,
                                                                                         shape, monkeypatch):
    # Package 6: the provider had the request and bills the whole reply whether anyone reads it, so the
    # gateway reads it to the end and bills what the provider reports, not an estimate from what was relayed.
    monkeypatch.setattr(settings, "stream_keepalive_s", 0.1)
    still_writing = asyncio.Event()
    finished = reply(content="Hello world", usage=InferRouteUsage(input_tokens=700, output_tokens=900))
    adapter = harness.sonnet([StreamStart("msg_y", "claude-sonnet-5-5",
                                          usage=InferRouteUsage(input_tokens=700, output_tokens=0)),
                              TextDelta("Hel"), TextDelta("lo"), still_writing, TextDelta(" world"),
                              StreamEnd(finished)], shape=shape)
    api_key = await capped_tenant(harness, monthly_usd=5.0)
    body = {"model": "claude-sonnet-5-5", "messages": [{"role": "user", "content": "hi"}], "stream": True,
            "max_tokens": 1000}
    received = await leave_after(body, chunks=2, spec_version=spec_version,
                                 headers=[(b"authorization", f"Bearer {api_key}".encode())])
    assert b"Hel" in b"".join(received)
    assert adapter.open_streams == 1 and harness.usage_rows == []  # still being written, and not settled yet
    still_writing.set()
    await finishing_streams_done(timeout_s=5)
    assert adapter.open_streams == 0
    [row] = harness.usage_rows
    assert (row["routing_decision"], row["cost_status"]) == ("stream:client_closed", "priced")
    assert (row["input_tokens"], row["output_tokens"]) == (700, 900)  # the provider's own count
    assert row["cost_usd"] == pytest.approx((700 * 2.00 + 900 * 10.00) / 1e6)
    spent, reserved = await month_ledger(harness)
    assert reserved == 0 and spent > 0


# ----------------------------------------------------------------------
# Tracing and RAG
# ----------------------------------------------------------------------

@pytest.mark.asyncio
async def test_the_stream_ends_its_trace_span_once_with_its_cost(harness):
    tracing = TracingContext(backend=NoopBackend())
    ended = []
    real_end = tracing.end_span
    tracing.end_span = lambda span: (ended.append(span), real_end(span))
    harness.set_state(tracing_ctx=tracing)
    harness.sonnet(reply(content="ok", usage=InferRouteUsage(input_tokens=1000, output_tokens=100,
                                                             cache_read_tokens=400)))
    r = await harness.chat(stream=True)
    assert r.status_code == 200
    assert len(ended) == 1
    span = ended[0]
    assert span.trace_id == r.headers["x-trace-id"]
    assert (span.input_tokens, span.output_tokens, span.cache_read_tokens) == (1000, 100, 400)
    assert span.cost == pytest.approx((600 * 2.0 + 400 * 0.10 + 100 * 10.0) / 1e6)
    assert span.cost_status == "priced" and span.routing_decision == "stream"


@pytest.mark.asyncio
async def test_a_stream_gets_the_rag_context_a_plain_call_gets(harness):
    class Rag:
        async def query_with_usage(self, tenant_id, namespace, query, top_k=3):
            return RetrievedDocuments([{"content": "Paris is in France.", "doc_id": "d1", "score": 0.9,
                                        "source": "atlas"}], embedding_call=None)

    adapter = harness.sonnet()
    harness.set_state(rag_service=Rag())
    await harness.chat(stream=True, namespace="geo")
    assert adapter.requests[0].messages[-1].content.startswith(PREAMBLE)
    assert "Paris is in France." in adapter.requests[0].messages[-1].content


@pytest.mark.asyncio
async def test_a_key_may_stream_only_its_allowed_models(harness):
    adapter = harness.sonnet()
    harness.keys_mode()
    api_key = await harness.issue("acme", allowed_models=["claude-haiku-*"])
    r = await harness.chat(api_key, stream=True)
    assert r.status_code == 403 and r.json()["error"]["code"] == "model_not_allowed"
    assert not adapter.requests
