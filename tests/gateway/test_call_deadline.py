"""A call's deadline, and the client that leaves (package 6: RR-3, PERF-11).

Before, each failover attempt had its own 120 s read timeout and nothing
bounded a call as a whole: a pinned model with two slow providers could run
for four minutes, and an "auto" one for longer. The gateway never noticed a
client that went away, so it went on working for nobody, whatever it had
sent. Now one deadline (300 s, or X-Request-Timeout) covers every attempt;
a client that leaves before anything went out cancels the call (free), and
one that leaves after it is finished and billed from the provider's usage.
"""
import asyncio
import json
import time

import httpx
import pytest
from prometheus_client import REGISTRY

from app.adapters.openai import OpenAIAdapter
from app.auth.keys import Limits
from app.budget.ledger import budget_scopes
from app.core.config import settings
from app.gateway.billing_signal import BILLED_HEADER
from app.gateway.models import InferRouteMessage, InferRouteRequest, InferRouteUsage
from app.gateway.tenancy import tenant_id_for_name
from app.main import app
from app.resilience.billable_attempts import report_cancelled_attempt
from app.resilience.call_progress import request_went_out
from tests.adapters.loopback_server import Held, answer, loopback
from tests.gateway.app_harness import FakeAdapter, reply

SONNET = ("claude-sonnet-5-5", ("claude-*",))


def counted(name: str, **labels) -> float:
    return REGISTRY.get_sample_value(name, labels) or 0.0
GPT_4O = ("gpt-4o", ("gpt-4o*",))
CHAT = {"model": "claude-sonnet-5-5", "max_tokens": 50, "messages": [{"role": "user", "content": "hi"}]}


class SlowAdapter:
    """A provider that takes until `release` is set to answer.

    went_out: the request reaches the provider at once (as an Exchange
    reports a real one), so a cancel after it is charged, as a real
    adapter's is (report_cancelled_attempt). Otherwise it is still waiting
    to go out (for a pooled connection, say), and a cancel costs nothing.
    """

    def __init__(self, answer=None, *, went_out: bool):
        self.answer = answer or reply()
        self.went_out = went_out
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.cancelled = False
        self.requests = []

    async def complete(self, request, extra_headers=None):
        self.requests.append(request)
        if self.went_out:
            request_went_out()
        self.started.set()
        try:
            await self.release.wait()
        except asyncio.CancelledError:
            self.cancelled = True
            if self.went_out:
                report_cancelled_attempt("anthropic", request.model)
            raise
        return self.answer

    async def stream(self, request, extra_headers=None):
        self.requests.append(request)
        self.started.set()
        await self.release.wait()
        yield  # never reached in these tests

    async def close(self):
        pass


async def _capped(harness) -> str:
    harness.keys_mode()
    harness.budgets()
    harness.quotas()
    await harness.keys.set_tenant_limits("acme", Limits(monthly_usd=5.0, daily_tokens=1_000_000))
    return await harness.issue("acme")


async def _month(harness) -> tuple[int, int]:
    scope = budget_scopes(tenant_id_for_name("acme"), None, tenant_monthly_usd=None, tenant_daily_usd=None)[0]
    spent, reserved = await harness.redis.hmget(scope.ledger_key, ["spent", "reserved"])
    return int(spent or 0), int(reserved or 0)


async def _call_and_leave(key: str, body: dict, leave: asyncio.Event) -> list[dict]:
    """POST `body` straight to the ASGI app, and close the connection once `leave` is set: what the app sent."""
    raw = json.dumps(body).encode()
    delivered = False
    sent: list[dict] = []

    async def receive():
        nonlocal delivered
        if not delivered:
            delivered = True
            return {"type": "http.request", "body": raw, "more_body": False}
        await leave.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1",
             "method": "POST", "scheme": "http", "path": "/v1/chat/completions",
             "raw_path": b"/v1/chat/completions", "query_string": b"", "root_path": "",
             "headers": [(b"host", b"test"), (b"content-type", b"application/json"),
                         (b"content-length", str(len(raw)).encode()), (b"authorization", f"Bearer {key}".encode())],
             "client": ("127.0.0.1", 50000), "server": ("127.0.0.1", 8070)}
    async with asyncio.timeout(10):
        await app(scope, receive, send)
    return sent


@pytest.mark.parametrize("value", ["abc", "0", "-5", "nan", "inf", "", "1801"])
@pytest.mark.asyncio
async def test_a_bad_request_timeout_header_is_the_callers_400_and_nothing_is_held(harness, value):
    key = await _capped(harness)
    adapter = harness.sonnet()
    r = await harness.chat(key, max_tokens=50, headers={"X-Request-Timeout": value})
    assert r.status_code == 400
    error = r.json()["error"]
    assert (error["code"], error["param"]) == ("invalid_value", "X-Request-Timeout")
    assert "1800" in error["message"]  # the most a caller may ask for
    assert adapter.requests == [] and await _month(harness) == (0, 0)


@pytest.mark.asyncio
async def test_a_call_may_ask_for_a_longer_deadline_up_to_the_most_allowed(harness):
    harness.open_mode()
    harness.sonnet()
    r = await harness.chat(max_tokens=50, headers={"X-Request-Timeout": "1800"})
    assert r.status_code == 200


@pytest.mark.asyncio
async def test_the_deadline_bounds_every_failover_attempt_together(harness):
    # The first provider fails at once, the second hangs: the call ends at the deadline, not at
    # a fresh timeout per attempt. Nothing went out to the second, so it is billed no and a client may retry.
    harness.open_mode()
    first, second = FakeAdapter(Exception("down")), SlowAdapter(went_out=False)
    harness.providers(anthropic=(*SONNET, first), backup=(*SONNET, second))
    before = counted("inferroute_request_deadline_exceeded_total", billed="no")
    started = time.monotonic()
    r = await harness.chat(max_tokens=50, headers={"X-Request-Timeout": "0.3"})
    assert time.monotonic() - started < 2
    assert counted("inferroute_request_deadline_exceeded_total", billed="no") == before + 1
    assert (r.status_code, r.headers[BILLED_HEADER]) == (504, "no")
    assert r.json()["error"]["code"] == "request_deadline_exceeded"
    assert len(first.requests) == 1 and second.cancelled


@pytest.mark.asyncio
async def test_the_default_deadline_comes_from_the_setting(harness, monkeypatch):
    monkeypatch.setattr(settings, "request_deadline_s", 0.2)
    harness.open_mode()
    harness.providers(anthropic=(*SONNET, SlowAdapter(went_out=False)))
    r = await harness.chat(max_tokens=50)
    assert (r.status_code, r.json()["error"]["code"]) == (504, "request_deadline_exceeded")


@pytest.mark.parametrize("stream", [False, True], ids=["plain", "stream"])
@pytest.mark.asyncio
async def test_a_deadline_that_cuts_off_a_request_the_provider_had_is_maybe_billed_and_charged(harness, stream):
    # Against a real server: the adapter reads from the connection that the request went out.
    # A stream is held to the deadline until its reply starts, so one whose start never came is the same.
    async with loopback(lambda served, body: Held(30.0)) as server:
        adapter = OpenAIAdapter(base_url=f"{server.url}/v1", api_key="sk-test")
        harness.providers(openai=(*GPT_4O, adapter))
        key = await _capped(harness)
        try:
            r = await harness.chat(key, model="gpt-4o", max_tokens=50, stream=stream,
                                   headers={"X-Request-Timeout": "0.5"})
        finally:
            await adapter.close()
    assert (r.status_code, r.headers[BILLED_HEADER]) == (504, "maybe")
    error = r.json()["error"]
    assert (error["code"], error["billed"]) == ("upstream_timeout_maybe_billed", "maybe")
    assert "X-Request-Timeout" in error["message"]
    spent, reserved = await _month(harness)
    assert spent > 0 and reserved == 0  # charged the attempt's bound, as any unanswered attempt
    assert [row["routing_decision"] for row in harness.usage_rows] == ["attempt:unanswered"]


@pytest.mark.asyncio
async def test_a_stream_that_does_not_start_within_the_deadline_is_a_504(harness):
    harness.open_mode()
    harness.providers(anthropic=(*SONNET, SlowAdapter(went_out=False)))
    r = await harness.chat(max_tokens=50, stream=True, headers={"X-Request-Timeout": "0.2"})
    assert (r.status_code, r.json()["error"]["code"]) == (504, "request_deadline_exceeded")
    assert "stream's start" in r.json()["error"]["message"]


@pytest.mark.asyncio
async def test_a_client_that_leaves_before_anything_went_out_cancels_the_call_for_free(harness):
    key = await _capped(harness)
    adapter = SlowAdapter(went_out=False)  # still waiting to go out
    harness.providers(anthropic=(*SONNET, adapter))
    leave = asyncio.Event()
    before = counted("inferroute_client_disconnects_total", outcome="cancelled")
    call = asyncio.ensure_future(_call_and_leave(key, CHAT, leave))
    await asyncio.wait_for(adapter.started.wait(), 5)
    leave.set()
    sent = await call
    assert adapter.cancelled
    assert counted("inferroute_client_disconnects_total", outcome="cancelled") == before + 1
    assert sent[0]["status"] == 499
    assert json.loads(sent[1]["body"])["error"]["code"] == "client_closed_request"
    assert harness.usage_rows == [] and await _month(harness) == (0, 0)  # nothing went out: nothing billed


@pytest.mark.asyncio
async def test_a_client_that_leaves_after_the_request_went_out_gets_its_call_finished_and_billed_exactly(harness):
    key = await _capped(harness)
    adapter = SlowAdapter(reply(usage=InferRouteUsage(input_tokens=1000, output_tokens=200)), went_out=True)
    harness.providers(anthropic=(*SONNET, adapter))
    leave = asyncio.Event()
    before = counted("inferroute_client_disconnects_total", outcome="finished")
    call = asyncio.ensure_future(_call_and_leave(key, CHAT, leave))
    await asyncio.wait_for(adapter.started.wait(), 5)
    leave.set()
    await asyncio.sleep(0.05)  # the gateway has seen the client go
    assert counted("inferroute_client_disconnects_total", outcome="finished") == before + 1
    assert not call.done() and not adapter.cancelled  # still waiting for the provider: not cancelled
    adapter.release.set()
    sent = await call
    assert sent[0]["status"] == 200  # written for nobody: the client is gone
    [row] = harness.usage_rows
    assert (row["routing_decision"], row["cost_status"]) == ("direct", "priced")  # its real cost, not a bound
    assert (row["input_tokens"], row["output_tokens"]) == (1000, 200)
    spent, reserved = await _month(harness)
    assert spent > 0 and reserved == 0


@pytest.mark.asyncio
async def test_a_call_finished_after_its_client_left_is_still_bounded_by_its_deadline(harness, monkeypatch):
    monkeypatch.setattr(settings, "request_deadline_s", 0.3)
    key = await _capped(harness)
    adapter = SlowAdapter(went_out=True)  # never answers
    harness.providers(anthropic=(*SONNET, adapter))
    leave = asyncio.Event()
    call = asyncio.ensure_future(_call_and_leave(key, CHAT, leave))
    await asyncio.wait_for(adapter.started.wait(), 5)  # one that left before this would cancel the call for free
    leave.set()
    sent = await call
    assert adapter.cancelled and sent[0]["status"] == 504
    assert [row["routing_decision"] for row in harness.usage_rows] == ["attempt:unanswered"]


def test_the_classifier_gives_up_quickly_so_auto_calls_fall_back_to_the_heuristic(monkeypatch):
    from app import main
    monkeypatch.setattr(settings, "groq_api_key", "gsk-test")
    monkeypatch.setattr(settings, "classifier_timeout_s", 1.5)
    adapter = main._classifier_adapter()
    timeout = adapter._client.timeout
    assert (timeout.connect, timeout.read) == (1.5, 1.5)
    monkeypatch.setattr(settings, "groq_api_key", "")
    assert main._classifier_adapter() is None


def test_each_provider_adapter_gets_its_timeouts_from_the_settings(monkeypatch):
    from app import main
    monkeypatch.setattr(settings, "upstream_connect_timeout_s", 4.0)
    monkeypatch.setattr(settings, "upstream_read_timeout_s", 90.0)
    monkeypatch.setattr(settings, "upstream_read_timeouts", "openai=300,openai/o3*=900")
    options = main._timeouts("openai")
    assert (options["connect_timeout"], options["read_timeout"]) == (4.0, 90.0)
    assert options["read_timeouts"].for_model("o3-mini") == 900
    assert options["read_timeouts"].for_model("gpt-4o") == 300
    assert main._timeouts("anthropic")["read_timeouts"].for_model("claude-sonnet-5-5") == 90.0


@pytest.mark.asyncio
async def test_an_openai_call_waits_its_models_read_timeout(monkeypatch):
    from app.resilience.timeouts import ReadTimeouts
    seen = []

    def server(request: httpx.Request) -> httpx.Response:
        seen.append((json.loads(request.content)["model"], request.extensions["timeout"]["read"]))
        return httpx.Response(200, json={"id": "c", "model": "x", "usage": {"prompt_tokens": 1, "completion_tokens": 1},
                                         "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"},
                                                      "finish_reason": "stop"}]})

    adapter = OpenAIAdapter(base_url="https://api.openai.test/v1", api_key="sk", transport=httpx.MockTransport(server),
                            read_timeouts=ReadTimeouts(default_s=120.0, by_model=(("o3*", 900.0),)))
    for model in ("o3-mini", "gpt-4o"):
        await adapter.complete(InferRouteRequest(model=model, messages=[InferRouteMessage(role="user", content="hi")]))
    await adapter.close()
    assert seen == [("o3-mini", 900.0), ("gpt-4o", 120.0)]


@pytest.mark.asyncio
async def test_a_claude_call_waits_its_models_read_timeout():
    import httpx2

    from app.adapters.anthropic import AnthropicAdapter
    from app.resilience.timeouts import ReadTimeouts
    from tests.adapters.anthropic_fake import message, sse_response, text

    seen = []

    def server(request: httpx2.Request) -> httpx2.Response:
        seen.append(request.extensions["timeout"]["read"])
        return sse_response(message(text("ok")))

    adapter = AnthropicAdapter("https://api.anthropic.test/v1", "sk-ant-test",
                               http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(server)),
                               read_timeouts=ReadTimeouts(default_s=120.0, by_model=(("claude-opus-*", 600.0),)))
    for model in ("claude-opus-5-5", "claude-sonnet-5-5"):
        await adapter.complete(InferRouteRequest(model=model, max_tokens=10,
                                                 messages=[InferRouteMessage(role="user", content="hi")]))
    assert seen == [600.0, 120.0]


@pytest.mark.asyncio
async def test_a_real_request_that_went_out_is_finished_when_its_client_leaves(harness):
    # The adapter's connection says when the request went out (app/adapters/exchange.py): no fake marks it here.
    finished = {"id": "chatcmpl-1", "object": "chat.completion", "model": "gpt-4o",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2}}
    async with loopback(lambda served, body: Held(0.5, answer(finished))) as server:
        adapter = OpenAIAdapter(base_url=f"{server.url}/v1", api_key="sk-test")
        harness.providers(openai=(*GPT_4O, adapter))
        key = await _capped(harness)
        leave = asyncio.Event()
        try:
            call = asyncio.ensure_future(_call_and_leave(key, {**CHAT, "model": "gpt-4o"}, leave))
            async with asyncio.timeout(5):
                while not server.received:  # noqa: ASYNC110 - the loopback server keeps a list, with no event
                    await asyncio.sleep(0.01)
            leave.set()  # the server has the request and is working on it
            sent = await call
        finally:
            await adapter.close()
    assert sent[0]["status"] == 200
    [row] = harness.usage_rows
    assert (row["routing_decision"], row["cost_status"], row["input_tokens"]) == ("direct", "priced", 10)


@pytest.mark.asyncio
async def test_a_slow_classifier_holds_an_auto_call_no_longer_than_its_limit(harness, monkeypatch):
    # PERF-11: the LLM classifier runs in front of every "auto" call the heuristic cannot settle. Its
    # adapter's timeouts bound each wait for a byte, not the call: past classifier_timeout_s in all,
    # the heuristic's guess is used and the call goes on.
    monkeypatch.setattr(settings, "classifier_timeout_s", 0.2)
    harness.open_mode()
    harness.sonnet()

    async def stuck(request):
        await asyncio.sleep(30)

    monkeypatch.setattr(app.state.registry.strategy_instance, "classify_complexity", stuck, raising=False)
    started = time.monotonic()
    async with asyncio.timeout(5):
        r = await harness.chat(model="auto", max_tokens=50)
    assert r.status_code == 200 and time.monotonic() - started < 2


@pytest.mark.asyncio
async def test_a_watcher_that_cannot_read_the_client_still_leaves_the_deadline_a_504():
    # The client's channel failing to read (a server quirk) must not turn the deadline's 504 into a crash.
    from app.gateway.call_deadline import bounded_call
    from app.gateway.errors import GatewayError

    class Unreadable:
        async def receive(self):
            raise RuntimeError("the receive channel is gone")

    with pytest.raises(GatewayError) as caught:
        async with bounded_call(Unreadable(), 0.1):
            await asyncio.sleep(5)
    assert (caught.value.status, caught.value.code) == (504, "request_deadline_exceeded")


GPT_REPLY = {"id": "chatcmpl-1", "object": "chat.completion", "model": "gpt-4o",
             "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
             "usage": {"prompt_tokens": 10, "completion_tokens": 2}}
GPT_STREAM = (b'data: {"id":"c1","model":"gpt-4o","choices":[{"index":0,"delta":{"content":"ok"},'
              b'"finish_reason":"stop"}]}\n\n'
              b'data: {"id":"c1","model":"gpt-4o","choices":[],"usage":{"prompt_tokens":10,"completion_tokens":2}}\n\n'
              b"data: [DONE]\n\n")


@pytest.mark.parametrize("slow", ["breaker", "retry budget"])
@pytest.mark.parametrize("stream", [False, True], ids=["plain", "stream"])
@pytest.mark.asyncio
async def test_a_deadline_that_passes_after_the_reply_came_back_does_not_throw_the_paid_reply_away(
        harness, monkeypatch, stream, slow):
    # SK-P6-1: the provider answered at once, and the deadline passed while the gateway was still
    # doing its bookkeeping: recording the success with the breaker, or giving the retry-budget slot
    # back (RC1-P6-3), each standing in for any such wait. The reply was cut off and lost, and the
    # 504 said "nothing was sent", billed no, with nothing charged: a client told it may retry paid
    # twice. The reply in hand is now kept, served and charged.
    from app.resilience.breakers import Gate
    from app.resilience.retry_budget import RetryBudget

    if slow == "breaker":
        async def slow_success(self):
            await asyncio.sleep(1.0)

        monkeypatch.setattr(Gate, "succeeded", slow_success)
    else:
        release = RetryBudget.release

        async def slow_release(self):
            await asyncio.sleep(1.0)
            await release(self)

        monkeypatch.setattr(RetryBudget, "release", slow_release)

    def served(n, body):
        return answer(GPT_STREAM, "text/event-stream") if body.get("stream") else answer(GPT_REPLY)

    async with loopback(served) as server:
        adapter = OpenAIAdapter(base_url=f"{server.url}/v1", api_key="sk-test")
        harness.providers(openai=(*GPT_4O, adapter))
        key = await _capped(harness)
        try:
            r = await harness.chat(key, model="gpt-4o", max_tokens=50, stream=stream,
                                   headers={"X-Request-Timeout": "0.3"})
        finally:
            await adapter.close()
    assert r.status_code == 200, r.text
    assert len(server.received) == 1
    assert '"ok"' in r.text
    [row] = harness.usage_rows
    assert (row["routing_decision"], row["cost_status"]) == ("stream" if stream else "direct", "priced")
    spent, reserved = await _month(harness)
    assert spent > 0 and reserved == 0


@pytest.mark.asyncio
async def test_a_cut_after_a_request_went_out_is_never_billed_no_even_with_no_attempt_booked():
    # The floor under SK-P6-1: whatever lost track of an attempt, a request that went out may have
    # been billed, so the deadline's 504 says maybe (never "nothing was sent"), and a client does not
    # ask again and pay twice.
    from app.gateway.call_deadline import bounded_call
    from app.gateway.errors import GatewayError

    class Present:
        async def receive(self):
            await asyncio.sleep(30)

    with pytest.raises(GatewayError) as caught:
        async with bounded_call(Present(), 0.1):
            request_went_out()
            await asyncio.sleep(5)
    error = caught.value
    assert (error.status, error.code, error.billed) == (504, "upstream_timeout_maybe_billed", "maybe")
    assert "nothing was sent" not in str(error)


@pytest.mark.asyncio
async def test_a_client_gone_after_a_request_went_out_is_not_logged_as_billed_no(monkeypatch):
    # With finish_after_client_leaves off, a client that leaves cancels a call already sent: its
    # access line must not say "nothing was billed" when no attempt was booked for it.
    from app.gateway.call_deadline import bounded_call
    from app.gateway.errors import GatewayError

    monkeypatch.setattr(settings, "finish_after_client_leaves", False)

    class Leaves:
        async def receive(self):
            await asyncio.sleep(0.05)
            return {"type": "http.disconnect"}

    with pytest.raises(GatewayError) as caught:
        async with bounded_call(Leaves(), 5):
            request_went_out()
            await asyncio.sleep(5)
    assert (caught.value.status, caught.value.billed) == (499, "maybe")
    assert "may bill it" in str(caught.value) and "was billed" not in str(caught.value)


_OVERLOADED = b'{"error":{"message":"overloaded","type":"server_error","code":"overloaded"}}'
OVERLOADED_503 = (b"HTTP/1.1 503 Service Unavailable\r\ncontent-type: application/json\r\ncontent-length: "
                  + str(len(_OVERLOADED)).encode() + b"\r\n\r\n" + _OVERLOADED)


@pytest.mark.asyncio
async def test_a_cut_after_a_provider_answered_a_5xx_and_the_next_had_sent_nothing_is_billed_no(harness):
    # RC1-P6-2: provider A had the request and answered a plain 503, which bills nothing; the call
    # failed over to B, still waiting to send when the deadline passed. Nothing was billed, but the
    # floor read "a request went out" and said maybe, with x-should-retry: false, so meshloop paused
    # or failed a run it could have retried for free. The floor now counts only requests still in
    # doubt: an error status cleared A's.
    harness.open_mode()
    async with loopback(lambda served, body: OVERLOADED_503) as server:
        first = OpenAIAdapter(base_url=f"{server.url}/v1", api_key="sk-test")
        second = SlowAdapter(went_out=False)
        harness.providers(openai=(*GPT_4O, first), backup=(*GPT_4O, second))
        try:
            r = await harness.chat(model="gpt-4o", max_tokens=50, headers={"X-Request-Timeout": "0.5"})
        finally:
            await first.close()
    assert len(server.received) == 1 and second.cancelled
    assert (r.status_code, r.json()["error"]["code"]) == (504, "request_deadline_exceeded")
    assert r.headers[BILLED_HEADER] == "no"
    assert "x-should-retry" not in r.headers


async def _claude_close_taking(monkeypatch, seconds: float) -> None:
    """The Claude SDK's message stream takes `seconds` to close, after its reply was read."""
    from anthropic.lib.streaming import BetaAsyncMessageStreamManager

    close = BetaAsyncMessageStreamManager.__aexit__

    async def slow_close(self, *exc_info):
        await asyncio.sleep(seconds)
        return await close(self, *exc_info)

    monkeypatch.setattr(BetaAsyncMessageStreamManager, "__aexit__", slow_close)


@pytest.mark.asyncio
async def test_a_deadline_that_passes_while_claudes_reply_stream_closes_does_not_lose_the_paid_reply(
        harness, monkeypatch):
    # RC1-P6-1: complete() had Claude's final message (Claude billed it) and the deadline passed while
    # the SDK closed the stream. The cancel landed in the close, the reply was dropped unreported:
    # a 504 maybe with nothing charged and no usage row. The close is now shielded, so the reply in
    # hand is served and charged.
    from app.adapters.anthropic import AnthropicAdapter
    from tests.adapters.anthropic_fake import message, sse_body, sse_events, text

    await _claude_close_taking(monkeypatch, 1.0)
    claude = answer(sse_body(sse_events(message(text("ok")))), "text/event-stream")
    async with loopback(lambda served, body: claude) as server:
        adapter = AnthropicAdapter(base_url=server.url, api_key="sk-ant-test")
        harness.providers(anthropic=(*SONNET, adapter))
        key = await _capped(harness)
        try:
            r = await harness.chat(key, max_tokens=50, headers={"X-Request-Timeout": "0.4"})
        finally:
            await adapter.close()
    assert r.status_code == 200, r.text
    assert len(server.received) == 1
    [row] = harness.usage_rows
    assert (row["routing_decision"], row["cost_status"]) == ("direct", "priced")
    spent, reserved = await _month(harness)
    assert spent > 0 and reserved == 0


@pytest.mark.asyncio
async def test_a_claude_reply_stream_that_will_not_close_holds_the_call_no_longer_than_its_bound(monkeypatch):
    # The shielded close is bounded: a stream that hangs on close gives the reply up after
    # _CLOSE_WAIT_S, instead of holding the call (and its deadline) forever.
    import app.adapters.anthropic as anthropic_adapter
    from tests.adapters.anthropic_fake import message, sse_body, sse_events, text

    monkeypatch.setattr(anthropic_adapter, "_CLOSE_WAIT_S", 0.2)
    await _claude_close_taking(monkeypatch, 30.0)
    claude = answer(sse_body(sse_events(message(text("ok")))), "text/event-stream")
    async with loopback(lambda served, body: claude) as server:
        adapter = anthropic_adapter.AnthropicAdapter(base_url=server.url, api_key="sk-ant-test")
        try:
            async with asyncio.timeout(5):
                reply_ = await adapter.complete(InferRouteRequest(
                    model="claude-sonnet-5-5", max_tokens=10, messages=[InferRouteMessage(role="user", content="hi")]))
        finally:
            await adapter.close()
    assert reply_.content == "ok"
