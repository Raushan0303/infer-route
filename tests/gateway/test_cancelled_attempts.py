"""An attempt cancelled while the provider has the request is charged, as an unanswered one is (MON-14).

A request cancelled while it waited for its reply (the gateway shutting
down, say) gave its whole budget hold back: the call was charged $0 and left
no usage row, though the provider got the request and may still run it and
bill it. Now it is booked like an attempt that got no answer: a capped
tenant is charged its bound, the token quota counts what it held, and
usage_log gets an attempt:unanswered row. A request cancelled before it went
out (waiting for a pooled connection) still costs nothing.

The adapters read whether the request went out from the connection's
history, so these run against a real server on 127.0.0.1.
"""
import asyncio

import httpx
import pytest

from app.adapters.anthropic import AnthropicAdapter
from app.adapters.openai import OpenAIAdapter
from app.auth.keys import Limits
from app.budget.ledger import budget_scopes
from app.cache import pipeline
from app.cache.coalescer import RequestCoalescer
from app.cache.exact_cache import ExactMatchCache
from app.cache.pipeline import CachePipeline
from app.core.config import Settings
from app.gateway import routes, usage_writer
from app.gateway.tenancy import tenant_id_for_name
from app.main import app
from app.serve import ENDING_S
from tests.adapters.loopback_server import Held, loopback
from tests.gateway.app_harness import reply

REPLY = {"id": "chatcmpl-1", "object": "chat.completion", "model": "gpt-4o",
         "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
         "usage": {"prompt_tokens": 10, "completion_tokens": 2}}
GPT_4O = {"model": "gpt-4o", "max_tokens": 1000, "messages": [{"role": "user", "content": "hi"}]}
CLAUDE = {"model": "claude-sonnet-5-5", "max_tokens": 1000, "messages": [{"role": "user", "content": "hi"}]}
HELD_FOR_GOOD = Held(30.0)  # a model still writing when the request is cancelled
# The head of a streamed answer and nothing more: the connection stays open
# while the model writes (the server then waits for a next request that never comes).
SSE_HEAD_ONLY = b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\n\r\n"


async def _capped_key(harness) -> str:
    harness.keys_mode()
    harness.budgets()
    harness.quotas()
    await harness.keys.set_tenant_limits("acme", Limits(monthly_usd=5.0, daily_tokens=1_000_000))
    return await harness.issue("acme")


async def _month(harness) -> tuple[int, int]:
    """The tenant's (spent, reserved) this month, in nano-dollars."""
    scope = budget_scopes(tenant_id_for_name("acme"), None, tenant_monthly_usd=None, tenant_daily_usd=None)[0]
    spent, reserved = await harness.redis.hmget(scope.ledger_key, ["spent", "reserved"])
    return int(spent or 0), int(reserved or 0)


async def _cancel_once_received(harness, key: str, server, body: dict, *, then_wait_s: float = 0.0) -> None:
    """Send `body`, and cancel the call once the server has read it (and `then_wait_s` later)."""
    call = asyncio.ensure_future(harness.chat(key, **body))
    async with asyncio.timeout(5):
        while not server.received:  # noqa: ASYNC110 - the loopback server keeps a list, with no event to wait on
            await asyncio.sleep(0.01)
    await asyncio.sleep(then_wait_s)
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call


@pytest.mark.asyncio
async def test_an_openai_attempt_cancelled_while_the_provider_has_it_is_charged(harness):
    async with loopback(lambda served, body: HELD_FOR_GOOD) as server:
        adapter = OpenAIAdapter(base_url=f"{server.url}/v1", api_key="sk-test")
        harness.providers(openai=("gpt-4o", ("gpt-4o*",), adapter))
        key = await _capped_key(harness)
        try:
            await _cancel_once_received(harness, key, server, GPT_4O)
        finally:
            await adapter.close()

    spent, reserved = await _month(harness)
    assert spent > 0 and reserved == 0  # charged the attempt's bound, and nothing left held
    assert [(row["routing_decision"], row["cost_status"]) for row in harness.usage_rows] == [
        ("attempt:unanswered", "unknown")]
    daily, _ = await harness.quotas().used(tenant_id_for_name("acme"))
    assert daily > 0  # the token quota counts what the attempt held


@pytest.mark.asyncio
async def test_a_claude_attempt_cancelled_while_the_provider_has_it_is_charged(harness):
    async with loopback(lambda served, body: HELD_FOR_GOOD) as server:
        adapter = AnthropicAdapter(api_key="sk-ant-test", base_url=server.url)
        harness.providers(anthropic=("claude-sonnet-5-5", ("claude-*",), adapter))
        key = await _capped_key(harness)
        try:
            await _cancel_once_received(harness, key, server, CLAUDE)
        finally:
            await adapter.close()

    spent, reserved = await _month(harness)
    assert spent > 0 and reserved == 0
    assert [row["routing_decision"] for row in harness.usage_rows] == ["attempt:unanswered"]


@pytest.mark.asyncio
async def test_a_claude_attempt_cancelled_after_its_answer_began_is_charged(harness):
    async with loopback(lambda served, body: SSE_HEAD_ONLY) as server:
        adapter = AnthropicAdapter(api_key="sk-ant-test", base_url=server.url)
        harness.providers(anthropic=("claude-sonnet-5-5", ("claude-*",), adapter))
        key = await _capped_key(harness)
        try:
            await _cancel_once_received(harness, key, server, CLAUDE, then_wait_s=0.2)  # the head is in
        finally:
            await adapter.close()

    assert (await _month(harness))[0] > 0
    assert [row["routing_decision"] for row in harness.usage_rows] == ["attempt:unanswered"]


@pytest.mark.asyncio
async def test_a_cancelled_stream_whose_first_chunk_had_not_come_is_charged(harness):
    async with loopback(lambda served, body: SSE_HEAD_ONLY) as server:
        adapter = OpenAIAdapter(base_url=f"{server.url}/v1", api_key="sk-test")
        harness.providers(openai=("gpt-4o", ("gpt-4o*",), adapter))
        key = await _capped_key(harness)
        try:
            await _cancel_once_received(harness, key, server, {**GPT_4O, "stream": True}, then_wait_s=0.2)
        finally:
            await adapter.close()

    assert (await _month(harness))[0] > 0
    assert [row["routing_decision"] for row in harness.usage_rows] == ["attempt:unanswered"]


@pytest.mark.asyncio
async def test_a_request_cancelled_before_it_went_out_costs_nothing(harness):
    # One connection: the second request waits for it in the pool, and is
    # cancelled there, before a byte of it was sent.
    async with loopback(lambda served, body: HELD_FOR_GOOD) as server:
        adapter = OpenAIAdapter(base_url=f"{server.url}/v1", api_key="sk-test", max_connections=1)
        harness.providers(openai=("gpt-4o", ("gpt-4o*",), adapter))
        key = await _capped_key(harness)
        try:
            first = asyncio.ensure_future(harness.chat(key, **GPT_4O))
            async with asyncio.timeout(5):
                while not server.received:  # noqa: ASYNC110 - the loopback server keeps a list, with no event to wait on
                    await asyncio.sleep(0.01)
            second = asyncio.ensure_future(harness.chat(key, **{**GPT_4O, "user": "second"}))
            await asyncio.sleep(0.2)  # waiting for the pool's only connection
            assert len(server.received) == 1
            second.cancel()
            with pytest.raises(asyncio.CancelledError):
                await second
            assert harness.usage_rows == []  # nothing went out: nothing to book
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
        finally:
            await adapter.close()

    assert [row["routing_decision"] for row in harness.usage_rows] == ["attempt:unanswered"]
    assert (await _month(harness))[1] == 0


class _Answers:
    """A provider that answers every call at once."""

    def __init__(self) -> None:
        self.calls = 0

    async def complete(self, request, extra_headers=None):
        self.calls += 1
        return reply(id=f"msg_{self.calls}", model="claude-sonnet-5-5")

    async def close(self):
        pass


class _StalledFirstWrite(ExactMatchCache):
    """The first cache write stalls (a slow Redis), so a cancel lands after the reply has arrived."""

    def __init__(self, redis) -> None:
        super().__init__(redis)
        self.writes = 0
        self.stalled = asyncio.Event()
        self.second_write = asyncio.Event()

    async def set(self, tenant_id, request, response):
        self.writes += 1
        if self.writes == 2:
            self.second_write.set()
        if self.writes == 1:
            self.stalled.set()
            await asyncio.Event().wait()
        return await super().set(tenant_id, request, response)


class _SeenJoins(RequestCoalescer):
    """A coalescer that says when a second call has joined, so the test cancels only after it has."""

    def __init__(self) -> None:
        super().__init__()
        self.joins = 0
        self.second_joined = asyncio.Event()

    async def join(self, key, factory, then=None, **rules):
        self.joins += 1
        if self.joins == 2:
            self.second_joined.set()
        return await super().join(key, factory, then=then, **rules)


async def _replied_then_cancelled(harness, *, headers: dict | None = None) -> tuple[_Answers, httpx.Response | None]:
    """A call cancelled while its reply is being cached; a second, same call made meanwhile, and its response."""
    adapter = _Answers()
    service = harness.providers(anthropic=("claude-sonnet-5-5", ("claude-*",), adapter))
    exact = _StalledFirstWrite(harness.redis)
    coalescer = _SeenJoins()
    harness.set_state(cache_pipeline=CachePipeline(exact, None, coalescer, service))
    key = await _capped_key(harness)

    first = asyncio.ensure_future(harness.chat(key, max_tokens=1000, headers=headers))
    await asyncio.wait_for(exact.stalled.wait(), 30)  # the provider has answered, and billed it
    second = asyncio.ensure_future(harness.chat(key, max_tokens=1000, headers=headers))
    if headers is None:
        await asyncio.wait_for(coalescer.second_joined.wait(), 30)  # it shares the first call
    else:
        await asyncio.wait_for(exact.second_write.wait(), 30)  # it has made its own call
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    return adapter, await asyncio.wait_for(second, 30)


@pytest.mark.asyncio
async def test_a_call_cancelled_after_its_reply_arrived_is_charged_and_shared(harness):
    # The reply arrived, and the call was cancelled while it was being cached.
    # It gave its hold back and left no row, and the call coalesced on it
    # called the provider again (SK-P2-3).
    adapter, second = await _replied_then_cancelled(harness)

    assert adapter.calls == 1  # the second call shared the reply
    assert second.json()["x_routing"]["cache_status"] == "coalesced"
    spent, reserved = await _month(harness)
    assert spent > 0 and reserved == 0  # the cancelled call paid its reply's cost
    assert sorted(row["routing_decision"] for row in harness.usage_rows) == ["attempt:unusable", "cache:coalesced"]


@pytest.mark.asyncio
async def test_a_call_cancelled_after_its_reply_arrived_has_one_row_after_the_next_start_too(harness, monkeypatch):
    """Its row had another id than its attempt's line, which stayed open: the next start billed it again, at the bound."""
    real, kept = usage_writer._log_usage, []

    async def log(*args, **kwargs):
        kept.append(kwargs["row_id"])
        await real(*args, **kwargs)

    monkeypatch.setattr(routes, "_log_usage", log)
    begun = []
    begin = usage_writer._outbox.attempts.begin_soon
    monkeypatch.setattr(usage_writer._outbox.attempts, "begin_soon",
                        lambda line: (begun.append(line["row_id"]), begin(line))[1])
    await _replied_then_cancelled(harness)
    assert len(begun) == 1 and begun[0] in kept
    assert not usage_writer._outbox.attempts.is_open(begun[0])


@pytest.mark.asyncio
@pytest.mark.parametrize("ended_by", ["deadline", "stop"])
async def test_a_paid_reply_is_served_when_the_cache_is_slow_and_the_calls_time_is_over(harness, monkeypatch, ended_by):
    """It was thrown away, and its caller told to pay again, because Redis hung."""
    monkeypatch.setattr(pipeline, "CACHE_WRITE_S", 0.5)
    adapter = _Answers()
    exact = _StalledFirstWrite(harness.redis)
    service = harness.providers(anthropic=("claude-sonnet-5-5", ("claude-*",), adapter))
    harness.set_state(cache_pipeline=CachePipeline(exact, None, RequestCoalescer(), service))
    key = await _capped_key(harness)
    call = asyncio.create_task(harness.chat(key, max_tokens=1000, headers={
        "X-Request-Timeout": "0.2" if ended_by == "deadline" else "60"}))
    await asyncio.wait_for(exact.stalled.wait(), 30)
    if ended_by == "stop":
        app.state.open_calls.end()
    try:
        r = await asyncio.wait_for(call, 30)
    finally:
        app.state.open_calls.begin()
    assert (r.status_code, r.json()["x_routing"]["cache_status"], adapter.calls) == (200, "upstream", 1)
    [row] = harness.usage_rows
    assert (row["routing_decision"], row["cost_status"]) == ("cache:upstream", "priced")
    spent, reserved = await _month(harness)
    assert spent > 0 and reserved == 0


def test_the_cache_writes_limit_leaves_redis_its_timeouts_and_a_stop_its_books():
    limits = {name: field.default for name, field in Settings.model_fields.items()}
    assert limits["redis_connect_timeout_s"] + limits["redis_socket_timeout_s"] < pipeline.CACHE_WRITE_S
    # After it the hold and the quota are settled, each at most one command on the same Redis.
    assert pipeline.CACHE_WRITE_S + 2 * limits["redis_socket_timeout_s"] < ENDING_S


@pytest.mark.asyncio
async def test_a_call_that_skips_the_cache_and_is_cancelled_after_its_reply_arrived_is_charged(harness):
    adapter, second = await _replied_then_cancelled(harness, headers={"cache-control": "no-cache"})

    assert adapter.calls == 2  # no-cache: each call asks the provider
    assert second.status_code == 200
    assert sorted(row["routing_decision"] for row in harness.usage_rows) == ["attempt:unusable", "cache:upstream"]
