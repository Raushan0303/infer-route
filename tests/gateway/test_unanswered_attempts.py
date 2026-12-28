"""An attempt that was sent and never answered (a read timeout) is a call of unknown cost, not a free one.

The provider got the request, so it may have run it and billed it. The
gateway does not send the request to another provider (that one would bill
again), gives the caller a 504, writes the attempt to usage_log with an
unknown cost, and charges a capped tenant the attempt's bound.
"""
import asyncio

import httpx
import pytest

from app.adapters.errors import ProviderError, ProviderUnreachable
from app.adapters.exchange import IDLE_CLOSE_WINDOW_S
from app.adapters.openai import OpenAIAdapter
from app.auth.keys import Limits
from app.budget.estimate import call_bound, token_bound
from app.budget.ledger import budget_scopes, to_nanos
from app.cache.coalescer import RequestCoalescer
from app.cache.exact_cache import ExactMatchCache
from app.cache.pipeline import CachePipeline
from app.core.config import settings
from app.gateway.models import InferRouteRequest
from app.gateway.tenancy import tenant_id_for_name
from app.main import app
from tests.adapters.loopback_server import MALFORMED_HEAD, Held, answer, kept_once, loopback
from tests.gateway.app_harness import FakeAdapter, reply

GPT_4O = ("gpt-4o", ("gpt-4o*",))
BODY = {"model": "gpt-4o", "max_tokens": 1000, "messages": [{"role": "user", "content": "hi"}]}


def _timed_out(provider_id: str) -> ProviderError:
    return ProviderError.no_answer(provider_id, "timed out waiting for the provider", model="gpt-4o")


def _gpt_4o_twice(harness, first: FakeAdapter, second: FakeAdapter) -> None:
    # Round robin over a new registry tries "openai" first.
    harness.providers(openai=(*GPT_4O, first), openai_eu=(*GPT_4O, second))


async def _key(harness, *, monthly_usd: float | None = 5.0) -> str:
    harness.keys_mode()
    harness.budgets()
    await harness.keys.set_tenant_limits("acme", Limits(monthly_usd=monthly_usd))
    return await harness.issue("acme")


async def _month(harness) -> tuple[int, int]:
    """The tenant's (spent, reserved) this month, in nano-dollars."""
    scope = budget_scopes(tenant_id_for_name("acme"), None, tenant_monthly_usd=None, tenant_daily_usd=None)[0]
    spent, reserved = await harness.redis.hmget(scope.ledger_key, ["spent", "reserved"])
    return int(spent or 0), int(reserved or 0)


def _gpt_4o_bound_usd() -> float:
    # Both providers serve gpt-4o at one price: the attempt's bound is the call's.
    return call_bound(InferRouteRequest.model_validate(BODY), app.state.registry.get_all(),
                      bytes_per_token=settings.budget_bytes_per_token,
                      tokens_per_image=settings.budget_tokens_per_image,
                      assumed_output_tokens=settings.budget_assumed_output_tokens).usd


@pytest.mark.asyncio
async def test_an_attempt_sent_and_never_answered_is_not_sent_to_another_provider(harness):
    first, second = FakeAdapter(_timed_out("openai")), FakeAdapter(reply(model="gpt-4o", provider="openai_eu"))
    _gpt_4o_twice(harness, first, second)
    key = await _key(harness)

    r = await harness.chat(key, **BODY)

    assert r.status_code == 504  # meshloop retries it, and decides when to stop
    error = r.json()["error"]
    assert error["provider"] == "openai" and "not sent to another provider" in error["message"]
    assert (len(first.requests), len(second.requests)) == (1, 0)


@pytest.mark.asyncio
async def test_read_timeouts_from_the_openai_adapter_are_paid_for_and_not_sent_on(harness):
    # The probe's case end to end: gpt-4o behind two providers, each timing
    # out after the request went out (a 16K-token reply takes ~200 s).
    hosts = []

    def times_out(request: httpx.Request) -> httpx.Response:
        hosts.append(request.url.host)
        raise httpx.ReadTimeout("no reply within read_timeout", request=request)

    adapters = {pid: OpenAIAdapter(base_url=f"https://{pid}.test/v1", api_key="sk-test", provider_id=pid,
                                   transport=httpx.MockTransport(times_out)) for pid in ("openai", "openai_eu")}
    harness.providers(**{pid: (*GPT_4O, adapter) for pid, adapter in adapters.items()})
    key = await _key(harness)
    try:
        statuses = [(await harness.chat(key, **BODY)).status_code for _ in range(3)]
    finally:
        for adapter in adapters.values():
            await adapter.close()

    assert statuses == [504, 504, 504] and len(hosts) == 3  # one attempt each, none sent on
    assert await _month(harness) == (3 * to_nanos(_gpt_4o_bound_usd()), 0)
    assert [(row["provider"], row["cost_status"]) for row in harness.usage_rows] == [
        ("openai", "unknown"), ("openai_eu", "unknown"), ("openai", "unknown")]


@pytest.mark.asyncio
async def test_a_capped_tenant_is_charged_the_attempts_bound(harness):
    _gpt_4o_twice(harness, FakeAdapter(_timed_out("openai")), FakeAdapter(_timed_out("openai_eu")))
    key = await _key(harness)

    assert (await harness.chat(key, **BODY)).status_code == 504

    assert await _month(harness) == (to_nanos(_gpt_4o_bound_usd()), 0)


@pytest.mark.asyncio
async def test_the_attempt_leaves_a_usage_row_with_an_unknown_cost(harness):
    _gpt_4o_twice(harness, FakeAdapter(_timed_out("openai")), FakeAdapter(_timed_out("openai_eu")))
    key = await _key(harness)

    r = await harness.chat(key, metadata={"campaign": "q4"}, **BODY)

    [row] = harness.usage_rows
    assert (row["provider"], row["model"], row["requested_model"]) == ("openai", "gpt-4o", "gpt-4o")
    assert (row["input_tokens"], row["output_tokens"]) == (0, 0)  # nothing was reported
    assert (row["cost_usd"], row["cost_status"]) == (None, "unknown")
    assert row["routing_decision"] == "attempt:unanswered"
    assert row["request_id"] == r.headers["x-request-id"] and row["metadata"] == {"campaign": "q4"}


@pytest.mark.asyncio
async def test_an_uncapped_tenant_gets_the_row_and_no_charge(harness):
    _gpt_4o_twice(harness, FakeAdapter(_timed_out("openai")), FakeAdapter(_timed_out("openai_eu")))
    key = await _key(harness, monthly_usd=None)

    assert (await harness.chat(key, **BODY)).status_code == 504

    assert await _month(harness) == (0, 0)  # nothing honest to add: the cost is unknown
    assert [row["cost_status"] for row in harness.usage_rows] == ["unknown"]


@pytest.mark.asyncio
async def test_a_stream_whose_attempt_is_never_answered_is_charged_and_logged_the_same_way(harness):
    first, second = FakeAdapter(_timed_out("openai")), FakeAdapter(reply(model="gpt-4o", provider="openai_eu"))
    _gpt_4o_twice(harness, first, second)
    key = await _key(harness)

    r = await harness.chat(key, stream=True, **BODY)

    assert r.status_code == 504 and (len(first.requests), len(second.requests)) == (1, 0)
    assert await _month(harness) == (to_nanos(_gpt_4o_bound_usd()), 0)
    assert [(row["routing_decision"], row["cost_status"]) for row in harness.usage_rows] == [
        ("attempt:unanswered", "unknown")]


async def _quota_key(harness) -> str:
    """A tenant held back by token quotas alone: no USD cap, as every tenant is by default."""
    harness.keys_mode()
    harness.quotas()
    await harness.keys.set_tenant_limits("acme", Limits(daily_tokens=40_000, monthly_tokens=1_000_000))
    return await harness.issue("acme")


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_an_attempt_never_answered_uses_up_every_token_it_held(harness, stream):
    # It may have used them all. Given back, any number of paid calls could time out within one quota.
    _gpt_4o_twice(harness, FakeAdapter(_timed_out("openai")), FakeAdapter(_timed_out("openai_eu")))
    key = await _quota_key(harness)
    held = token_bound(InferRouteRequest.model_validate(BODY), app.state.registry.get_all(),
                       bytes_per_token=settings.budget_bytes_per_token,
                       tokens_per_image=settings.budget_tokens_per_image,
                       assumed_output_tokens=settings.budget_assumed_output_tokens)

    assert (await harness.chat(key, stream=stream, **BODY)).status_code == 504

    assert held > BODY["max_tokens"]
    assert await app.state.quota_enforcer.used(tenant_id_for_name("acme")) == (held, held)


@pytest.mark.asyncio
async def test_an_attempt_that_never_reached_the_provider_still_fails_over_for_free(harness):
    answer = reply(model="gpt-4o", provider="openai_eu")
    first, second = FakeAdapter(ProviderUnreachable("openai")), FakeAdapter(answer)
    _gpt_4o_twice(harness, first, second)
    key = await _key(harness)

    r = await harness.chat(key, **BODY)

    assert r.status_code == 200 and (len(first.requests), len(second.requests)) == (1, 1)
    [row] = harness.usage_rows
    assert (row["provider"], row["cost_status"]) == ("openai_eu", "priced")
    assert await _month(harness) == (to_nanos(r.json()["cost_usd"]), 0)


# An OpenAI-compatible answer to BODY, as a real server writes it.
_GPT_4O_REPLY = {"id": "chatcmpl-1", "object": "chat.completion", "model": "gpt-4o",
                 "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"},
                              "finish_reason": "stop"}],
                 "usage": {"prompt_tokens": 10, "completion_tokens": 2}}


@pytest.mark.asyncio
@pytest.mark.usefixtures("every_close_is_soon")
async def test_a_request_the_server_closed_a_kept_connection_on_is_answered_and_charged_once(harness):
    # A real server that closes each connection on its second request, unread:
    # its keep-alive timer firing as the request arrives. It never ran the
    # request, so this is no attempt of unknown cost (app/adapters/exchange.py).
    async with loopback(kept_once(answer(_GPT_4O_REPLY))) as server:
        first = OpenAIAdapter(base_url=f"{server.url}/v1", api_key="sk-test", provider_id="openai")
        second = FakeAdapter(reply(model="gpt-4o", provider="openai_eu"))
        _gpt_4o_twice(harness, first, second)
        key = await _key(harness)
        try:
            # An earlier call: the pool keeps its connection, which the server closes on the next request.
            await first.complete(InferRouteRequest.model_validate(BODY))
            r = await harness.chat(key, **BODY)
        finally:
            await first.close()

    assert r.status_code == 200 and r.json()["x_routing"]["provider"] == "openai"
    assert len(server.received) == 3 and len(second.requests) == 0  # sent again to the same server, not elsewhere
    [row] = harness.usage_rows
    assert (row["routing_decision"], row["cost_status"]) == ("direct", "priced")
    assert await _month(harness) == (to_nanos(r.json()["cost_usd"]), 0)  # the answered call, not the bound


@pytest.mark.asyncio
async def test_a_request_the_server_held_on_a_kept_connection_then_dropped_is_paid_for_once(harness):
    # The server read the request and worked on it past the window an idle
    # close comes in, then the connection dropped with no byte of answer. The
    # provider may bill that run: sent again, the request would run twice
    # upstream and leave one row. It is an unanswered attempt instead.
    held = Held(IDLE_CLOSE_WINDOW_S * 2)
    async with loopback(lambda served, body: held if served else answer(_GPT_4O_REPLY)) as server:
        first = OpenAIAdapter(base_url=f"{server.url}/v1", api_key="sk-test", provider_id="openai")
        second = FakeAdapter(reply(model="gpt-4o", provider="openai_eu"))
        _gpt_4o_twice(harness, first, second)
        key = await _key(harness)
        try:
            await first.complete(InferRouteRequest.model_validate(BODY))  # the pool keeps this connection
            r = await harness.chat(key, **BODY)
        finally:
            await first.close()

    assert r.status_code == 502 and r.json()["error"]["provider"] == "openai"
    assert len(server.received) == 2 and len(second.requests) == 0  # ran once, and was sent nowhere else
    assert [(row["routing_decision"], row["cost_status"]) for row in harness.usage_rows] == [
        ("attempt:unanswered", "unknown")]
    assert await _month(harness) == (to_nanos(_gpt_4o_bound_usd()), 0)


@pytest.mark.asyncio
async def test_an_answer_that_is_not_http_fails_over_for_free(harness):
    async with loopback(lambda served, body: MALFORMED_HEAD) as server:
        first = OpenAIAdapter(base_url=f"{server.url}/v1", api_key="sk-test", provider_id="openai")
        second = FakeAdapter(reply(model="gpt-4o", provider="openai_eu"))
        _gpt_4o_twice(harness, first, second)
        key = await _key(harness)
        try:
            r = await harness.chat(key, **BODY)
        finally:
            await first.close()

    assert r.status_code == 200 and (len(server.received), len(second.requests)) == (1, 1)
    [row] = harness.usage_rows
    assert (row["provider"], row["cost_status"]) == ("openai_eu", "priced")
    assert await _month(harness) == (to_nanos(r.json()["cost_usd"]), 0)


class _CountingCoalescer(RequestCoalescer):
    def __init__(self):
        super().__init__()
        self.joined = 0

    async def join(self, key, factory, then=None, **rules):
        self.joined += 1  # then, with no await between, a follower finds the leader's call in flight
        return await super().join(key, factory, then=then, **rules)


class _AnswersLate:
    """complete() waits for `go`, then times out: several callers can be waiting on it at once."""

    def __init__(self):
        self.go = asyncio.Event()
        self.requests = []

    async def complete(self, request, extra_headers=None):
        self.requests.append(request)
        await self.go.wait()
        raise _timed_out("openai")

    async def close(self):
        pass


@pytest.mark.asyncio
async def test_a_coalesced_follower_is_not_charged_for_the_leaders_attempt(harness):
    adapter, coalescer = _AnswersLate(), _CountingCoalescer()
    service = harness.providers(openai=(*GPT_4O, adapter))
    harness.set_state(cache_pipeline=CachePipeline(ExactMatchCache(harness.redis), None, coalescer, service))
    key = await _key(harness)

    leader = asyncio.create_task(harness.chat(key, **BODY))
    follower = asyncio.create_task(harness.chat(key, **BODY))
    while coalescer.joined < 2 or not adapter.requests:
        await asyncio.sleep(0.005)  # the leader's call is out, and the follower waits on it
    adapter.go.set()

    assert [r.status_code for r in await asyncio.gather(leader, follower)] == [504, 504]
    assert len(adapter.requests) == 1
    assert len(harness.usage_rows) == 1  # one attempt: one row, one charge
    assert await _month(harness) == (to_nanos(_gpt_4o_bound_usd()), 0)
