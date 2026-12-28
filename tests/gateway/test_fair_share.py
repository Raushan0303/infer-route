"""No tenant can take service from another (SEC-G1, RR-2, RR-4, PERF-01, PERF-02, PERF-13, X-UPSTREAM-RATELIMIT).

Each test has tenant A saturate something the tenants share, or time out,
and checks that tenant B is still served. Before: A's 50 slow calls took
the process's 50 slots and B got a 503 "all circuit breakers open"; A's five
timeouts opened the provider's one breaker for B; Opus's 529s refused
Sonnet; a full connection pool opened the breaker for everyone; 50,001
messages were parsed and validated; and A, within its own limits, could use
up the provider account so that B got the provider's 429.
"""
import asyncio

import pytest
from prometheus_client import REGISTRY

from app.adapters.errors import ProviderError, ProviderUnreachable
from app.auth.keys import Limits
from app.core.config import settings
from app.gateway.streaming import finishing_streams_done, stop_finishing_streams
from app.gateway.tenancy import tenant_id_for_name
from app.main import app
from app.resilience.in_flight import (
    GATEWAY,
    InFlight,
    default_requests_per_minute,
    large_plan_warning,
    tenant_in_flight_limit,
)
from tests.gateway.app_harness import ADMIN_TOKEN, SONNET, FakeAdapter, reply
from tests.gateway.test_streaming import leave_after


class HeldForA(FakeAdapter):
    """Holds tenant A's calls until `release` is set; everyone else is answered at once."""

    def __init__(self):
        super().__init__(reply())
        self.release = asyncio.Event()
        self.held = 0
        self.a = tenant_id_for_name("tenant-a")

    async def complete(self, request, extra_headers=None):
        if extra_headers.get("x-tenant-id") == self.a:
            self.held += 1
            await self.release.wait()
        return await super().complete(request, extra_headers)


async def _until(condition) -> None:
    for _ in range(500):
        if condition():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("never happened")


def _counter(name: str, labels: dict) -> float:
    return REGISTRY.get_sample_value(name, labels) or 0.0


async def _tenants(harness, a_limits: Limits | None = None) -> tuple[str, str]:
    harness.keys_mode()
    if a_limits is not None:
        await harness.keys.set_tenant_limits("tenant-a", a_limits)
    return await harness.issue("tenant-a"), await harness.issue("tenant-b")


# ----------------------------------------------------------------------
# Calls in flight: each tenant's own limit, and the gateway's ceiling
# ----------------------------------------------------------------------


def test_a_plan_without_an_in_flight_limit_gets_one_scaled_from_its_rate_limit():
    assert tenant_in_flight_limit(Limits(), 600) == 30  # the default plan: 10 a second
    assert tenant_in_flight_limit(Limits(requests_per_minute=60), 600) == 3
    assert tenant_in_flight_limit(Limits(requests_per_minute=1), 600) == 2
    assert tenant_in_flight_limit(Limits(requests_per_minute=60, max_in_flight=7), 600) == 7


def test_a_plan_without_a_rate_counts_at_the_default_buckets_refill(monkeypatch):
    monkeypatch.setattr(settings, "rate_limit_refill_rate", 4.0)  # a second
    assert default_requests_per_minute() == 240
    assert tenant_in_flight_limit(Limits(), default_requests_per_minute()) == 12


def test_a_call_that_ends_frees_one_place_and_a_tenant_without_calls_is_forgotten():
    in_flight, scopes = InFlight(), [("a", 3)]
    for _ in range(3):
        assert in_flight.enter(scopes, 100) is None
    assert in_flight.enter(scopes, 100) == "a"
    in_flight.leave(scopes)
    assert (in_flight.count("a"), in_flight.total) == (2, 2)
    assert [in_flight.enter(scopes, 100) for _ in range(2)] == [None, "a"]
    in_flight.leave(scopes)
    in_flight.leave(scopes)
    assert (in_flight.count("a"), in_flight.total) == (1, 1)
    in_flight.leave(scopes)
    assert in_flight.total == 0 and not in_flight._counts  # else it holds every tenant there ever was


def test_a_high_rate_limit_is_worth_half_the_gateway_at_most_and_a_plan_may_ask_for_more(monkeypatch):
    """PERF-N2: 12,000 requests a minute came to 600 calls in flight, more than the whole process lets in."""
    assert tenant_in_flight_limit(Limits(requests_per_minute=5_000), 600) == 250
    assert tenant_in_flight_limit(Limits(requests_per_minute=12_000), 600) == 256
    assert tenant_in_flight_limit(Limits(), 12_000) == 256  # a high default rate too
    assert tenant_in_flight_limit(Limits(max_in_flight=500), 600) == 500
    monkeypatch.setattr(settings, "tenant_in_flight_share", 0.25)
    assert tenant_in_flight_limit(Limits(requests_per_minute=12_000), 600) == 128
    monkeypatch.setattr(settings, "gateway_max_in_flight", 2)
    assert tenant_in_flight_limit(Limits(), 600) == 2  # never under the least a tenant gets


def test_the_last_places_are_for_tenants_with_at_most_one_call_in_flight():
    """PERF-N2: three plans that asked for everything filled the process, and a quiet tenant got a 503."""
    in_flight, large = InFlight(), [("a", 512)]
    held = 0
    while in_flight.enter(large, 512) is None:
        held += 1
    assert held == 512 - 32
    assert [in_flight.enter([("b", 512)], 512) for _ in range(3)] == [None, None, GATEWAY]  # another large one
    quiet = [[(f"quiet-{i}", 30)] for i in range(30)]
    assert [in_flight.enter(scopes, 512) for scopes in quiet] == [None] * 30
    assert in_flight.enter([("late", 30)], 512) == GATEWAY  # the ceiling is still the ceiling
    in_flight.leave([("b", 512)])
    assert in_flight.enter(large, 512) == GATEWAY  # what a newcomer leaves is kept for the next one
    assert in_flight.enter([("late", 30)], 512) is None


def test_a_key_with_a_limit_of_its_own_is_no_newcomer_while_its_tenant_has_calls():
    in_flight = InFlight()
    for _ in range(30):
        assert in_flight.enter([("a", 32)], 32) is None
    assert in_flight.enter([("a", 32), ("a:key:new", 5)], 32) == GATEWAY
    assert in_flight.enter([], 32) is None  # the operator has the whole ceiling


def test_only_a_plan_that_asks_for_more_than_the_share_is_warned_about():
    assert [large_plan_warning(plan) for plan in (
        Limits(), Limits(requests_per_minute=10**6), Limits(max_in_flight=256))] == [None] * 3
    assert "hold 300 of them at once, which leaves 212" in large_plan_warning(Limits(max_in_flight=300))
    assert "hold 480 of them at once, which leaves 32" in large_plan_warning(Limits(max_in_flight=10_000))


@pytest.mark.asyncio
async def test_the_admin_api_says_what_a_large_plan_takes_from_the_others(harness, caplog):
    harness.keys_mode()

    async def put(limits: dict) -> dict:
        reply = await harness.request("PUT", "/v1/admin/tenants/large", key=ADMIN_TOKEN, json={"limits": limits})
        assert reply.status_code == 200
        return reply.json()

    assert "warnings" not in await put({"max_in_flight": 200})
    assert "leaves 112 for every other tenant" in (await put({"max_in_flight": 400}))["warnings"][0]
    assert any("Tenant large" in r.getMessage() and r.levelname == "WARNING" for r in caplog.records)


class HeldUntil(FakeAdapter):
    """Holds every call of a tenant in `held_tenants` until it is cancelled or `release` is set; then it may fail."""

    def __init__(self, *tenants: str):
        super().__init__(reply())
        self.tenants, self.release, self.held = {tenant_id_for_name(t) for t in tenants}, asyncio.Event(), 0
        self.fails = False

    async def complete(self, request, extra_headers=None):
        if extra_headers.get("x-tenant-id") in self.tenants:
            self.held += 1
            await self.release.wait()
            if self.fails:
                raise ProviderError.unavailable("anthropic", "broke")
        return await super().complete(request, extra_headers)


@pytest.mark.asyncio
@pytest.mark.parametrize("ends", ["served", "fails", "cancelled"])
async def test_large_tenants_together_leave_a_quiet_one_its_place_and_every_place_comes_back(
        harness, monkeypatch, ends):
    monkeypatch.setattr(settings, "gateway_max_in_flight", 16)  # one place kept
    monkeypatch.setattr(settings, "finish_after_client_leaves", False)
    harness.keys_mode()
    large = []
    for name in ("large-1", "large-2"):
        await harness.keys.set_tenant_limits(name, Limits(max_in_flight=16))
        large.append(await harness.issue(name))
    quiet = await harness.issue("quiet")
    adapter = HeldUntil("large-1", "large-2")
    harness.providers(anthropic=(*SONNET, adapter))

    held = [asyncio.create_task(harness.chat(large[i % 2])) for i in range(15)]
    await _until(lambda: adapter.held == 15)
    assert [(await harness.chat(key)).status_code for key in large] == [503, 503]
    assert [(await harness.chat(quiet)).status_code for _ in range(3)] == [200] * 3
    adapter.fails = ends == "fails"
    if ends == "cancelled":
        for call in held:
            call.cancel()
    adapter.release.set()
    await asyncio.gather(*held, return_exceptions=True)
    assert REGISTRY.get_sample_value("inferroute_gateway_calls_in_flight") == 0
    assert app_in_flight().total == 0


def app_in_flight() -> InFlight:
    """The counts of the app under test, found among its middlewares."""
    layer = app.middleware_stack
    while not isinstance(getattr(layer, "in_flight", None), InFlight):
        layer = layer.app
    return layer.in_flight


def test_a_plan_may_set_its_in_flight_limit():
    assert Limits.from_dict({"max_in_flight": 5}) == Limits(max_in_flight=5)
    for bad in (0, 1.5, True):
        with pytest.raises(ValueError):
            Limits.from_dict({"max_in_flight": bad})


@pytest.mark.asyncio
async def test_tenant_a_at_its_in_flight_limit_gets_a_429_and_tenant_b_is_served(harness):
    a, b = await _tenants(harness, Limits(max_in_flight=3))
    adapter = HeldForA()
    harness.providers(anthropic=(*SONNET, adapter))
    refused_before = _counter("inferroute_tenant_concurrency_rejected_total",
                              {"tenant_id": tenant_id_for_name("tenant-a")})

    held = [asyncio.create_task(harness.chat(a)) for _ in range(3)]
    await _until(lambda: adapter.held == 3)
    over = await harness.chat(a)
    assert over.status_code == 429
    assert over.headers["retry-after"] == "1"
    assert over.json()["error"]["code"] == "tenant_concurrency_limit"
    assert over.json()["error"]["limit"] == 3
    assert (await harness.chat(b)).status_code == 200
    assert _counter("inferroute_tenant_concurrency_rejected_total",
                    {"tenant_id": tenant_id_for_name("tenant-a")}) == refused_before + 1

    adapter.release.set()
    assert [r.status_code for r in await asyncio.gather(*held)] == [200] * 3
    assert (await harness.chat(a)).status_code == 200  # every place was given back


@pytest.mark.asyncio
async def test_a_keys_own_in_flight_limit_holds_within_its_tenants(harness):
    harness.keys_mode()
    small = await harness.issue("tenant-a", "small", limits=Limits(max_in_flight=1))
    other = await harness.issue("tenant-a", "other")
    adapter = HeldForA()
    harness.providers(anthropic=(*SONNET, adapter))

    held = asyncio.create_task(harness.chat(small))
    await _until(lambda: adapter.held == 1)
    over = await harness.chat(small)
    assert over.status_code == 429 and "this key" in over.json()["error"]["message"].lower()
    adapter.release.set()  # the tenant's other key is not held to the small key's limit
    assert (await harness.chat(other)).status_code == 200
    assert (await held).status_code == 200


@pytest.mark.asyncio
async def test_a_stream_holds_its_place_for_its_whole_life(harness):
    a, b = await _tenants(harness, Limits(max_in_flight=1))
    finish = asyncio.Event()
    response = reply(content="a long answer")
    adapter = FakeAdapter([*stream_events_with_a_pause(response, finish)], response)
    harness.providers(anthropic=(*SONNET, adapter))

    streaming = asyncio.create_task(harness.chat(a, stream=True))
    await _until(lambda: adapter.open_streams == 1)
    assert (await harness.chat(a)).status_code == 429  # its first event went out long ago
    assert (await harness.chat(b)).status_code == 200
    finish.set()
    assert (await streaming).status_code == 200
    assert (await harness.chat(a)).status_code == 200


async def _hang_up_mid_stream(harness, api_key: str) -> None:
    """Open a stream with `api_key`, read its first content, and go away while the provider still writes."""
    body = {"model": SONNET[0], "messages": [{"role": "user", "content": "hi"}], "stream": True}
    received = await leave_after(body, chunks=2, spec_version="2.3",
                                 headers=[(b"authorization", f"Bearer {api_key}".encode())])
    assert len(received) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("ends", ["the_reply_ends", "it_breaks_off", "shutdown_cuts_it"])
async def test_a_stream_whose_client_hung_up_keeps_its_place_until_the_providers_stream_ends(harness, ends):
    """Hanging up freed the place while the provider wrote on: a tenant limited to 2 held 100 of its connections."""
    a, b = await _tenants(harness, Limits(max_in_flight=2))
    finish = asyncio.Event()
    paused = stream_events_with_a_pause(reply(content="a long answer"), finish)
    if ends == "it_breaks_off":
        paused[-1] = ProviderError.unavailable("anthropic", "the stream broke off")
    adapter = FakeAdapter(paused, paused, reply())
    harness.providers(anthropic=(*SONNET, adapter))

    await _hang_up_mid_stream(harness, a)
    await _hang_up_mid_stream(harness, a)
    assert adapter.open_streams == 2  # both still being written, and billed
    refused = [await harness.chat(a, stream=True) for _ in range(5)]
    assert [r.status_code for r in refused] == [429] * 5
    assert refused[0].json()["error"]["code"] == "tenant_concurrency_limit"
    assert adapter.open_streams == 2
    assert (await harness.chat(b)).status_code == 200
    assert REGISTRY.get_sample_value("inferroute_gateway_calls_in_flight") == 2

    if ends == "shutdown_cuts_it":
        await stop_finishing_streams()
    finish.set()
    await finishing_streams_done(timeout_s=5)
    assert adapter.open_streams == 0
    assert REGISTRY.get_sample_value("inferroute_gateway_calls_in_flight") == 0
    assert (await harness.chat(a)).status_code == 200


@pytest.mark.asyncio
@pytest.mark.parametrize("held_by", ["key", "gateway"])
async def test_a_hung_up_stream_counts_against_its_key_and_the_gateways_ceiling_too(harness, monkeypatch, held_by):
    harness.keys_mode()
    small = await harness.issue("tenant-a", "small", limits=Limits(max_in_flight=1 if held_by == "key" else None))
    other = await harness.issue("tenant-a", "other")
    if held_by == "gateway":
        monkeypatch.setattr(settings, "gateway_max_in_flight", 1)
    finish = asyncio.Event()
    adapter = FakeAdapter(stream_events_with_a_pause(reply(content="a long answer"), finish), reply())
    harness.providers(anthropic=(*SONNET, adapter))

    await _hang_up_mid_stream(harness, small)
    refused = await harness.chat(small)
    expected = (429, "tenant_concurrency_limit") if held_by == "key" else (503, "gateway_overloaded")
    assert (refused.status_code, refused.json()["error"]["code"]) == expected
    if held_by == "key":
        assert (await harness.chat(other)).status_code == 200
    finish.set()
    await finishing_streams_done(timeout_s=5)
    assert (await harness.chat(small)).status_code == 200


@pytest.mark.asyncio
async def test_with_finishing_off_hanging_up_closes_the_providers_stream_and_gives_the_place_back(harness, monkeypatch):
    monkeypatch.setattr(settings, "finish_after_client_leaves", False)
    a, _ = await _tenants(harness, Limits(max_in_flight=1))
    adapter = FakeAdapter(stream_events_with_a_pause(reply(content="a long answer"), asyncio.Event()), reply())
    harness.providers(anthropic=(*SONNET, adapter))
    await _hang_up_mid_stream(harness, a)
    assert adapter.open_streams == 0
    assert (await harness.chat(a)).status_code == 200


def stream_events_with_a_pause(response, finish: asyncio.Event) -> list:
    from tests.gateway.app_harness import stream_events
    events = stream_events(response)
    return [events[0], events[1], finish, *events[2:]]


@pytest.mark.asyncio
async def test_past_the_gateways_ceiling_a_call_is_a_503_gateway_overloaded(harness, monkeypatch):
    monkeypatch.setattr(settings, "gateway_max_in_flight", 2)
    a, b = await _tenants(harness)
    adapter = HeldForA()
    harness.providers(anthropic=(*SONNET, adapter))
    overloaded_before = _counter("inferroute_gateway_overloaded_total", {"cause": "calls_in_flight"})

    held = [asyncio.create_task(harness.chat(a)) for _ in range(2)]
    await _until(lambda: adapter.held == 2)
    assert REGISTRY.get_sample_value("inferroute_gateway_calls_in_flight") == 2
    refused = await harness.chat(b)
    assert refused.status_code == 503
    assert refused.headers["retry-after"] == "1"
    assert refused.json()["error"]["code"] == "gateway_overloaded"
    assert _counter("inferroute_gateway_overloaded_total", {"cause": "calls_in_flight"}) == overloaded_before + 1
    adapter.release.set()
    await asyncio.gather(*held)
    assert (await harness.chat(b)).status_code == 200


@pytest.mark.asyncio
async def test_a_refused_call_is_refused_before_its_body_is_read(harness, monkeypatch):
    harness.open_mode()
    harness.sonnet()
    monkeypatch.setattr(settings, "gateway_max_in_flight", 0)
    read = []

    async def receive():
        read.append(True)
        return {"type": "http.request", "body": b'{"model": "claude-sonnet-5-5", "messages": []}',
                "more_body": False}

    sent = []

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST",
             "scheme": "http", "path": "/v1/chat/completions", "raw_path": b"/v1/chat/completions",
             "root_path": "", "query_string": b"", "server": ("test", 80), "client": ("127.0.0.1", 5000),
             "headers": [(b"host", b"test"), (b"content-type", b"application/json"),
                         (b"content-length", b"46")]}
    await app(scope, receive, send)
    assert sent[0]["status"] == 503
    assert read == []


# ----------------------------------------------------------------------
# Breakers: a timeout counts against its own tenant; each model has its own
# ----------------------------------------------------------------------


class TimesOutForA(FakeAdapter):
    def __init__(self):
        super().__init__(reply())
        self.a = tenant_id_for_name("tenant-a")
        self.calls_for_a = 0

    async def complete(self, request, extra_headers=None):
        if extra_headers.get("x-tenant-id") == self.a:
            self.calls_for_a += 1
            raise ProviderError.no_answer("anthropic", "timed out waiting for Anthropic", model=request.model)
        return await super().complete(request, extra_headers)


@pytest.mark.asyncio
async def test_tenant_as_timeouts_open_only_tenant_as_breaker(harness):
    a, b = await _tenants(harness)
    adapter = TimesOutForA()
    service = harness.providers(anthropic=(*SONNET, adapter))
    for _ in range(5):
        assert (await harness.chat(a)).status_code == 504

    assert (await harness.chat(b)).status_code == 200
    assert service._circuit_breakers["anthropic"].state.name == "CLOSED"
    refused = await harness.chat(a)  # A's own breaker: refused without another paid attempt
    assert refused.status_code == 503
    assert "this tenant's calls" in refused.json()["error"]["message"]
    assert adapter.calls_for_a == 5


@pytest.mark.asyncio
async def test_one_models_overload_leaves_another_model_at_the_same_provider_served(harness):
    class Opus529(FakeAdapter):
        async def complete(self, request, extra_headers=None):
            if request.model == "claude-opus-5":
                raise ProviderError.from_status("anthropic", 529, "Overloaded", error_type="overloaded_error")
            return await super().complete(request, extra_headers)

    harness.providers(anthropic=(*SONNET, Opus529(reply())))
    for _ in range(5):
        r = await harness.chat(model="claude-opus-5")
        assert (r.status_code, r.json()["error"]["code"]) == (503, "provider_overloaded")
    r = await harness.chat(model="claude-opus-5")  # its own breaker is open: nothing is tried
    assert (r.status_code, r.json()["error"]["code"]) == (503, "no_provider_available")
    assert (await harness.chat(model="claude-sonnet-5-5")).status_code == 200
    assert (await harness.chat(model="auto")).status_code == 200


@pytest.mark.asyncio
async def test_a_full_connection_pool_is_a_503_and_leaves_the_breaker_closed(harness):
    a, b = await _tenants(harness)
    adapter = FakeAdapter(*[ProviderError.pool_full("anthropic")] * 6, reply())
    service = harness.providers(anthropic=(*SONNET, adapter))
    pool_before = _counter("inferroute_gateway_overloaded_total", {"cause": "connection_pool"})
    for _ in range(6):
        refused = await harness.chat(a)
        assert refused.status_code == 503
        assert refused.json()["error"]["code"] == "gateway_overloaded"
        assert refused.headers["retry-after"] == "1"
    assert service._circuit_breakers["anthropic"].state.name == "CLOSED"
    assert _counter("inferroute_gateway_overloaded_total", {"cause": "connection_pool"}) == pool_before + 6
    assert (await harness.chat(b)).status_code == 200  # the pool has room again: served at once


# ----------------------------------------------------------------------
# Request caps before validation
# ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_more_messages_than_the_cap_is_a_400_before_validation(harness, monkeypatch):
    harness.sonnet()
    monkeypatch.setattr(settings, "max_chat_messages", 3)
    body = {"model": "claude-sonnet-5-5", "messages": [{"role": "user", "content": "x"}] * 4}
    refused = await harness.request("POST", "/v1/chat/completions", json=body)
    assert refused.status_code == 400
    assert refused.json()["error"]["code"] == "too_many_messages"
    body["messages"] = body["messages"][:3]
    assert (await harness.request("POST", "/v1/chat/completions", json=body)).status_code == 200


@pytest.mark.asyncio
async def test_more_content_parts_than_the_cap_is_a_400(harness, monkeypatch):
    harness.sonnet()
    monkeypatch.setattr(settings, "max_chat_content_parts", 3)
    parts = [{"type": "text", "text": "x"}] * 2
    body = {"model": "claude-sonnet-5-5", "messages": [{"role": "user", "content": parts}] * 2}
    refused = await harness.request("POST", "/v1/chat/completions", json=body)
    assert refused.status_code == 400
    assert refused.json()["error"]["code"] == "too_many_content_parts"


@pytest.mark.asyncio
async def test_one_message_past_the_shipped_cap_is_refused(harness):
    harness.sonnet()
    messages = [{"role": "user", "content": "x"}] * (settings.max_chat_messages + 1)
    body = {"model": "claude-sonnet-5-5", "messages": messages}
    refused = await harness.request("POST", "/v1/chat/completions", json=body)
    assert refused.status_code == 400 and refused.json()["error"]["code"] == "too_many_messages"


_TOOL = {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}
_CALL = {"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
_DETAIL = {"type": "reasoning.text", "text": "thinking"}


def _replayed_turn(**assistant) -> dict:
    """A user turn, the assistant reply it got (carrying `assistant`'s lists), and the tool's answer."""
    return {"model": "claude-sonnet-5-5", "messages": [
        {"role": "user", "content": "look it up"},
        {"role": "assistant", "content": "", **assistant},
        *({"role": "tool", "tool_call_id": call["id"], "content": "found"} for call in assistant.get("tool_calls", [])),
    ]}


@pytest.mark.asyncio
@pytest.mark.parametrize("setting, body, code, param", [
    ("max_chat_tools", {"model": "claude-sonnet-5-5", "messages": [{"role": "user", "content": "x"}],
                        "tools": [_TOOL] * 4}, "too_many_tools", "tools"),
    ("max_chat_tool_calls", _replayed_turn(tool_calls=[{**_CALL, "id": f"call_{n}"} for n in range(4)]),
     "too_many_tool_calls", "messages"),
    ("max_chat_reasoning_details", _replayed_turn(reasoning_details=[_DETAIL] * 4),
     "too_many_reasoning_details", "messages"),
])
async def test_every_list_the_request_model_builds_is_capped_before_validation(harness, monkeypatch, setting, body,
                                                                                code, param):
    """300,000 tools, or tool calls in one message, under the byte cap took over a second to validate."""
    harness.sonnet()
    monkeypatch.setattr(settings, setting, 3)
    refused = await harness.request("POST", "/v1/chat/completions", json=body)
    assert refused.status_code == 400
    assert (refused.json()["error"]["code"], refused.json()["error"]["param"]) == (code, param)


@pytest.mark.asyncio
async def test_a_body_at_every_cap_is_served(harness, monkeypatch):
    harness.sonnet()
    for setting in ("max_chat_tools", "max_chat_tool_calls", "max_chat_reasoning_details"):
        monkeypatch.setattr(settings, setting, 3)
    body = _replayed_turn(tool_calls=[{**_CALL, "id": f"call_{n}"} for n in range(3)])
    body["tools"] = [_TOOL] * 3
    assert (await harness.request("POST", "/v1/chat/completions", json=body)).status_code == 200


@pytest.mark.asyncio
async def test_one_tool_past_the_shipped_cap_is_refused(harness):
    harness.sonnet()
    body = {"model": "claude-sonnet-5-5", "messages": [{"role": "user", "content": "x"}],
            "tools": [_TOOL] * (settings.max_chat_tools + 1)}
    refused = await harness.request("POST", "/v1/chat/completions", json=body)
    assert refused.status_code == 400 and refused.json()["error"]["code"] == "too_many_tools"


# ----------------------------------------------------------------------
# The provider account's rate limit, shared by plan
# ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_tenant_a_uses_its_share_of_the_provider_account_and_tenant_b_is_still_served(harness, monkeypatch):
    monkeypatch.setattr(settings, "upstream_requests_per_minute", "anthropic=5")
    a, b = await _tenants(harness)
    adapter = FakeAdapter(reply())
    harness.providers(anthropic=(*SONNET, adapter))
    refused_before = _counter("inferroute_upstream_share_refused_total", {"provider": "anthropic"})

    statuses = [(await harness.chat(a)).status_code for _ in range(5)]
    assert statuses == [200, 200, 200, 200, 429]  # alone, it has the whole pool: four fifths of the account
    over = await harness.chat(a)
    assert over.json()["error"]["code"] == "upstream_share_exhausted"
    assert int(over.headers["retry-after"]) >= 1
    assert (await harness.chat(b)).status_code == 200
    assert len(adapter.requests) == 5  # the refused calls never reached the provider
    assert _counter("inferroute_upstream_share_refused_total", {"provider": "anthropic"}) == refused_before + 2


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("unsent", [ProviderError.pool_full("anthropic"), ProviderUnreachable("anthropic")],
                         ids=["pool_full", "unreachable"])
async def test_attempts_that_never_reached_the_provider_give_their_share_back(harness, monkeypatch, stream, unsent):
    """Four calls kept back by a full pool sent the account nothing: the fifth, with the pool free, is served."""
    monkeypatch.setattr(settings, "upstream_requests_per_minute", "anthropic=5")
    a, _ = await _tenants(harness)
    adapter = FakeAdapter(*[unsent] * 4, reply())
    harness.providers(anthropic=(*SONNET, adapter))
    statuses = [(await harness.chat(a, stream=stream)).status_code for _ in range(4)]
    assert statuses == [unsent.status] * 4
    assert (await harness.chat(a, stream=stream)).status_code == 200


@pytest.mark.asyncio
async def test_a_stream_that_times_out_part_way_counts_against_its_own_tenant_only(harness):
    a, b = await _tenants(harness)
    from tests.gateway.app_harness import stream_events
    events = stream_events(reply(content="a long answer"))
    timed_out = ProviderError.unavailable("anthropic", "timed out waiting for Anthropic", status=504)
    adapter = FakeAdapter(*[[events[0], events[1], timed_out]] * 6, reply())
    service = harness.providers(anthropic=(*SONNET, adapter))
    # Each start is a success and each break a failure: half of 10 calls or more trips A's own breaker.
    for _ in range(6):
        assert (await harness.chat(a, stream=True)).status_code == 200  # it started, then broke off
    assert service._circuit_breakers["anthropic"].state.name == "CLOSED"
    assert (await harness.chat(b)).status_code == 200
    assert (await harness.chat(a)).status_code == 503


@pytest.mark.asyncio
async def test_each_plans_share_of_the_provider_account_follows_its_rate_limit(harness, monkeypatch):
    monkeypatch.setattr(settings, "upstream_requests_per_minute", "anthropic=10")
    a, b = await _tenants(harness, Limits(requests_per_minute=180))
    await harness.keys.set_tenant_limits("tenant-b", Limits(requests_per_minute=60))
    harness.providers(anthropic=(*SONNET, FakeAdapter(reply())))
    assert (await harness.chat(b)).status_code == 200
    statuses = [(await harness.chat(a)).status_code for _ in range(8)]
    assert statuses.count(200) == 6  # three quarters of the pool of 8
