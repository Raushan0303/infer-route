"""A stream's one verdict, from the provider's own end of it to the breakers (ROUTE-C1).

RoutingService over a scripted provider: what each way a stream can end counts as, and when.
"""
import asyncio

import pytest

from app.adapters.errors import FailureKind, ProviderError
from app.adapters.stream_events import StillWriting, StreamEnd, StreamStart, TextDelta
from app.gateway.models import InferRouteRequest
from app.resilience.breakers import TENANT_HEADER, note_others_left
from app.resilience.circuit_breaker import PROVEN_AFTER_S, CircuitBreaker, CircuitBreakerState
from app.resilience.failover import NoProviderAvailable
from app.routing.provider_registry import ProviderRegistry
from app.routing.replicas import Replica, ReplicaPool, VLLMReplicaAdapter
from app.routing.routing_service import OpenedStream, RoutingService
from tests.fake_clock import FakeClock
from tests.gateway.app_harness import FakeAdapter, reply

CLOSED, OPEN, HALF_OPEN = CircuitBreakerState.CLOSED, CircuitBreakerState.OPEN, CircuitBreakerState.HALF_OPEN
START = StreamStart("s", "gpt-4o-mini")
END = StreamEnd(reply(provider="openai"))
BROKE_OFF = ProviderError.unavailable("openai", "the provider's stream broke off")
PAST_THE_LIMIT = ProviderError("openai", FailureKind.PROVIDER, 504, "past the gateway's limit", provider_answered=True)
WHOLE = [START, TextDelta("hi"), END]
BROKEN = [START, TextDelta("hi"), BROKE_OFF]


def _service(adapter, clock: FakeClock) -> tuple[RoutingService, CircuitBreaker]:
    registry = ProviderRegistry(strategy_name="round_robin")
    registry.register("openai", adapter, "http://t", default_model="gpt-4o-mini", model_patterns=("gpt-*",))
    service = RoutingService(registry)
    breaker = CircuitBreaker("openai", failure_threshold=5, cooldown_seconds=15, half_open_max_calls=1,
                             half_open_timeout_s=150, clock=clock, failure_rate=0.5, minimum_calls=10, window_s=60,
                             max_cooldown_s=300)
    service.register_circuit_breaker("openai", breaker)
    return service, breaker


async def _open(service: RoutingService, tenant: str = "a") -> OpenedStream:
    request = InferRouteRequest(model="auto", messages=[{"role": "user", "content": "hi"}])
    return await service.open_stream(request, {TENANT_HEADER: tenant})


async def _read(service: RoutingService, tenant: str) -> None:
    """The whole of a stream, as app/gateway/streaming.py reads one."""
    opened = await _open(service, tenant)
    try:
        async for _ in opened:
            pass
    except ProviderError as error:
        await opened.aclose(error)
    else:
        await opened.aclose()


def _counted(breaker: CircuitBreaker) -> tuple[int, int]:
    every = breaker._window.total()
    return every.calls, every.failures


@pytest.mark.asyncio
async def test_five_streams_broken_off_shut_the_provider_and_the_sixth_is_not_sent():
    adapter = FakeAdapter(BROKEN)
    service, breaker = _service(adapter, FakeClock())
    for tenant in "abcde":
        await _read(service, tenant)
    assert breaker.state is OPEN
    with pytest.raises(NoProviderAvailable):
        await _open(service, "f")
    assert len(adapter.requests) == 5


@pytest.mark.parametrize("events, counted", [
    (WHOLE, (1, 0)),
    (BROKEN, (1, 1)),
    ([START, ProviderError.from_status("openai", 429, "slow down")], (1, 0)),  # it answers
    ([START, ProviderError("openai", FailureKind.PROVIDER, 502, "not to the schema", provider_answered=True)], (1, 0)),
])
@pytest.mark.asyncio
async def test_each_end_counts_once(events, counted):
    service, breaker = _service(FakeAdapter(events), FakeClock())
    await _read(service, "a")
    assert _counted(breaker) == counted and breaker._running == {}


@pytest.mark.asyncio
async def test_a_stream_is_judged_when_the_provider_ends_it_not_when_its_client_has_read_it():
    service, breaker = _service(FakeAdapter(WHOLE, BROKEN), FakeClock())
    whole = await _open(service)
    assert _counted(breaker) == (0, 0)
    assert [event async for event in whole][-1] is END
    assert _counted(breaker) == (1, 0)
    broken = await _open(service)
    with pytest.raises(ProviderError):
        async for _ in broken:
            pass
    assert _counted(breaker) == (2, 1)
    await whole.aclose()
    await broken.aclose(BROKE_OFF)
    assert _counted(breaker) == (2, 1)


@pytest.mark.parametrize("error", [
    None,  # the client hung up
    asyncio.CancelledError(),
    PAST_THE_LIMIT,
])
@pytest.mark.asyncio
async def test_a_stream_given_up_midway_shows_little_and_hands_its_test_slot_back(error):
    adapter = FakeAdapter(*[BROKEN] * 5, [START, TextDelta("hi"), asyncio.Event(), END])
    service, breaker = _service(adapter, clock := FakeClock())
    for tenant in "abcde":
        opened = await _open(service, tenant)
        clock.advance(4)
        with pytest.raises(ProviderError):
            async for _ in opened:
                pass
        await opened.aclose(BROKE_OFF)
    clock.advance(15)
    test = await _open(service, "x")
    with pytest.raises(NoProviderAvailable):
        await _open(service, "y")  # the one test call is out
    await test.aclose(error)
    assert breaker.state is HALF_OPEN and _counted(breaker) == (5, 5)
    another = await _open(service, "y")
    clock.advance(4)
    assert breaker.state is CLOSED  # and one that goes on closes it, unread
    await another.aclose()


@pytest.mark.asyncio
async def test_a_stream_that_says_nothing_and_never_ends_does_not_shut_the_provider_or_hold_it_shut():
    service, breaker = _service(FakeAdapter([START, asyncio.Event()]), clock := FakeClock())
    streams = [await _open(service, tenant) for tenant in "abcdefghij"]
    clock.advance(1800)
    assert breaker.state is CLOSED
    for opened in streams:
        await opened.aclose()
    assert _counted(breaker) == (10, 0) and breaker._running == {}


@pytest.mark.parametrize("error", [None, asyncio.CancelledError(), PAST_THE_LIMIT])
@pytest.mark.asyncio
async def test_a_stream_given_up_after_it_outlived_the_broken_ones_went_well(error):
    """A client that left, a shutdown, the gateway's limit. Dropped, they left only the breaks to count."""
    service, breaker = _service(FakeAdapter(BROKEN, [START, TextDelta("hi"), asyncio.Event()]), clock := FakeClock())
    await _read(service, "a")
    opened = await _open(service, "b")
    clock.advance(1)
    await opened.aclose(error)
    assert _counted(breaker) == (2, 1) and breaker._running == {}


@pytest.mark.asyncio
async def test_a_stream_that_broke_off_at_one_replica_of_several_did_not_go_well_however_long_it_ran():
    broke_off = ProviderError.unavailable("openai", "one replica's stream broke off")
    note_others_left(broke_off, True)
    service, breaker = _service(FakeAdapter([START, asyncio.Event()]), clock := FakeClock())
    opened = await _open(service)
    clock.advance(60)
    await opened.aclose(broke_off)
    assert _counted(breaker) == (0, 0) and breaker._running == {}


# -- a reply that begins and says nothing more (ROUTE-N1) ------------------------------------------------------------
STALLED = ProviderError.no_answer("openai", "said nothing for 240 s", model="gpt-4o-mini")


async def _until_it_waits() -> None:
    for _ in range(5):
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_a_test_stream_that_stalls_does_not_let_everybody_in_and_one_that_goes_on_does():
    first, second = asyncio.Event(), asyncio.Event()
    adapter = FakeAdapter(*[[START, STALLED]] * 5, [START, first, StillWriting(), second, TextDelta("hi"), END])
    service, breaker = _service(adapter, clock := FakeClock())
    for tenant in "abcde":
        opened = await _open(service, tenant)
        clock.advance(24)
        with pytest.raises(ProviderError):
            async for _ in opened:
                pass
        await opened.aclose(STALLED)
    clock.advance(15)
    test = await _open(service, "x")
    reading = asyncio.create_task(anext(test))
    await _until_it_waits()
    clock.advance(100)
    assert breaker.state is HALF_OPEN
    with pytest.raises(NoProviderAvailable):
        await _open(service, "y")
    assert len(adapter.requests) == 6
    first.set()  # it writes something that is not passed on
    await _until_it_waits()
    assert breaker.state is CLOSED and not reading.done()
    second.set()
    assert await reading == TextDelta("hi")
    await test.aclose()


@pytest.mark.parametrize("words_read", [0, 1])
@pytest.mark.asyncio
async def test_a_test_stream_whose_client_reads_no_further_has_not_stalled(words_read):
    """The provider has answered all it was asked for."""
    service, breaker = _service(FakeAdapter(*[[START, STALLED]] * 5, WHOLE), clock := FakeClock())
    for tenant in "abcde":
        opened = await _open(service, tenant)
        clock.advance(24)
        with pytest.raises(ProviderError):
            await anext(opened)
        await opened.aclose(STALLED)
    clock.advance(15)
    test = await _open(service, "x")
    for _ in range(words_read):
        assert await anext(test) == TextDelta("hi")
    clock.advance(PROVEN_AFTER_S - 0.5)
    assert breaker.state is HALF_OPEN
    clock.advance(0.5)
    assert breaker.state is CLOSED
    await test.aclose()


# -- a test stream that is refused (ROUTE-N3) ------------------------------------------------------------------------
LIMITED = ProviderError.from_status("openai", 429, "over the limit of tokens a minute")


@pytest.mark.asyncio
@pytest.mark.parametrize("ran_s, state", [(PROVEN_AFTER_S - 1, HALF_OPEN), (PROVEN_AFTER_S, CLOSED)])
async def test_a_test_stream_refused_midway_lets_nobody_in_unless_it_had_run_on(ran_s, state):
    adapter = FakeAdapter(*[[START, STALLED]] * 5, [START, TextDelta("hi"), TextDelta("ho"), LIMITED], WHOLE)
    service, breaker = _service(adapter, clock := FakeClock())
    for tenant in "abcde":
        opened = await _open(service, tenant)
        clock.advance(24)
        with pytest.raises(ProviderError):
            await anext(opened)
        await opened.aclose(STALLED)
    clock.advance(15)
    test = await _open(service, "x")
    await anext(test)
    clock.advance(ran_s)
    await anext(test)
    with pytest.raises(ProviderError) as refusal:
        await anext(test)
    await test.aclose(refusal.value)
    assert breaker.state is state
    await _read(service, "y")  # at once, though there is one place only
    assert breaker.state is CLOSED


@pytest.mark.asyncio
async def test_a_replicas_test_stream_that_is_refused_does_not_bring_it_back():
    clock = FakeClock()
    adapter = FakeAdapter(*[BROKEN] * 5, [LIMITED], WHOLE)
    replicas = VLLMReplicaAdapter(ReplicaPool([Replica("r0", adapter)], clock=clock))
    request = InferRouteRequest(model="auto", messages=[{"role": "user", "content": "hi"}])
    breaker = replicas.pool.gate(replicas.pool.replicas[0], None)._shared
    breaker._clock = clock

    async def read(tenant: str) -> int:
        return len([event async for event in replicas.stream(request, {TENANT_HEADER: tenant})])

    for tenant in "abcde":
        with pytest.raises(ProviderError):
            await read(tenant)
    clock.advance(breaker.cooldown_s)
    with pytest.raises(ProviderError, match="limit of tokens"):
        await read("x")
    assert breaker.state is HALF_OPEN
    assert await read("y") == 3 and breaker.state is CLOSED


# -- a replica's own breaker -----------------------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_a_replicas_test_stream_brings_it_back_within_seconds_and_not_at_its_end():
    clock = FakeClock()
    adapter = FakeAdapter(*[BROKEN] * 5, [START, TextDelta("hi"), asyncio.Event(), END])
    replicas = VLLMReplicaAdapter(ReplicaPool([Replica("r0", adapter)], clock=clock))
    request = InferRouteRequest(model="auto", messages=[{"role": "user", "content": "hi"}])
    breaker = replicas.pool.gate(replicas.pool.replicas[0], None)._shared
    breaker._clock = clock
    for tenant in "abcde":
        with pytest.raises(ProviderError):
            async for _ in replicas.stream(request, {TENANT_HEADER: tenant}):
                clock.advance(60)
    assert breaker.state is OPEN
    clock.advance(breaker.cooldown_s)
    test = replicas.stream(request, {TENANT_HEADER: "x"})
    await anext(test)
    assert breaker.state is HALF_OPEN
    clock.advance(PROVEN_AFTER_S)
    assert breaker.state is CLOSED
    await test.aclose()


@pytest.mark.asyncio
async def test_a_replicas_test_stream_that_stalls_does_not_bring_it_back():
    clock, goes_on = FakeClock(), asyncio.Event()
    adapter = FakeAdapter(*[[START, STALLED]] * 5, [START, goes_on, TextDelta("hi"), END])
    replicas = VLLMReplicaAdapter(ReplicaPool([Replica("r0", adapter)], clock=clock))
    request = InferRouteRequest(model="auto", messages=[{"role": "user", "content": "hi"}])
    breaker = replicas.pool.gate(replicas.pool.replicas[0], None)._shared
    breaker._clock = clock
    for tenant in "abcde":
        with pytest.raises(ProviderError):
            async for _ in replicas.stream(request, {TENANT_HEADER: tenant}):
                clock.advance(24)
    clock.advance(breaker.cooldown_s)
    test = replicas.stream(request, {TENANT_HEADER: "x"})
    await anext(test)
    reading = asyncio.create_task(anext(test))
    await _until_it_waits()
    clock.advance(100)
    assert breaker.state is HALF_OPEN
    goes_on.set()
    await reading
    assert breaker.state is CLOSED
    await test.aclose()


@pytest.mark.asyncio
async def test_a_replicas_whole_streams_count_once_each_and_an_abandoned_one_for_what_it_had_shown():
    replicas = VLLMReplicaAdapter(ReplicaPool([Replica("r0", FakeAdapter(WHOLE))], clock=FakeClock()))
    request = InferRouteRequest(model="auto", messages=[{"role": "user", "content": "hi"}])
    assert len([event async for event in replicas.stream(request, {TENANT_HEADER: "a"})]) == 3
    breaker = replicas.pool.gate(replicas.pool.replicas[0], None)._shared
    assert _counted(breaker) == (1, 0)
    breaker._clock = breaker._window._clock = clock = FakeClock(breaker._clock())
    for ran_s, calls in ((0, 1), (1, 2)):
        left = replicas.stream(request, {TENANT_HEADER: "a"})
        await anext(left)
        clock.advance(ran_s)
        await left.aclose()
        assert _counted(breaker) == (calls, 0) and breaker._running == {}


@pytest.mark.asyncio
async def test_a_replicas_test_call_that_was_never_sent_hands_its_place_back():
    clock = FakeClock()
    held_back = ProviderError("openai", FailureKind.HELD_BACK, 503, "the gateway is full")
    replicas = VLLMReplicaAdapter(ReplicaPool([Replica("r0", FakeAdapter(*[BROKEN] * 5, [held_back]))], clock=clock))
    request = InferRouteRequest(model="auto", messages=[{"role": "user", "content": "hi"}])
    breaker = replicas.pool.gate(replicas.pool.replicas[0], None)._shared
    breaker._clock = clock
    for tenant in "abcde":
        with pytest.raises(ProviderError):
            async for _ in replicas.stream(request, {TENANT_HEADER: tenant}):
                pass
    clock.advance(breaker.cooldown_s)
    with pytest.raises(ProviderError, match="full"):
        await anext(replicas.stream(request, {TENANT_HEADER: "x"}))
    assert breaker.state is HALF_OPEN and breaker._tests == []
