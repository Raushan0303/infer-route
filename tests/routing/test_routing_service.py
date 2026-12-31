"""What the router leaves behind and hands on: the calls in flight, the order it tries providers in, the limits it holds.

The in-flight count is not only a figure on the health page: the least-busy
strategy sends calls by it, and an unhealthy provider that reaches its limit
of unproven calls is asked nothing more until one of them succeeds.
"""
import anyio
import anyio.lowlevel
import pytest
from prometheus_client import REGISTRY

from app.adapters.errors import ProviderError
from app.adapters.stream_events import StreamStart, TextDelta
from app.gateway.models import InferRouteRequest
from app.resilience.breakers import TENANT_HEADER
from app.resilience.circuit_breaker import CircuitBreaker
from app.resilience.failover import ProvidersExhausted
from app.routing.provider_registry import UNPROVEN_CALLS, ProviderRegistry
from app.routing.routing_service import RoutingService
from app.routing.strategies import IntelligenceAware
from tests.gateway.app_harness import FakeAdapter, reply


def _ask(model: str = "auto", **fields) -> InferRouteRequest:
    return InferRouteRequest(model=model, messages=[{"role": "user", "content": "hi"}], **fields)


def _service(adapter: FakeAdapter) -> RoutingService:
    registry = ProviderRegistry(strategy_name="round_robin")
    registry.register("openai", adapter, "http://t", default_model="gpt-4o-mini", model_patterns=("gpt-*",))
    service = RoutingService(registry)
    service.register_circuit_breaker("openai", CircuitBreaker("openai", failure_threshold=100, cooldown_seconds=30))
    return service


def _in_flight(service: RoutingService) -> int:
    [status] = service.get_provider_status()
    return status["in_flight"]


@pytest.mark.asyncio
@pytest.mark.parametrize("first", [ProviderError.unavailable("openai", "down"), []],
                         ids=["the provider failed", "the stream was empty"])
async def test_a_stream_that_fails_to_start_is_no_longer_in_flight(first):
    """Left counted, UNPROVEN_CALLS of them shut a provider whose probe fails out for good, though its calls work."""
    adapter = FakeAdapter(*[first] * UNPROVEN_CALLS, reply(provider="openai"))
    service = _service(adapter)
    for call in range(UNPROVEN_CALLS):
        with pytest.raises(ProvidersExhausted):
            await service.open_stream(_ask(), {TENANT_HEADER: f"t{call}"})
        assert _in_flight(service) == 0
    service._registry.mark_unhealthy("openai", may_serve=True)
    opened = await service.open_stream(_ask(), {TENANT_HEADER: "t"})
    assert _in_flight(service) == 1
    assert [_ async for _ in opened]
    await opened.aclose()
    assert _in_flight(service) == 0


@pytest.mark.asyncio
async def test_closing_a_stream_twice_takes_one_call_off_the_count():
    """The reader and its error handler may both close it: the second must not take another caller's stream off."""
    service = _service(FakeAdapter())
    mine, anothers = [await service.open_stream(_ask()) for _ in range(2)]
    await mine.aclose()
    await mine.aclose(ProviderError.unavailable("openai", "down"))
    assert _in_flight(service) == 1
    await anothers.aclose()
    assert _in_flight(service) == 0


class SlowToClose(FakeAdapter):
    """A provider whose stream takes a moment to close, as a connection does."""

    closed = False

    async def stream(self, request, extra_headers=None):
        try:
            yield StreamStart("s", "gpt-4o-mini")
            yield TextDelta("never read")
        finally:
            await anyio.lowlevel.checkpoint()
            self.closed = True


@pytest.mark.asyncio
async def test_a_client_that_leaves_while_its_stream_is_closing_leaves_nothing_open():
    adapter = SlowToClose()
    service = _service(adapter)
    opened = await service.open_stream(_ask())
    with anyio.CancelScope() as request:
        request.cancel()
        await opened.aclose()
    assert adapter.closed and _in_flight(service) == 0


@pytest.mark.asyncio
async def test_a_stream_dropped_before_it_started_is_closed_and_counted_off_though_the_client_has_left():
    """A provider that begins with something other than the reply's start is given up, its connection with it."""
    class StartsWrong(SlowToClose):
        async def stream(self, request, extra_headers=None):
            try:
                caller.cancel()
                yield TextDelta("no start")
            finally:
                await anyio.lowlevel.checkpoint()
                self.closed = True

    adapter = StartsWrong()
    service = _service(adapter)
    with anyio.CancelScope() as caller, pytest.raises(ProvidersExhausted):
        await service.open_stream(_ask())
    assert adapter.closed and _in_flight(service) == 0


@pytest.mark.asyncio
async def test_a_provider_shows_the_state_its_callers_meet():
    """The one tenant that calls it is refused by a breaker of its own: the provider's is closed, and serves nobody."""
    service = _service(FakeAdapter(ProviderError.unavailable("openai", "down")))
    service.register_circuit_breaker("openai", CircuitBreaker("openai", failure_threshold=5, cooldown_seconds=30))

    def shown() -> float | None:
        return REGISTRY.get_sample_value("inferroute_circuit_breaker_state", {"provider": "openai"})

    assert shown() == 0
    for _ in range(5):
        with pytest.raises(ProvidersExhausted):
            await service.route(_ask(), {TENANT_HEADER: "alone"})
    assert shown() == 1  # open


@pytest.mark.asyncio
async def test_the_latency_strategy_learns_from_the_calls_it_routed():
    registry = ProviderRegistry(strategy_name="latency_aware")
    for provider_id, latency_ms in (("slow", 900.0), ("fast", 100.0)):
        answer = reply(provider=provider_id, latency_ms=latency_ms)
        registry.register(provider_id, FakeAdapter(answer), "", default_model="gpt-4o-mini", model_patterns=("gpt-*",))
    service = RoutingService(registry)
    for provider_id in ("slow", "fast"):  # each asked once, by an experiment's choice
        await service.route(_ask(), preferred_provider=provider_id)
    assert {(await service.route(_ask())).provider for _ in range(5)} == {"fast"}


@pytest.mark.asyncio
async def test_shutting_down_closes_every_providers_connections():
    closed = []

    class Closes(FakeAdapter):
        async def close(self):
            closed.append(self)

    registry = ProviderRegistry(strategy_name="round_robin")
    adapters = [Closes(), Closes()]
    for provider_id, adapter in zip(("a", "b"), adapters, strict=True):
        registry.register(provider_id, adapter, "", default_model="m")
    await RoutingService(registry).close()
    assert closed == adapters


# -- which of the providers that serve a named model goes first --------------------------------------------


def _three(strategy: dict) -> RoutingService:
    """Two providers whose own model is gpt-4o-mini, and between them one that only serves it too."""
    registry = ProviderRegistry(**strategy)
    for provider_id, default, tier in (("first", "gpt-4o-mini", "premium"), ("other", "gpt-4o", "standard"),
                                       ("second", "gpt-4o-mini", "cheap")):
        registry.register(provider_id, FakeAdapter(reply(provider=provider_id)), "", default_model=default,
                          model_patterns=("gpt-*",), tier=tier)
    return RoutingService(registry)


async def _orders(service: RoutingService, calls: int) -> list[list[str]]:
    return [[p.provider_id for p in (await service.plan(_ask("gpt-4o-mini"))).providers] for _ in range(calls)]


@pytest.mark.asyncio
async def test_calls_that_name_a_model_take_turns_among_the_providers_it_is_the_default_of():
    assert await _orders(_three({"strategy_name": "round_robin"}), 3) == [
        ["first", "second", "other"], ["second", "first", "other"], ["first", "second", "other"]]


@pytest.mark.asyncio
async def test_the_tiers_do_not_reorder_a_call_that_names_its_model():
    """"hi" is a prompt for the cheap tier when the gateway chooses the model; here the caller has."""
    assert await _orders(_three({"strategy": IntelligenceAware()}), 2) == [["first", "second", "other"]] * 2
