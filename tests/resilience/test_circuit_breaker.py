import time

import pytest
from prometheus_client import REGISTRY

from app.resilience.circuit_breaker import CircuitBreaker, CircuitBreakerState
from tests.fake_clock import FakeClock


@pytest.mark.asyncio
async def test_circuit_breaker_starts_closed():
    cb = CircuitBreaker("test_provider")
    assert cb.state == CircuitBreakerState.CLOSED
    assert await cb.can_execute() is True


@pytest.mark.asyncio
async def test_opens_after_threshold_failures():
    cb = CircuitBreaker("test_provider", failure_threshold=5, cooldown_seconds=15)
    for _ in range(5):
        await cb.record_failure()

    assert cb.state == CircuitBreakerState.OPEN
    assert await cb.can_execute() is False


@pytest.mark.asyncio
async def test_half_open_after_cooldown():
    clock = FakeClock()
    cb = CircuitBreaker("test_provider", failure_threshold=3, cooldown_seconds=1, clock=clock)

    for _ in range(3):
        await cb.record_failure()
    assert cb.state == CircuitBreakerState.OPEN

    clock.advance(1.1)  # past the cooldown, without waiting for it
    assert cb.state == CircuitBreakerState.HALF_OPEN
    assert await cb.can_execute() is True  # probe allowed


@pytest.mark.asyncio
async def test_half_open_closes_on_success():
    clock = FakeClock()
    cb = CircuitBreaker("test_provider", failure_threshold=3, cooldown_seconds=1, clock=clock)

    for _ in range(3):
        await cb.record_failure()

    clock.advance(1.1)  # past the cooldown, without waiting for it
    assert cb.state == CircuitBreakerState.HALF_OPEN

    await cb.can_execute()  # consume the probe call
    await cb.record_success()
    assert cb.state == CircuitBreakerState.CLOSED


@pytest.mark.asyncio
async def test_half_open_back_to_open_on_failure():
    clock = FakeClock()
    cb = CircuitBreaker("test_provider", failure_threshold=3, cooldown_seconds=1, clock=clock)

    for _ in range(3):
        await cb.record_failure()

    clock.advance(1.1)  # past the cooldown, without waiting for it
    assert cb.state == CircuitBreakerState.HALF_OPEN

    await cb.can_execute()
    await cb.record_failure()
    assert cb.state == CircuitBreakerState.OPEN


@pytest.mark.asyncio
async def test_success_resets_failure_count():
    cb = CircuitBreaker("test_provider", failure_threshold=5, cooldown_seconds=15)

    for _ in range(3):
        await cb.record_failure()

    await cb.record_success()
    assert cb.state == CircuitBreakerState.CLOSED

    # 3 more failures should not trip (count reset)
    for _ in range(3):
        await cb.record_failure()
    assert cb.state == CircuitBreakerState.CLOSED


def breaker_gauge(provider_id):
    return REGISTRY.get_sample_value("inferroute_circuit_breaker_state", {"provider": provider_id})


@pytest.mark.asyncio
async def test_the_state_gauge_follows_every_state_change():
    clock = FakeClock()
    cb = CircuitBreaker("cb_gauge", failure_threshold=2, cooldown_seconds=10, clock=clock)
    assert breaker_gauge("cb_gauge") == 0  # CLOSED
    await cb.record_failure()
    assert breaker_gauge("cb_gauge") == 0
    await cb.record_failure()
    assert breaker_gauge("cb_gauge") == 1  # OPEN
    clock.advance(10)
    assert cb.state == CircuitBreakerState.HALF_OPEN
    assert breaker_gauge("cb_gauge") == 2  # moved by the read that found the cooldown over
    await cb.record_failure()
    assert breaker_gauge("cb_gauge") == 1  # the trial call failed: OPEN again
    clock.advance(20)  # for twice the cooldown, since it opened again
    assert await cb.can_execute()
    await cb.record_success()
    assert breaker_gauge("cb_gauge") == 0  # CLOSED


@pytest.mark.asyncio
async def test_a_reset_breaker_shows_closed():
    cb = CircuitBreaker("cb_reset", failure_threshold=1, cooldown_seconds=60)
    await cb.record_failure()
    assert breaker_gauge("cb_reset") == 1
    cb.reset()
    assert breaker_gauge("cb_reset") == 0


@pytest.mark.asyncio
async def test_a_reset_breaker_starts_again_from_the_first_cooldown():
    clock = FakeClock()
    cb = CircuitBreaker("test_provider", failure_threshold=1, cooldown_seconds=15, clock=clock)
    for _ in range(2):  # opens, and opens again for twice as long
        clock.advance(cb.cooldown_s)
        assert await cb.can_execute()
        await cb.record_failure()
    assert cb.cooldown_s == 30
    cb.reset()
    assert cb.cooldown_s == 15
    await cb.record_failure()
    assert cb.cooldown_s == 15


def test_it_runs_on_a_clock_nobody_can_set():
    """By the time of day, a clock set back an hour while it was open held it open, and Retry-After said 3615 s (ROUTE-N4)."""
    before = time.monotonic()
    for breaker in (CircuitBreaker("p"), CircuitBreaker("p").spawn("a tenant's own")):
        assert before <= breaker._clock() <= time.monotonic()
        assert before <= breaker._window._clock() <= time.monotonic()
