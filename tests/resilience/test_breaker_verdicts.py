"""Every half-open breaker reaches a verdict (RR-1).

After its cooldown an open breaker lets one test call through ("half-open"),
and only that call's verdict closes or reopens it. A test call that ends
with no verdict used to keep the test slot for good: a call refused before
sending (UNSUPPORTED), one cancelled (shutdown, a caller's deadline), or one
the retry budget stopped after the slot was taken. Every later call to that
provider was then a 503, for every tenant, until the gateway restarted,
while the health checker said the provider was healthy.

Now such a call gives its slot back, and only a call that holds the slot
can (a call let in before the breaker opened holds none); a slot held past
the half-open time limit reopens the breaker for a new test later. A passing
health probe changes nothing: the test call stays the breaker's verdict.
"""
import asyncio

import pytest

from app.adapters.errors import ProviderError
from app.gateway.models import InferRouteResponse, InferRouteUsage
from app.resilience.circuit_breaker import CircuitBreaker, CircuitBreakerState
from app.resilience.failover import FailoverChain, ProvidersExhausted
from app.resilience.retry_budget import RetryBudget

COOLDOWN_S = 15
HALF_OPEN_TIMEOUT_S = 60


class Clock:
    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now


class P:
    def __init__(self, provider_id: str):
        self.provider_id = provider_id


def _reply() -> InferRouteResponse:
    return InferRouteResponse(id="r", model="m", content="ok", provider="a",
                              usage=InferRouteUsage(input_tokens=1, output_tokens=1))


def _breaker(clock: Clock) -> CircuitBreaker:
    return CircuitBreaker("a", failure_threshold=1, cooldown_seconds=COOLDOWN_S, half_open_max_calls=1,
                          half_open_timeout_s=HALF_OPEN_TIMEOUT_S, clock=clock)


async def _opened_and_cooled(clock: Clock) -> CircuitBreaker:
    """A breaker that has opened and waited out its cooldown: its next call is the test."""
    breaker = _breaker(clock)
    await breaker.record_failure()
    assert breaker.state is CircuitBreakerState.OPEN
    clock.now += COOLDOWN_S
    assert breaker.state is CircuitBreakerState.HALF_OPEN
    return breaker


async def _served(chain: FailoverChain) -> InferRouteResponse:
    async def ok(provider):
        return _reply()
    return await chain.execute([P("a")], ok)


# ----------------------------------------------------------------------
# A test call with no verdict gives the slot back
# ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_cancelled_test_call_gives_its_slot_back():
    clock = Clock()
    breaker = await _opened_and_cooled(clock)
    chain = FailoverChain({"a": breaker}, RetryBudget(max_concurrent=10))
    started = asyncio.Event()

    async def hangs(provider):
        started.set()
        await asyncio.Event().wait()

    task = asyncio.ensure_future(chain.execute([P("a")], hangs))
    await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    # The next call is the test, and its success closes the breaker.
    assert (await _served(chain)).content == "ok"
    assert breaker.state is CircuitBreakerState.CLOSED


@pytest.mark.asyncio
async def test_a_test_call_refused_before_sending_gives_its_slot_back():
    clock = Clock()
    breaker = await _opened_and_cooled(clock)
    chain = FailoverChain({"a": breaker}, RetryBudget(max_concurrent=10))

    async def refused(provider):
        raise ProviderError.unsupported(provider.provider_id, "seed is not supported", param="seed")

    with pytest.raises(ProvidersExhausted):
        await chain.execute([P("a")], refused)

    assert (await _served(chain)).content == "ok"
    assert breaker.state is CircuitBreakerState.CLOSED


@pytest.mark.asyncio
async def test_a_test_slot_the_retry_budget_stopped_is_given_back():
    clock = Clock()
    breaker = await _opened_and_cooled(clock)
    budget = RetryBudget(max_concurrent=1)
    assert await budget.acquire()  # another call holds the only budget slot
    chain = FailoverChain({"a": breaker}, budget)

    with pytest.raises(ProvidersExhausted) as refused:  # the gateway's own limit, not an open breaker
        await _served(chain)
    assert [e.code for e in refused.value.held_back] == ["gateway_overloaded"]
    await budget.release()

    assert (await _served(chain)).content == "ok"
    assert breaker.state is CircuitBreakerState.CLOSED


# ----------------------------------------------------------------------
# Half-open is time-limited
# ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_test_call_with_no_verdict_past_the_limit_reopens_the_breaker_for_a_new_test():
    clock = Clock()
    breaker = await _opened_and_cooled(clock)
    assert await breaker.can_execute()  # the test call goes out, and nothing ever reports on it
    assert not await breaker.can_execute()

    clock.now += HALF_OPEN_TIMEOUT_S
    assert breaker.state is CircuitBreakerState.OPEN  # no verdict in time: open again
    assert not await breaker.can_execute()

    clock.now += COOLDOWN_S
    assert breaker.state is CircuitBreakerState.HALF_OPEN
    assert await breaker.can_execute()  # a new test
    await breaker.record_success()
    assert breaker.state is CircuitBreakerState.CLOSED


@pytest.mark.asyncio
async def test_a_test_call_within_the_limit_keeps_the_breaker_half_open():
    clock = Clock()
    breaker = await _opened_and_cooled(clock)
    assert await breaker.can_execute()
    clock.now += HALF_OPEN_TIMEOUT_S - 1
    assert breaker.state is CircuitBreakerState.HALF_OPEN
    assert not await breaker.can_execute()


# ----------------------------------------------------------------------
# Only the call that holds the test slot hands it back
# ----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_calls_let_in_before_the_breaker_opened_do_not_free_the_test_slot():
    # A shutdown cancels every call in flight. Those let in while the breaker
    # was closed hold no test slot: each handing one back let another test
    # call out, five at once here where the breaker allows one.
    clock = Clock()
    breaker = _breaker(clock)
    old_calls = [await breaker.admit() for _ in range(4)]  # let in while closed, still running
    await breaker.record_failure()  # another call failed: open
    clock.now += COOLDOWN_S
    test_call = await breaker.admit()
    assert test_call is not None and breaker.state is CircuitBreakerState.HALF_OPEN

    for admission in old_calls:
        await breaker.record_no_verdict(admission)
        assert await breaker.admit() is None  # still one test call out

    await breaker.record_no_verdict(test_call)  # the test call itself does give it back
    assert await breaker.admit() is not None


@pytest.mark.asyncio
async def test_a_test_call_from_an_earlier_round_does_not_free_the_current_test_slot():
    clock = Clock()
    breaker = await _opened_and_cooled(clock)
    lost_test = await breaker.admit()
    clock.now += HALF_OPEN_TIMEOUT_S  # overdue: open again
    assert breaker.state is CircuitBreakerState.OPEN
    clock.now += COOLDOWN_S
    current_test = await breaker.admit()
    assert current_test is not None

    await breaker.record_no_verdict(lost_test)  # the lost call ends at last, with no verdict

    assert await breaker.admit() is None  # the current test keeps its slot
