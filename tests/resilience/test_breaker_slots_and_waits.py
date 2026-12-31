"""Whose turn a test call is, what a refused caller is told to wait, and what a breaker forgets, to the second.

By a clock the test moves. What opens a breaker is in test_shared_breakers.py and test_fair_breakers.py.
"""
import pytest

from app.resilience import breakers as breakers_module
from app.resilience.breakers import BreakerBoard
from app.resilience.circuit_breaker import CircuitBreaker, CircuitBreakerState
from tests.fake_clock import FakeClock

CLOSED, OPEN = CircuitBreakerState.CLOSED, CircuitBreakerState.OPEN


def _breaker(clock: FakeClock, **settings) -> CircuitBreaker:
    options = dict(failure_threshold=2, cooldown_seconds=15, half_open_max_calls=1, half_open_timeout_s=150, clock=clock,
                   failure_rate=0.5, minimum_calls=100, window_s=60, max_cooldown_s=240)
    return CircuitBreaker("p", **{**options, **settings})


async def _opened(clock: FakeClock, **settings) -> CircuitBreaker:
    breaker = _breaker(clock, **settings)
    for tenant in ("a", "b"):
        await breaker.record_failure(source=tenant)
    assert breaker.state is OPEN
    return breaker


@pytest.mark.asyncio
async def test_a_refused_caller_is_told_the_rest_of_the_cooldown_to_the_last_moment():
    clock = FakeClock()
    breaker = await _opened(clock)
    assert breaker.seconds_until_admitted("a") == 15
    clock.advance(14.75)
    assert breaker.seconds_until_admitted("a") == 0.25
    clock.advance(0.25)
    assert breaker.seconds_until_admitted("a") == 0 and await breaker.admit("a")


@pytest.mark.asyncio
async def test_a_tenant_whose_test_failed_waits_its_whole_turn():
    clock = FakeClock()
    breaker = await _opened(clock)
    clock.advance(15)
    await breaker.record_failure(await breaker.admit("a"), "a")
    assert breaker.seconds_until_admitted("a") == 15 and breaker.seconds_until_admitted("b") == 0
    await breaker.record_failure(await breaker.admit("b"), "b")  # open for 30 s now, and both go 15 s after the others
    assert breaker.seconds_until_admitted("a") == 45 and breaker.seconds_until_admitted("c") == 30
    clock.advance(44.5)
    assert await breaker.admit("a") is None and breaker.seconds_until_admitted("a") == 0.5
    clock.advance(0.5)
    assert await breaker.admit("a")


@pytest.mark.asyncio
async def test_a_tenant_makes_every_test_call_of_its_round_but_the_last():
    """A lone tenant need not wait for one long call; and its long calls never keep every other tenant waiting."""
    clock = FakeClock()
    breaker = await _opened(clock, half_open_max_calls=3)
    clock.advance(15)
    assert await breaker.admit("a") and breaker.seconds_until_admitted("a") == 0
    second = await breaker.admit("a")
    assert second and await breaker.admit("a") is None and breaker.seconds_until_admitted("a") == 1
    await breaker.record_no_verdict(second)  # handed back: it may make another
    assert await breaker.admit("a") and await breaker.admit("a") is None
    assert breaker.seconds_until_admitted("b") == 0
    others = await breaker.admit("b")
    assert others and await breaker.admit("c") is None
    await breaker.record_success(others, "b")
    assert breaker.state is CLOSED


@pytest.mark.asyncio
@pytest.mark.parametrize("times", [1, 2])
async def test_a_test_slot_handed_back_is_one_slot_however_often_it_is_handed_back(times):
    clock = FakeClock()
    breaker = await _opened(clock)
    clock.advance(15)
    admission = await breaker.admit("a")
    for _ in range(times):
        await breaker.record_no_verdict(admission)
    # One call tests a provider that may still be down, not two.
    assert await breaker.admit("a") and await breaker.admit("b") is None


@pytest.mark.asyncio
async def test_one_tenant_s_failures_count_for_half_of_an_even_threshold():
    breaker = _breaker(FakeClock(), failure_threshold=4)
    for _ in range(10):
        await breaker.record_failure(source="a")
    await breaker.record_failure(source="b")
    assert breaker.state is CLOSED  # 2 of the 4, and one unlucky call of another's
    await breaker.record_failure(source="b")
    assert breaker.state is OPEN


@pytest.mark.asyncio
async def test_a_reset_breaker_starts_as_a_new_one():
    clock = FakeClock()
    breaker = await _opened(clock)
    clock.advance(15)
    await breaker.record_failure(await breaker.admit("a"), "a")
    breaker.reset()
    await breaker.record_failure(source="a")
    assert breaker.state is CLOSED  # the failures before it do not count
    await breaker.record_failure(source="b")
    assert (breaker.state, breaker.cooldown_s) == (OPEN, 15)  # nor do the openings


# -- A deployment's breaker and the tenant's own, together ---------------------------------


@pytest.mark.asyncio
async def test_a_tenant_s_own_test_slot_comes_back_when_the_shared_breaker_refuses():
    clock = FakeClock()
    board = BreakerBoard({"p": _breaker(clock, half_open_timeout_s=1_000)})
    for _ in range(2):
        await board.gate("p", tenant="a").failed()  # its own breaker opens, the shared one does not
    clock.advance(10)
    await board.gate("p", tenant="b").failed()  # now the shared one does: 5 s behind
    clock.advance(5)
    gate = board.gate("p", tenant="a")
    assert not await gate.admit() and not gate.refused_for_tenant  # its own let it through, the shared one did not
    clock.advance(10)
    assert await board.gate("p", tenant="a").admit()  # both have cooled down, and no slot was lost on the way


@pytest.mark.asyncio
async def test_a_tenant_s_own_test_slot_comes_back_when_its_call_was_never_made():
    clock = FakeClock()
    board = BreakerBoard({"p": _breaker(clock)})
    for _ in range(2):
        await board.gate("p", tenant="a").failed()
    clock.advance(15)
    gate = board.gate("p", tenant="a")
    assert await gate.admit()
    await gate.no_verdict()  # cancelled, or stopped before it was sent
    assert await board.gate("p", tenant="a").admit()


@pytest.mark.asyncio
async def test_a_provider_that_is_back_shows_closed_when_its_calls_belong_to_no_tenant():
    clock = FakeClock()
    board = BreakerBoard({"p": _breaker(clock)})
    for _ in range(2):
        await board.gate("p").failed()
    assert board.state_of("p") is OPEN
    clock.advance(15)
    gate = board.gate("p")
    assert await gate.admit()
    await gate.succeeded()
    assert board.state_of("p") is CLOSED


@pytest.mark.asyncio
@pytest.mark.parametrize("bound, who", [("MAX_DEPLOYMENT_BREAKERS", ("m{}", None)), ("MAX_TENANT_BREAKERS", (None, "t{}"))],
                         ids=["models", "tenants"])
async def test_past_the_bound_the_breaker_used_longest_ago_is_forgotten_not_the_oldest(monkeypatch, bound, who):
    monkeypatch.setattr(breakers_module, bound, 2)
    board = BreakerBoard({"p": _breaker(FakeClock(), failure_threshold=2)})

    def gate(n: int):
        model, tenant = (part and part.format(n) for part in who)
        return board.gate("p", model, tenant)

    await gate(1).failed()
    await gate(2).failed()
    gate(1)  # in use again
    await gate(3).failed()  # one must go: 2
    await gate(1).failed()
    again = gate(1)
    assert not await again.admit()  # its first failure was not forgotten
    assert again.refused_for_tenant == (who[1] is not None)


@pytest.mark.asyncio
async def test_a_provider_without_a_breaker_is_never_waited_for():
    gate = BreakerBoard({}).gate("p", "m", "t")
    assert await gate.admit() and gate.seconds_until_admitted() == 0
