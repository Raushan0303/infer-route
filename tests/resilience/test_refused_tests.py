"""A refused call says nothing about a provider that is being tested, and keeps nobody out either (ROUTE-N3).

A 400 or a 429 comes from the front door within a tenth of a second. As the
answer to a test call it closed the breaker, so a provider whose streams
stalled had all of them back: with one refusal in ten calls it got 288 of
them in half an hour, and 16 without any. Now a refused test call is no
verdict. What that must not cost: a provider that is well again behind a
crowd of bad requests has to come back as fast. By a clock the test moves.
"""
import heapq
import itertools
import random

import pytest

from app.resilience.breakers import BreakerBoard
from app.resilience.circuit_breaker import PROVEN_AFTER_S, CircuitBreaker, CircuitBreakerState
from tests.fake_clock import FakeClock

CLOSED, OPEN, HALF_OPEN = CircuitBreakerState.CLOSED, CircuitBreakerState.OPEN, CircuitBreakerState.HALF_OPEN
COOLDOWN_S = 15


async def _half_open(clock: FakeClock, **settings) -> CircuitBreaker:
    options = dict(failure_threshold=5, cooldown_seconds=COOLDOWN_S, half_open_max_calls=3, half_open_timeout_s=150,
                   clock=clock, failure_rate=0.5, minimum_calls=10, window_s=60, max_cooldown_s=300)
    breaker = CircuitBreaker("p", **{**options, **settings})
    for tenant in "xyxyx":
        await breaker.record_failure(source=tenant)
    assert breaker.state is OPEN
    clock.advance(COOLDOWN_S)
    return breaker


async def _refused(breaker: CircuitBreaker, tenant: str | None = "bad") -> None:
    admission = await breaker.admit(tenant)
    assert admission is not None
    await breaker.record_refusal(admission, tenant)


async def _answered(breaker: CircuitBreaker, tenant: str | None = "good") -> None:
    admission = await breaker.admit(tenant)
    assert admission is not None
    await breaker.record_success(admission, tenant)


@pytest.mark.asyncio
async def test_a_refused_test_call_gives_its_place_back_and_the_first_good_one_closes_it():
    breaker = await _half_open(FakeClock())
    for _ in range(50):  # with nothing but refused calls it stays as it is, and lets each of them through
        await _refused(breaker)
        assert breaker.state is HALF_OPEN and breaker.seconds_until_admitted("bad") == 0
    await _answered(breaker)
    assert breaker.state is CLOSED


@pytest.mark.asyncio
async def test_a_refusal_neither_undoes_a_failed_test_nor_counts_as_one():
    breaker = await _half_open(clock := FakeClock())
    await breaker.record_failure(await breaker.admit("a"), "a")
    await _refused(breaker, "b")
    assert (breaker.state, breaker.cooldown_s) == (HALF_OPEN, COOLDOWN_S)
    clock.advance(1)
    await breaker.record_failure(await breaker.admit("c"), "c")
    assert (breaker.state, breaker.cooldown_s) == (OPEN, 2 * COOLDOWN_S)


@pytest.mark.asyncio
@pytest.mark.parametrize("places", [3, 2])
async def test_a_tenant_refused_leaves_the_last_place_to_the_others_for_a_cooldown(places):
    breaker = await _half_open(clock := FakeClock(), half_open_max_calls=places)
    await _refused(breaker)
    for tenant in "ab"[:places - 1]:
        assert await breaker.admit(tenant)
    assert await breaker.admit("bad") is None and breaker.seconds_until_admitted("good") == 0
    clock.advance(COOLDOWN_S - 0.1)
    assert await breaker.admit("bad") is None
    clock.advance(0.1)
    assert await breaker.admit("bad")


@pytest.mark.asyncio
async def test_where_there_is_one_place_it_leaves_that_for_a_second_to_another_who_found_it_taken():
    breaker = await _half_open(clock := FakeClock(), half_open_max_calls=1)
    admission = await breaker.admit("bad")
    assert await breaker.admit("good") is None
    await breaker.record_refusal(admission, "bad")
    assert await breaker.admit("bad") is None and breaker.seconds_until_admitted("bad") == 1
    assert breaker.seconds_until_admitted("good") == 0
    clock.advance(0.9)
    assert await breaker.admit("bad") is None
    clock.advance(0.1)
    await _refused(breaker)
    await _answered(breaker)
    assert breaker.state is CLOSED


@pytest.mark.asyncio
async def test_the_only_place_is_not_left_for_nobody():
    """A client that repairs its refused call at once was kept out for good: its good call always came in that second."""
    breaker = await _half_open(clock := FakeClock(), half_open_max_calls=1)
    await _refused(breaker)
    clock.advance(0.3)
    assert breaker.seconds_until_admitted("bad") == 0
    await _answered(breaker, "bad")
    assert breaker.state is CLOSED


@pytest.mark.asyncio
async def test_one_who_found_the_only_place_taken_is_waited_for_until_it_gets_in_or_a_cooldown_has_passed():
    breaker = await _half_open(clock := FakeClock(), half_open_max_calls=1)
    for gets_in in (True, False):
        admission = await breaker.admit("bad")
        assert await breaker.admit("other") is None and await breaker.admit("bad") is None
        await breaker.record_refusal(admission, "bad")
        assert await breaker.admit("bad") is None
        if gets_in:
            await _refused(breaker, "other")
        else:
            clock.advance(COOLDOWN_S - 0.1)
            await _refused(breaker)
            assert await breaker.admit("bad") is None
            clock.advance(0.1)
        await _refused(breaker)  # nobody waits any more
        clock.advance(1)


@pytest.mark.asyncio
async def test_a_tenant_that_leaves_the_only_place_does_not_wait_for_it():
    """Else two that each repair a refused call at once would keep each other out, with the place free."""
    breaker = await _half_open(FakeClock(), half_open_max_calls=1)
    admission = await breaker.admit("a")
    assert await breaker.admit("b") is None
    await breaker.record_refusal(admission, "a")
    assert await breaker.admit("a") is None  # left to b
    await _refused(breaker, "b")
    await _answered(breaker, "b")
    assert breaker.state is CLOSED


@pytest.mark.asyncio
async def test_two_who_wait_for_the_only_place_are_remembered_and_forgotten_when_it_closes():
    breaker = await _half_open(FakeClock(), half_open_max_calls=1)
    admission = await breaker.admit("bad")
    for number in range(100):
        assert await breaker.admit(f"t{number}") is None
    assert list(breaker._found_it_full) == ["t98", "t99"]  # whichever of them asks, another one waits
    await breaker.record_success(admission, "bad")
    assert breaker.state is CLOSED and breaker._found_it_full == {}


@pytest.mark.asyncio
async def test_only_a_refused_test_call_costs_its_tenant_the_last_place():
    """Not a call of the time before the outage, which is refused while others are tested."""
    breaker = await _half_open(clock := FakeClock())
    before = await breaker.admit("a")
    await breaker.record_success(before, "a")
    old = await breaker.admit("bad")  # while it is closed
    for tenant in "xyxyx":
        await breaker.record_failure(source=tenant)
    clock.advance(breaker.cooldown_s)
    assert await breaker.admit("a") and await breaker.admit("b")
    await breaker.record_refusal(old, "bad")
    assert breaker.state is HALF_OPEN and await breaker.admit("bad")


@pytest.mark.asyncio
async def test_who_was_refused_is_forgotten_when_it_closes_and_after_a_cooldown():
    breaker = await _half_open(clock := FakeClock())
    for number in range(100):
        await _refused(breaker, f"t{number}")
        clock.advance(1)
    assert len(breaker._refused_tests) == COOLDOWN_S
    await _answered(breaker)
    for tenant in "xyxyx":
        await breaker.record_failure(source=tenant)
    clock.advance(1)  # not a cooldown since t99 was refused: what it was refused in is over
    assert breaker.state is OPEN and breaker._refused_tests == {}


@pytest.mark.asyncio
async def test_a_test_stream_refused_after_it_ran_on_had_shown_that_the_model_answers():
    breaker = await _half_open(clock := FakeClock())
    admission = await breaker.admit("a")
    await breaker.record_start(admission)
    clock.advance(PROVEN_AFTER_S)
    breaker.record_going_on(admission, waiting=True)
    await breaker.record_refusal(admission, "a")
    assert breaker.state is CLOSED


@pytest.mark.asyncio
async def test_a_breaker_without_tenants_gives_the_place_back_as_well():
    breaker = await _half_open(FakeClock(), half_open_max_calls=1)
    await _refused(breaker, None)
    assert breaker.state is HALF_OPEN and breaker._refused_tests == {}
    await _answered(breaker, None)
    assert breaker.state is CLOSED


# -- through the gates, as the calls of a gateway take them ------------------------------------------------------------
@pytest.mark.asyncio
async def test_a_refusal_is_no_verdict_on_the_tenants_own_breaker_either():
    clock = FakeClock()
    board = BreakerBoard({"p": CircuitBreaker("p", clock=clock)})
    for _ in range(20):  # nine failures in ten, all of one tenant's: its own breaker opens, and nobody else's
        await board.gate("p", None, "bad").failed()
    own = board.gate("p", None, "bad")._own_now(create=False)
    assert own.state is OPEN
    clock.advance(own.cooldown_s)
    gate = board.gate("p", None, "bad")
    assert await gate.admit()
    await gate.refused()
    assert own.state is HALF_OPEN and own._tests == []
    gate = board.gate("p", None, "bad")
    assert await gate.admit()
    await gate.succeeded()
    assert own.state is CLOSED


@pytest.mark.asyncio
async def test_a_refusal_makes_no_breaker_for_a_tenant_that_never_failed():
    """Else anybody could fill the board, which keeps so many tenants at most, with bad requests."""
    board = BreakerBoard({"p": CircuitBreaker("p", clock=FakeClock())})
    gate = board.gate("p", None, "bad")
    assert await gate.admit()
    await gate.refused()
    assert len(board._tenants) == 0
    await board.gate("p", None, "bad").failed()
    assert len(board._tenants) == 1


async def _well_again_behind_a_crowd(seed: int, *, crowd: int, places: int) -> tuple[float, int]:
    """How long until the breaker of a provider that is well again closes, and how many good calls it turned away.

    Each tenant of the crowd has 50 calls a second refused, 0.2 s after they
    are sent. Three others make a call every five seconds in all, and get
    their answer after two.
    """
    rng, clock = random.Random(seed), FakeClock()
    breaker = await _half_open(clock, half_open_max_calls=places)
    board, began, order, turned_away = BreakerBoard({"p": breaker}), clock(), itertools.count(), 0
    ahead: list[tuple] = [(began + rng.expovariate(50), next(order), "asks", f"bad-{n}", None) for n in range(crowd)]
    ahead.append((began + rng.expovariate(0.2), next(order), "asks", "good", None))
    heapq.heapify(ahead)
    while breaker.state is not CLOSED:
        at, _, what, tenant, gate = heapq.heappop(ahead)
        clock.advance(at - clock())
        if at - began > 600:
            break
        if what == "asks":
            good = tenant == "good"
            gate = board.gate("p", None, f"good-{rng.randrange(3)}" if good else tenant)
            if await gate.admit():
                heapq.heappush(ahead, (at + (2 if good else 0.2), next(order), "is answered", tenant, gate))
            else:
                turned_away += good
            heapq.heappush(ahead, (at + rng.expovariate(0.2 if good else 50), next(order), "asks", tenant, None))
        elif tenant == "good":
            await gate.succeeded()
        else:
            await gate.refused()
    return clock() - began, turned_away


@pytest.mark.asyncio
@pytest.mark.parametrize("crowd, places", [(5, 3), (1, 1), (2, 1)])
async def test_a_provider_well_again_is_back_soon_however_many_bad_requests_come_with_the_good_ones(crowd, places):
    """The first good call is let in within seconds: without a place kept for it, half of the runs took over 45 s.

    Where there is one place, a good call may have to find it taken once before it is kept for the next.
    """
    runs = [await _well_again_behind_a_crowd(seed, crowd=crowd, places=places) for seed in range(10)]
    assert max(took_s for took_s, _ in runs) < 45
    assert sum(turned_away for _, turned_away in runs) <= (10 if places > 1 else 20)
