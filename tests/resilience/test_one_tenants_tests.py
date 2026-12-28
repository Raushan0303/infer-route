"""After an outage one tenant's failing calls keep the provider shut for nobody else (SHARE-N1).

Three test calls may be out at once, so that a provider that works again is
not shut for as long as one long call takes (ROUTE-B2). The first of them to
fail used to open the breaker again, for twice as long: a tenant whose calls
fail at once (a prompt the server answers with a 500) joined each round, and
the good calls out beside it no longer counted. By a clock the test moves.
"""
import heapq
import itertools
import random

import pytest

from app.resilience.breakers import BreakerBoard
from app.resilience.circuit_breaker import CircuitBreaker, CircuitBreakerState
from tests.fake_clock import FakeClock

CLOSED, OPEN, HALF_OPEN = CircuitBreakerState.CLOSED, CircuitBreakerState.OPEN, CircuitBreakerState.HALF_OPEN
COOLDOWN_S = 15


def _breaker(clock: FakeClock, **settings) -> CircuitBreaker:
    options = dict(failure_threshold=5, cooldown_seconds=COOLDOWN_S, half_open_max_calls=3, half_open_timeout_s=150,
                   clock=clock, failure_rate=0.5, minimum_calls=10, window_s=60, max_cooldown_s=300)
    return CircuitBreaker("p", **{**options, **settings})


async def _half_open(clock: FakeClock, **settings) -> CircuitBreaker:
    breaker = _breaker(clock, **settings)
    for tenant in "xyxyx":
        await breaker.record_failure(source=tenant)
    assert breaker.state is OPEN
    clock.advance(COOLDOWN_S)
    return breaker


@pytest.mark.asyncio
async def test_a_good_test_call_closes_it_though_another_tenants_failed_first():
    breaker = await _half_open(clock := FakeClock())
    good, bad = await breaker.admit("good"), await breaker.admit("bad")
    await breaker.record_failure(bad, "bad")
    assert breaker.state is HALF_OPEN
    clock.advance(20)
    await breaker.record_success(good, "good")
    assert breaker.state is CLOSED


@pytest.mark.asyncio
async def test_one_tenants_failed_tests_never_lengthen_the_cooldown_however_many():
    breaker = await _half_open(clock := FakeClock())
    for _ in range(20):
        await breaker.record_failure(await breaker.admit("bad"), "bad")
        assert (breaker.state, breaker.cooldown_s) == (HALF_OPEN, COOLDOWN_S)
        assert await breaker.admit("bad") is None and breaker.seconds_until_admitted("bad") == COOLDOWN_S
        assert breaker.seconds_until_admitted("good") == 0  # at any time, and with every slot free
        clock.advance(COOLDOWN_S)


@pytest.mark.asyncio
async def test_failed_tests_of_two_tenants_open_it_for_twice_as_long():
    breaker = await _half_open(clock := FakeClock())
    await breaker.record_failure(await breaker.admit("a"), "a")
    clock.advance(100)  # whenever the second one fails: a provider that hangs takes 120 s to
    await breaker.record_failure(await breaker.admit("b"), "b")
    assert (breaker.state, breaker.cooldown_s) == (OPEN, 2 * COOLDOWN_S)
    clock.advance(2 * COOLDOWN_S)
    await breaker.record_failure(await breaker.admit("c"), "c")
    assert breaker.state is HALF_OPEN  # the failures of the round before do not count with it


@pytest.mark.asyncio
async def test_a_test_call_still_out_closes_the_breaker_two_others_opened_again():
    """Its answer is newer than their failures. One of the round before that is not."""
    breaker = await _half_open(clock := FakeClock(), half_open_max_calls=4)
    good, late = await breaker.admit("good"), await breaker.admit("late")
    for tenant in "ab":
        await breaker.record_failure(await breaker.admit(tenant), tenant)
    assert breaker.state is OPEN
    await breaker.record_success(good, "good")
    assert breaker.state is CLOSED

    for tenant in "xyxyx":
        await breaker.record_failure(source=tenant)
    await breaker.record_success(late, "late")  # let out before it closed and opened again
    assert breaker.state is OPEN
    clock.advance(breaker.cooldown_s)
    old = await breaker.admit("old")
    for round_ in ("cd", "ef"):
        for tenant in round_:
            await breaker.record_failure(await breaker.admit(tenant), tenant)
        assert breaker.state is OPEN
        clock.advance(breaker.cooldown_s)
    await breaker.record_success(old, "old")
    assert breaker.state is HALF_OPEN


@pytest.mark.asyncio
async def test_every_tenant_whose_test_failed_leaves_each_later_round_to_the_others_first():
    breaker = await _half_open(clock := FakeClock())
    for round_ in ("ab", "cd"):
        for tenant in round_:
            await breaker.record_failure(await breaker.admit(tenant), tenant)
        clock.advance(breaker.cooldown_s)
    assert [breaker.seconds_until_admitted(tenant) for tenant in "abcde"] == [COOLDOWN_S] * 4 + [0]
    await breaker.record_success(await breaker.admit("e"), "e")
    for tenant in "xyxyx":
        await breaker.record_failure(source=tenant)
    clock.advance(breaker.cooldown_s)
    assert breaker.seconds_until_admitted("a") == 0  # forgotten once it closed


@pytest.mark.asyncio
async def test_a_failed_test_gives_its_slot_back():
    breaker = await _half_open(FakeClock())
    out = [await breaker.admit(tenant) for tenant in "abc"]
    assert await breaker.admit("d") is None
    await breaker.record_failure(out[0], "a")
    assert await breaker.admit("d") is not None and await breaker.admit("e") is None


@pytest.mark.asyncio
async def test_a_lone_tenant_calling_a_provider_that_is_down_shows_as_open():
    """No second tenant's failure opens the shared breaker again, and an operator must hear of it all the same."""
    clock = FakeClock()
    board = BreakerBoard({"p": _breaker(clock)})
    for tenant in "ababa":
        await board.gate("p", tenant=tenant).failed()
    for _ in range(2):  # its fourth and fifth failure
        clock.advance(COOLDOWN_S)
        gate = board.gate("p", tenant="a")
        assert await gate.admit()
        await gate.failed()
    assert board.deployment("p").state is HALF_OPEN and board.state_of("p") is OPEN
    assert await board.gate("p", tenant="b").admit()  # which holds nobody else back


async def _seconds_until_closed(seed: int, *, good: int, bad: int, takes_s: float, instances: int = 1) -> float:
    """The outage is over at 0. The good tenants' calls take `takes_s` and work, the bad ones' fail in 0.2 s; each
    calls again soon after, by way of any of the gateway's `instances`. When has every instance closed its breaker?"""
    rng, clock = random.Random(seed), FakeClock()
    boards = [BreakerBoard({"p": _breaker(clock)}) for _ in range(instances)]
    for board in boards:
        for tenant in "xyxyx":
            await board.gate("p", tenant=tenant).failed()
    start, order, events = clock(), itertools.count(), []

    def later(seconds: float, *event) -> None:
        heapq.heappush(events, (clock() + seconds, next(order), event))

    def call_soon(tenant: str) -> None:
        later(rng.expovariate(0.2 if tenant.startswith("good") else 5), tenant, None)

    for tenant in [f"good-{n}" for n in range(good)] + [f"bad-{n}" for n in range(bad)]:
        call_soon(tenant)
    while any(board.deployment("p").state is not CLOSED for board in boards) and clock() - start < 1000:
        at, _, (tenant, gate) = heapq.heappop(events)
        clock.advance(at - clock())
        if gate is None:
            gate = rng.choice(boards).gate("p", tenant=tenant)
            if await gate.admit():
                later(takes_s if tenant.startswith("good") else 0.2, tenant, gate)
            else:
                call_soon(tenant)
        else:
            await (gate.succeeded() if tenant.startswith("good") else gate.failed())
            call_soon(tenant)
    return clock() - start


@pytest.mark.asyncio
@pytest.mark.parametrize("good, bad, takes_s, instances, within_s", [
    (3, 0, 20, 1, 60), (3, 1, 20, 1, 60), (10, 1, 20, 1, 60), (3, 1, 100, 1, 140), (3, 2, 20, 1, 100),
    (3, 5, 20, 1, 250), (6, 1, 20, 2, 80)])
async def test_whatever_order_the_calls_come_in_the_breaker_closes_about_as_soon_as_without_the_bad_ones(
        good, bad, takes_s, instances, within_s):
    """Before: 200 of 200 orders with three good tenants and a busy bad one had it shut for an hour."""
    took = [await _seconds_until_closed(seed, good=good, bad=bad, takes_s=takes_s, instances=instances)
            for seed in range(25)]
    assert max(took) < within_s, sorted(took)[-5:]
