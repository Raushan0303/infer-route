"""A stream counts on the breakers once, by how it ends (ROUTE-C1).

Its start used to count as a success and its break as a failure. A provider that broke off four replies in
five never had five failures in a row, nor half of its calls failed: in ten minutes it was sent 1,650 to
1,780 of 2,400 streams, where it was sent 15 to 24 plain calls failing alike. By a clock the test moves.
"""
import heapq
import itertools
import random
from collections.abc import Callable

import pytest

from app.resilience.breakers import BreakerBoard, Gate
from app.resilience.circuit_breaker import (
    PROVEN_AFTER_S,
    Admission,
    CircuitBreaker,
    CircuitBreakerState,
    FailureWindow,
)
from tests.fake_clock import FakeClock

CLOSED, OPEN, HALF_OPEN = CircuitBreakerState.CLOSED, CircuitBreakerState.OPEN, CircuitBreakerState.HALF_OPEN
COOLDOWN_S = 15


def _breaker(clock: FakeClock) -> CircuitBreaker:
    return CircuitBreaker("p", failure_threshold=5, cooldown_seconds=COOLDOWN_S, half_open_max_calls=3,
                          half_open_timeout_s=150, clock=clock, failure_rate=0.5, minimum_calls=10, window_s=60,
                          max_cooldown_s=300)


def _board(clock: FakeClock) -> tuple[BreakerBoard, CircuitBreaker]:
    shared = _breaker(clock)
    return BreakerBoard({"p": shared}), shared


async def _open_stream(board: BreakerBoard, tenant: str) -> Gate:
    gate = board.gate("p", None, tenant)
    assert await gate.admit()
    await gate.started()
    return gate


async def _started(breaker: CircuitBreaker, source: str) -> Admission:
    admission = await breaker.admit(source)
    assert admission is not None
    await breaker.record_start(admission)
    return admission


def _says_more(breaker: CircuitBreaker, *admissions: Admission) -> None:
    for admission in admissions:
        breaker.record_going_on(admission, waiting=False)
        breaker.record_going_on(admission, waiting=True)


async def _broken_by(breaker: CircuitBreaker, clock: FakeClock, sources: str = "abcde", ran_s: float = 0.0) -> None:
    """Streams of `sources`, begun together and broken off together after `ran_s`."""
    begun = [(source, await _started(breaker, source)) for source in sources]
    clock.advance(ran_s)
    for source, admission in begun:
        await breaker.record_failure(admission, source)


# -- a provider that breaks its streams off is left alone, as one that fails plain calls is --------------------------
async def _ten_bad_minutes(broken: float, seed: int, *, streams: bool) -> tuple[int, bool]:
    """Two good minutes, then ten in which `broken` of the calls fail, 4 a second from 20 tenants.

    How many of the 2,400 calls of the bad time were sent, and whether the shared breaker opened."""
    clock, dice = FakeClock(), random.Random(seed)
    board, shared = _board(clock)
    sent = 0
    opened = False
    for number in range(4 * 720):
        clock.advance(0.25)
        sick = number >= 480
        gate = board.gate("p", None, f"t{dice.randrange(20)}")
        if not await gate.admit():
            continue
        fails = sick and dice.random() < broken
        sent += sick
        if streams:
            await gate.started()
        await (gate.failed() if fails else gate.succeeded())
        opened = opened or (sick and shared.state_now is OPEN)
    return sent, opened


@pytest.mark.parametrize("broken", [0.5, 0.6, 0.8, 0.95])
@pytest.mark.parametrize("seed", [1, 2])
@pytest.mark.asyncio
async def test_streams_that_break_off_open_it_as_plain_calls_that_fail_do(broken, seed):
    sent, opened = await _ten_bad_minutes(broken, seed, streams=True)
    plain, _ = await _ten_bad_minutes(broken, seed, streams=False)
    assert opened and sent <= 240 and plain <= 240, (sent, plain)  # a tenth of them; it was 1,647 to 2,387


# -- the same with replies that take time: by events, in order -------------------------------------------------------
async def _traffic(seed: int, *, broken: Callable[[float], float], whole_s: tuple[float, float],
                   breaks_s: tuple[float, float], rate: float = 4, seconds: float = 720, leave: float = 0.0,
                   leaves_s: tuple[float, float] = (0.0, 0.0)) -> tuple[list, list]:
    """Streams of 20 tenants at `rate` a second, `leave` of which their clients leave after `leaves_s`.

    When each was sent or refused, and when the shared breaker opened."""
    clock, dice = FakeClock(), random.Random(seed)
    board, shared = _board(clock)
    events: list = []
    order = itertools.count()

    def later(delay_s: float, what: str, gate: Gate | None = None) -> None:
        heapq.heappush(events, (clock() + delay_s, next(order), what, gate))

    calls, openings = [], []
    was = CLOSED
    began = clock()
    later(dice.expovariate(rate), "call")
    while events and events[0][0] - began <= seconds:
        at, _, what, gate = heapq.heappop(events)
        clock.advance(at - clock())
        elapsed = clock() - began
        if what == "call":
            later(dice.expovariate(rate), "call")
            gate = board.gate("p", None, f"t{dice.randrange(20)}")
            admitted = await gate.admit()
            calls.append((elapsed, admitted))
            if admitted:
                await gate.started()
                breaks = dice.random() < broken(elapsed)
                lasts_s = dice.uniform(*(breaks_s if breaks else whole_s))
                if leave and dice.random() < leave and (left_after_s := dice.uniform(*leaves_s)) < lasts_s:
                    later(left_after_s, "left", gate)
                else:
                    later(lasts_s, "breaks" if breaks else "ends", gate)
        elif what == "ends":
            await gate.succeeded()
        elif what == "left":
            await gate.left()
        else:
            await gate.failed()
        if shared.state is OPEN and was is not OPEN:
            openings.append(elapsed)
        was = shared.state
    return calls, openings


@pytest.mark.parametrize("broken, at_most", [(0.5, 0.45), (0.8, 0.25), (0.95, 0.2)])
@pytest.mark.asyncio
async def test_a_provider_whose_streams_take_a_while_to_break_is_left_alone_too(broken, at_most):
    calls, openings = await _traffic(1, broken=lambda t: broken if t > 120 else 0.01, whole_s=(5, 40), breaks_s=(1, 20))
    sick = [admitted for at, admitted in calls if at > 120]
    assert openings and 120 < openings[0] < 300
    assert sum(sick) / len(sick) <= at_most


@pytest.mark.parametrize("broken", [0.0, 0.02, 0.05])
@pytest.mark.parametrize("rate, seconds", [(0.5, 1800), (4, 900), (30, 120)])
@pytest.mark.asyncio
async def test_a_healthy_provider_with_long_streams_is_never_shut_from_a_cold_start_on(broken, rate, seconds):
    """The broken ones end first: counted by their ends alone, these minutes showed nothing but breaks."""
    for seed in range(3):
        calls, openings = await _traffic(seed, broken=lambda t: broken, whole_s=(30, 600), breaks_s=(1, 10),
                                         rate=rate, seconds=seconds)
        assert openings == []
        assert sum(admitted for _, admitted in calls) >= 0.99 * len(calls)  # a tenant's own breaker may, a moment


@pytest.mark.asyncio
async def test_many_long_healthy_streams_outweigh_a_few_failed_plain_calls():
    breaker = _breaker(clock := FakeClock())
    for number in range(40):
        await _started(breaker, f"t{number}")
    clock.advance(600)
    for source in "abcdeabcde":  # five in a row, and all that ended in the window: but forty replies run on
        clock.advance(20)
        await _started(breaker, source)
        await breaker.record_failure(await breaker.admit(source), source)
    assert breaker.state is CLOSED and breaker.answering


async def _half_fail(breaker: CircuitBreaker, clock: FakeClock, *, others: int, aged_s: float,
                     broke_after_s: float) -> None:
    """Five good plain calls and six broken streams in turn, while `others` streams of `aged_s` run on.

    Without the worst tenant's, five of ten failed: just enough to open it, but for those others."""
    ends_at = clock() + 100
    begun = []
    for age_s, sources in sorted([(broke_after_s, "abcdef"), (aged_s, [f"o{n}" for n in range(others)])],
                                 key=lambda begin: -begin[0]):
        clock.advance(ends_at - age_s - clock())
        begun += [(source, await _started(breaker, source)) for source in sources]
    clock.advance(ends_at - clock())
    for source, admission in begun:
        if source.startswith("o"):
            continue
        if source != "f":
            await breaker.record_success(await breaker.admit("good"), "good")
        await breaker.record_failure(admission, source)


@pytest.mark.parametrize("others, aged_s, broke_after_s, opens", [
    (0, 0, 8, True),
    (1, 8, 8, True),  # no older than the broken ones were: it may yet break as they did
    (1, 8.5, 8, False),  # older: it has come past the point where they broke
    (1, 67, 8, False), (1, 68, 8, True),  # that was in the window, and it was before
    (10, 7, 8, True),
    (11, 7, 8, False),  # but five breaks are few among so many
    (11, 59, 100, False), (11, 60, 100, True),  # of those begun in the window: the rest are too old to be a burst
])
@pytest.mark.asyncio
async def test_streams_too_young_to_tell_hold_the_opening_back_only_when_they_are_many(
        others, aged_s, broke_after_s, opens):
    breaker = _breaker(clock := FakeClock())
    await _half_fail(breaker, clock, others=others, aged_s=aged_s, broke_after_s=broke_after_s)
    assert (breaker.state is OPEN) is opens


@pytest.mark.parametrize("whose, aged_s, opens", [("z", 1, False), ("z", 59, False), ("z", 60, True), ("bad", 1, True)])
@pytest.mark.asyncio
async def test_running_streams_speak_for_the_other_tenants_unless_they_are_the_worst_ones_own(whose, aged_s, opens):
    """Of the calls of all but the worst tenant, three in five failed: three in eight, with three streams of theirs."""
    breaker = _breaker(clock := FakeClock())
    for _ in range(3):
        await _started(breaker, whose)
    clock.advance(aged_s)
    for _ in range(10):
        await breaker.record_failure(await breaker.admit("bad"), "bad")
    for source, fails in (("b", True), ("c", False), ("d", True), ("e", False), ("b", True)):
        admission = await breaker.admit(source)
        await (breaker.record_failure if fails else breaker.record_success)(admission, source)
    assert (breaker.state is OPEN) is opens


@pytest.mark.parametrize("running, opens", [(15, True), (16, False)])
@pytest.mark.asyncio
async def test_five_breaks_in_a_row_are_few_among_the_streams_that_began_with_them(running, opens):
    """A burst: those begun from the first broken one's start to the last one's, both counted."""
    breaker = _breaker(clock := FakeClock())
    begun = [(source, await _started(breaker, source)) for source in "ab"]
    for number in range(running // 2):
        await _started(breaker, f"first-{number}")
    clock.advance(2)
    begun += [(source, await _started(breaker, source)) for source in "cde"]
    for number in range(running - running // 2):
        await _started(breaker, f"last-{number}")
    clock.advance(1)
    for number in range(20):
        await _started(breaker, f"later-{number}")  # these are of no burst with them
    for source, admission in begun:
        await breaker.record_failure(admission, source)
    assert (breaker.state is OPEN) is opens


@pytest.mark.parametrize("good_begin_s, opens", [(0.0, False), (0.2, True)])
@pytest.mark.asyncio
async def test_a_failure_without_a_reply_says_nothing_of_when_the_broken_ones_began(good_begin_s, opens):
    breaker = _breaker(clock := FakeClock())
    broken = await _started(breaker, "a")
    clock.advance(good_begin_s)
    for number in range(16):
        await _started(breaker, f"good-{number}")
    clock.advance(0.5 - good_begin_s)
    await breaker.record_failure(broken, "a")
    for source in "bcde":
        await breaker.record_failure(await breaker.admit(source), source)
    assert (breaker.state is OPEN) is opens


# -- what one stream says --------------------------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_a_stream_counts_once_by_how_it_ends():
    breaker = _breaker(FakeClock())
    whole, broken = await _started(breaker, "a"), await _started(breaker, "b")
    assert breaker._window.total().calls == 0
    await breaker.record_success(whole, "a")
    await breaker.record_failure(broken, "b")
    every = breaker._window.total()
    assert (every.calls, every.failures) == (2, 1)


@pytest.mark.asyncio
async def test_streams_broken_off_in_a_row_open_it_though_each_had_started():
    breaker = _breaker(clock := FakeClock())
    for source in "abcd":
        await _broken_by(breaker, clock, source, ran_s=3)
        assert breaker.state is CLOSED
    await _broken_by(breaker, clock, "e", ran_s=3)
    assert breaker.state is OPEN


@pytest.mark.parametrize("ran_s, opens", [(3.0, False), (2.0, True)])
@pytest.mark.asyncio
async def test_a_stream_that_has_outlived_the_broken_ones_ends_their_row_and_a_younger_one_does_not(ran_s, opens):
    breaker = _breaker(clock := FakeClock())
    for source in "abcd":
        await _broken_by(breaker, clock, source, ran_s=2.5)
    await _started(breaker, "good")
    clock.advance(ran_s)
    await breaker.record_failure(await _started(breaker, "e"), "e")
    assert (breaker.state is OPEN) is opens


@pytest.mark.asyncio
async def test_it_is_the_longest_lived_of_the_row_that_a_stream_must_outlive():
    breaker = _breaker(clock := FakeClock())
    for source, ran_s in zip("abcd", (1, 3, 1, 1), strict=True):
        await _broken_by(breaker, clock, source, ran_s=ran_s)
    await _started(breaker, "young")
    clock.advance(2)
    await breaker.record_failure(await breaker.admit("e"), "e")
    assert breaker.state is OPEN


@pytest.mark.asyncio
async def test_with_only_calls_that_got_no_reply_failed_a_stream_was_proven_by_its_start():
    breaker = _breaker(clock := FakeClock(1_001.5))  # slices of 6 s: the next begins in half a second
    good = await _started(breaker, "good")
    await breaker.record_failure(await breaker.admit("a"), "a")
    await breaker.record_success(await breaker.admit("b"), "b")
    clock.advance(20)
    await breaker.record_success(good, "good")
    assert [counted.total.calls for counted in breaker._window._slices] == [3]


@pytest.mark.asyncio
async def test_a_long_streams_end_speaks_for_when_it_was_proven_not_for_now():
    """It outlived the broken ones an hour ago. What the provider does to the calls of today, it cannot say."""
    breaker = _breaker(clock := FakeClock())
    long = [await _started(breaker, source) for source in "vwxyz"]
    clock.advance(3600)
    for source in "abcd":
        await _broken_by(breaker, clock, source, ran_s=1)
    for admission, source in zip(long, "vwxyz", strict=True):
        await breaker.record_success(admission, source)
    await _broken_by(breaker, clock, "e", ran_s=1)
    assert breaker.state is OPEN


@pytest.mark.asyncio
async def test_nor_when_the_failures_are_older_than_the_window():
    breaker = _breaker(clock := FakeClock())
    long = await _started(breaker, "z")
    clock.advance(3600)
    for source in "abcd":
        await _broken_by(breaker, clock, source, ran_s=1)
    clock.advance(61)
    await breaker.record_success(long, "z")
    await _broken_by(breaker, clock, "e", ran_s=1)
    assert breaker.state is OPEN


@pytest.mark.parametrize("began_s, in_the_row", [(2.0, 1), (4.0, 0)])
@pytest.mark.asyncio
async def test_a_stream_that_ended_was_proven_when_it_outlived_the_longest_lived_failure_of_the_window(began_s, in_the_row):
    """That one broke after 5 s, in an earlier row. The failure in the row now came 8 s in."""
    breaker = _breaker(clock := FakeClock())
    begun = clock()
    first = await _started(breaker, "a")
    clock.advance(began_s)
    good = await _started(breaker, "good")
    clock.advance(5 - began_s)
    await breaker.record_failure(first, "a")
    await breaker.record_success(await breaker.admit("b"), "b")  # ends that row
    clock.advance(2)
    last = await _started(breaker, "c")
    clock.advance(1)
    await breaker.record_failure(last, "c")
    assert clock() == begun + 8 and breaker._failure_count == 1
    clock.advance(40)
    await breaker.record_success(good, "good")
    assert breaker._failure_count == in_the_row


@pytest.mark.asyncio
async def test_a_stream_proven_long_ago_is_counted_in_the_window_where_it_was():
    breaker = _breaker(clock := FakeClock())
    good = await _started(breaker, "good")
    clock.advance(30)
    await breaker.record_failure(await _started(breaker, "a"), "a")
    await breaker.record_success(await breaker.admit("b"), "b")
    clock.advance(20)
    await breaker.record_success(good, "good")
    assert breaker._window.total().calls == 3
    clock.advance(15)  # over a window since it was proven: the other two are younger
    assert breaker._window.total().calls == 2


def test_a_window_takes_calls_of_the_past_in_their_place():
    window = FailureWindow(60, clock := FakeClock(1_000.0))  # slices of 6 s
    for at in (1_050, 1_020, 1_021, 1_035, 1_050, 1_003):
        clock.now = 1_051.0
        window.add(failed=False, at=at)
    assert [(counted.number, counted.total.calls) for counted in window._slices] == [
        (167, 1), (170, 2), (172, 1), (175, 2)]
    window.add(failed=True, at=100)  # long gone
    assert (window.total().calls, window.total().failures) == (6, 0) and len(window._slices) == 4


@pytest.mark.asyncio
async def test_a_stream_that_ends_with_nothing_failed_around_it_counts_now():
    breaker = _breaker(clock := FakeClock())
    long = await _started(breaker, "a")
    clock.advance(3600)
    await breaker.record_success(long, "a")
    assert breaker._window.total().calls == 1


@pytest.mark.asyncio
async def test_a_stream_that_ended_with_no_verdict_leaves_no_trace():
    breaker = _breaker(clock := FakeClock())
    stopped = await _started(breaker, "a")
    clock.advance(60)
    await breaker.record_no_verdict(stopped)
    assert breaker._running == {} and breaker._window.total().calls == 0
    assert not breaker.answering


# -- streams whose clients leave: an autocomplete, with INFERROUTE_FINISH_AFTER_CLIENT_LEAVES off --------------------
@pytest.mark.parametrize("leave", [0.95, 0.99, 1.0])
@pytest.mark.parametrize("leaves_s", [(0.5, 2), (0.5, 5)])
@pytest.mark.parametrize("rate, seconds", [(4, 900), (30, 120)])
@pytest.mark.asyncio
async def test_a_healthy_provider_whose_clients_mostly_leave_is_never_shut(leave, leaves_s, rate, seconds):
    """Those who left were dropped from the count and the breaks were not: one in twenty was half of what was left."""
    for seed in range(3):
        calls, openings = await _traffic(seed, broken=lambda t: 0.05, whole_s=(10, 60), breaks_s=(0.2, 3),
                                         rate=rate, seconds=seconds, leave=leave, leaves_s=leaves_s)
        assert openings == []
        assert sum(admitted for _, admitted in calls) >= 0.99 * len(calls)


@pytest.mark.parametrize("broken, breaks_s, at_most", [(0.8, (1, 3), 0.1), (1.0, (1, 3), 0.05), (1.0, (5, 20), 0.5)])
@pytest.mark.asyncio
async def test_a_broken_provider_is_found_though_most_clients_leave(broken, breaks_s, at_most):
    """The last: the one in twenty who stays sees every reply break, and those gone before that prove nothing."""
    calls, openings = await _traffic(1, broken=lambda t: broken if t > 120 else 0.01, whole_s=(5, 60),
                                     breaks_s=breaks_s, leave=0.95, leaves_s=(0.5, 5))
    sick = [admitted for at, admitted in calls if at > 120]
    assert openings and sum(sick) / len(sick) <= at_most


async def _left_after(breaker: CircuitBreaker, clock: FakeClock, source: str, ran_s: float, number: int = 1) -> None:
    begun = [await _started(breaker, source) for _ in range(number)]
    clock.advance(ran_s)
    for admission in begun:
        await breaker.record_left(admission)


@pytest.mark.parametrize("ran_s, calls, young", [
    (1.9, 2, 0),
    (2.0, 2, 0),  # the average of the two that broke, after 1 s and 3 s
    (2.1, 2, 1),  # past it: weighed as a running stream too young to tell
    (3.0, 2, 1),
    (3.1, 3, 0),  # past them all: it went well
])
@pytest.mark.asyncio
async def test_a_stream_whose_client_left_counts_for_what_it_had_shown(ran_s, calls, young):
    breaker = _breaker(clock := FakeClock())
    for source, broke_after_s in (("a", 1), ("b", 3)):
        await _broken_by(breaker, clock, source, ran_s=broke_after_s)
    await _left_after(breaker, clock, "c", ran_s)
    every = breaker._with_running(breaker._window.total())
    assert (every.calls, every.failures, every.young) == (calls, 2, young) and breaker._running == {}
    assert breaker._failure_count == (0 if calls == 3 else 2)
    assert breaker._with_running(breaker._window.total(), but="c").young == 0
    assert breaker._with_running(breaker._window.total(), but="a").young == young
    clock.advance(60 - ran_s - 0.1)
    assert breaker._with_running(breaker._window.total()).young == young
    clock.advance(0.1)  # begun a window ago
    assert breaker._with_running(breaker._window.total()).young == 0


@pytest.mark.asyncio
async def test_a_stream_left_while_nothing_fails_shows_that_the_provider_answers():
    breaker = _breaker(clock := FakeClock())
    await _left_after(breaker, clock, "a", 0.5)
    assert breaker.answering and breaker._window.total().calls == 1


@pytest.mark.asyncio
async def test_a_stream_left_must_have_outlived_the_row_too_though_that_is_older_than_the_window():
    breaker = _breaker(clock := FakeClock())
    await _broken_by(breaker, clock, "a", ran_s=8)
    clock.advance(70)
    await _left_after(breaker, clock, "b", 7)
    assert breaker._failure_count == 1 and breaker._window.total().calls == 0 and not breaker._left
    await _left_after(breaker, clock, "b", 9)
    assert breaker._failure_count == 0


@pytest.mark.parametrize("left, opens", [(15, True), (16, False)])
@pytest.mark.asyncio
async def test_five_breaks_in_a_row_are_few_among_the_streams_left_that_began_with_them(left, opens):
    """One broke after 4 s and three after 1: those left after 3 had outlived most of the four, and not all."""
    breaker = _breaker(clock := FakeClock())
    first = await _started(breaker, "a")
    clock.advance(1)
    begun = [(source, await _started(breaker, source)) for source in "bcde"]
    theirs = [await _started(breaker, f"t{number}") for number in range(left)]
    clock.advance(1)
    theirs.append(await _started(breaker, "late"))  # of no burst with them
    for source, admission in begun[:3]:
        await breaker.record_failure(admission, source)
    clock.advance(2)
    await breaker.record_failure(first, "a")
    for admission in theirs:
        await breaker.record_left(admission)
    assert len(breaker._left) == left + 1 and breaker._failure_count == 4
    await breaker.record_failure(begun[3][1], "e")
    assert (breaker.state is OPEN) is opens


@pytest.mark.asyncio
async def test_only_the_newest_streams_left_are_remembered_and_none_once_it_has_closed():
    breaker = _breaker(clock := FakeClock())
    await _broken_by(breaker, clock, "a", ran_s=1)
    await _broken_by(breaker, clock, "b", ran_s=5)
    await _left_after(breaker, clock, "c", 4, number=1100)
    assert len(breaker._left) == 1024
    breaker.reset()
    assert not breaker._left


@pytest.mark.asyncio
async def test_a_tenant_whose_clients_always_leave_keeps_its_own_breaker_closed_and_speaks_for_no_other():
    board, shared = _board(clock := FakeClock())
    for number in range(400):
        gate = await _open_stream(board, "auto")
        clock.advance(0.5)
        if number % 20 == 0:
            await gate.failed()
            continue
        clock.advance(1)
        await gate.left()
    assert shared.state is CLOSED
    refused = 0
    for source in "abcdefghij":  # the provider now breaks everyone else's off, and later than those clients stay
        gate = board.gate("p", None, source)
        if not await gate.admit():
            refused += 1
            continue
        await gate.started()
        clock.advance(4)
        await gate.failed()
    assert shared.state is OPEN and refused == 5


@pytest.mark.asyncio
async def test_a_gate_whose_client_left_has_had_its_verdict_on_both_breakers():
    board, shared = _board(clock := FakeClock())
    await (await _open_stream(board, "a")).failed()
    own = board.tenant("p", None, "a", create=False)
    assert own is not None
    gate = await _open_stream(board, "a")
    clock.advance(1)
    await gate.left()
    await gate.failed()
    await gate.left()
    for breaker in (shared, own):
        assert (breaker._window.total().calls, breaker._window.total().failures) == (2, 1)
        assert breaker._running == {}


# -- half-open: a long stream as the test call -----------------------------------------------------------------------
async def _half_open(clock: FakeClock, ran_s: float) -> CircuitBreaker:
    """A breaker opened by streams that broke off after `ran_s`, its cooldown over."""
    breaker = _breaker(clock)
    await _broken_by(breaker, clock, ran_s=ran_s)
    assert breaker.state is OPEN
    clock.advance(COOLDOWN_S)
    assert breaker.state is HALF_OPEN
    return breaker


@pytest.mark.parametrize("ran_s, proven_after_s", [(0.0, 0.0), (2.0, 2.0), (90.0, 5.0)])
@pytest.mark.asyncio
async def test_a_test_stream_closes_it_once_it_has_run_for_longer_than_the_broken_ones(ran_s, proven_after_s):
    """Not at its end, minutes later: a provider that is well again serves everyone within seconds."""
    breaker = await _half_open(clock := FakeClock(), ran_s)
    test = await _started(breaker, "a")
    if proven_after_s:
        clock.advance(proven_after_s - 0.1)
        _says_more(breaker, test)
        assert breaker.state is HALF_OPEN and breaker.state_now is HALF_OPEN
        clock.advance(0.1)
        _says_more(breaker, test)
    assert breaker.state_now is CLOSED  # what the metrics read, with no call to notice
    assert await breaker.admit("b") is not None and breaker.state is CLOSED
    clock.advance(600)
    await breaker.record_success(test, "a")
    assert breaker.state is CLOSED


@pytest.mark.asyncio
async def test_a_test_stream_that_ends_whole_sooner_closes_it_then():
    breaker = await _half_open(clock := FakeClock(), 90.0)
    test = await _started(breaker, "a")
    clock.advance(1)
    await breaker.record_success(test, "a")
    assert breaker.state is CLOSED


@pytest.mark.asyncio
async def test_a_test_stream_keeps_its_slot_until_it_has_shown_something():
    breaker = await _half_open(FakeClock(), 90.0)
    for source in "abc":
        await _started(breaker, source)
    assert await breaker.admit("d") is None and breaker.seconds_until_admitted("d") == 1.0


@pytest.mark.asyncio
async def test_a_test_streams_caller_who_hangs_up_gives_the_slot_back_and_closes_nothing():
    breaker = await _half_open(clock := FakeClock(), 90.0)
    tests = [await _started(breaker, source) for source in "abc"]
    clock.advance(1)
    await breaker.record_no_verdict(tests[0])
    assert await breaker.admit("d") is not None
    for test in tests[1:]:
        await breaker.record_no_verdict(test)
    clock.advance(PROVEN_AFTER_S)
    assert breaker.state is HALF_OPEN  # the streams are gone: what they might have shown they did not


@pytest.mark.parametrize("ends", ["record_left", "record_no_verdict"])
@pytest.mark.asyncio
async def test_a_test_stream_that_had_proven_itself_has_closed_it_when_its_client_leaves_though_nobody_looked(ends):
    breaker = await _half_open(clock := FakeClock(), 90.0)
    test = await _started(breaker, "a")
    clock.advance(PROVEN_AFTER_S)
    _says_more(breaker, test)
    await getattr(breaker, ends)(test)
    assert breaker.state is CLOSED


@pytest.mark.asyncio
async def test_ten_test_streams_left_and_none_failed_close_it():
    """Clients that never stay for five seconds: it stayed half-open for as long as they were the only ones."""
    breaker = await _half_open(clock := FakeClock(), 90.0)
    await _left_after(breaker, clock, "a", 1, number=2)
    await _left_after(breaker, clock, "b", 1, number=2)
    await breaker.record_left(await breaker.admit("c"))  # no reply had begun: it shows nothing
    for number in range(5):
        await _left_after(breaker, clock, f"c{number}", 1)
    assert breaker.state is HALF_OPEN
    await _left_after(breaker, clock, "d", 1)
    assert breaker.state is CLOSED and breaker._tests == [] and breaker._running == {}


@pytest.mark.asyncio
async def test_a_failed_test_call_and_a_new_round_each_begin_that_count_again():
    breaker = await _half_open(clock := FakeClock(), 90.0)
    for number in range(9):
        await _left_after(breaker, clock, f"c{number}", 1)
    await _broken_by(breaker, clock, "a", ran_s=1)  # one tenant's: it stays half-open
    assert breaker.state is HALF_OPEN
    for number in range(9):
        await _left_after(breaker, clock, f"c{number}", 1)
    assert breaker.state is HALF_OPEN
    lost = await breaker.admit("lost")
    clock.advance(150)  # it never reports
    assert breaker.state is OPEN and lost is not None
    clock.advance(breaker.cooldown_s)
    await _left_after(breaker, clock, "c", 1)
    assert breaker.state is HALF_OPEN


@pytest.mark.asyncio
async def test_a_stream_from_before_the_outage_is_no_test_when_its_client_leaves():
    breaker = _breaker(clock := FakeClock())
    before = [await _started(breaker, "old") for _ in range(10)]
    await _broken_by(breaker, clock, ran_s=90)
    clock.advance(COOLDOWN_S)
    assert breaker.state is HALF_OPEN
    for admission in before:
        await breaker.record_left(admission)
    assert breaker.state is HALF_OPEN


@pytest.mark.asyncio
async def test_test_streams_that_break_off_open_it_again_for_twice_as_long():
    breaker = await _half_open(clock := FakeClock(), 2.0)
    await _broken_by(breaker, clock, "ab", ran_s=1)
    assert (breaker.state, breaker.cooldown_s) == (OPEN, 2 * COOLDOWN_S)


@pytest.mark.asyncio
async def test_the_first_of_two_test_streams_closes_it_though_the_second_began_later():
    breaker = await _half_open(clock := FakeClock(), 2.0)
    first = await _started(breaker, "a")
    clock.advance(1)
    second = await _started(breaker, "b")
    clock.advance(1)
    _says_more(breaker, first, second)
    assert breaker.state is CLOSED


@pytest.mark.asyncio
async def test_a_test_stream_that_breaks_off_after_it_was_proven_has_closed_it_whether_or_not_anyone_looked():
    breaker = await _half_open(clock := FakeClock(), 2.0)
    first, second = await _started(breaker, "a"), await _started(breaker, "b")
    clock.advance(30)
    _says_more(breaker, first, second)
    await breaker.record_failure(first, "a")
    await breaker.record_failure(second, "b")
    assert breaker.state is CLOSED and breaker._failure_count == 2


@pytest.mark.asyncio
async def test_a_stream_let_in_before_the_outage_closes_nothing_however_long_it_runs():
    breaker = _breaker(clock := FakeClock())
    before = await _started(breaker, "old")
    await _broken_by(breaker, clock, ran_s=0)
    clock.advance(COOLDOWN_S)
    assert breaker.state is HALF_OPEN
    await breaker.record_success(before, "old")
    assert breaker.state is HALF_OPEN


@pytest.mark.asyncio
async def test_late_breaks_after_a_closing_lengthen_the_next_cooldown():
    """Streams that break off after two minutes: a whole window closed, in which those that then broke ran."""
    breaker = await _half_open(clock := FakeClock(), 120.0)
    test = await _started(breaker, "a")
    clock.advance(PROVEN_AFTER_S)
    _says_more(breaker, test)
    assert breaker.state is CLOSED
    await _broken_by(breaker, clock, ran_s=120)
    assert (breaker.state, breaker.cooldown_s) == (OPEN, 2 * COOLDOWN_S)
    clock.advance(2 * COOLDOWN_S)
    test = await _started(breaker, "a")
    clock.advance(2 * PROVEN_AFTER_S)
    _says_more(breaker, test)
    assert breaker.state is CLOSED
    clock.advance(61)
    await _broken_by(breaker, clock, ran_s=1)
    assert breaker.cooldown_s == COOLDOWN_S  # it had been well for a whole window


# -- one tenant's failures stay its own ------------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_one_tenants_broken_streams_shut_its_own_breaker_and_nobody_elses():
    board, shared = _board(clock := FakeClock())
    good = [await _open_stream(board, tenant) for tenant in "bcd"]
    refused = 0
    for _ in range(20):
        gate = board.gate("p", None, "a")
        if not await gate.admit():
            refused += 1
            continue
        await gate.started()
        clock.advance(1)
        await gate.failed()
    assert refused == 15 and shared.state is CLOSED
    for gate in good:
        await gate.succeeded()
    assert await board.gate("p", None, "b").admit()


@pytest.mark.asyncio
async def test_a_gate_takes_the_first_verdict_and_no_other():
    board, shared = _board(FakeClock())
    gate = await _open_stream(board, "a")
    await gate.succeeded()
    await gate.failed()
    await gate.no_verdict()
    await gate.succeeded()
    every = shared._window.total()
    assert (every.calls, every.failures) == (1, 0)
    gate = await _open_stream(board, "a")
    await gate.no_verdict()
    await gate.failed()
    await gate.succeeded()
    assert shared._window.total().calls == 1


@pytest.mark.asyncio
async def test_a_whole_stream_is_told_to_an_own_breaker_made_while_it_ran():
    """The tenant's first failure makes its breaker. Five in a row are not that when a good reply came between."""
    board, _ = _board(clock := FakeClock())
    good = await _open_stream(board, "a")
    for number in range(8):
        if number == 4:
            clock.advance(1)
            await good.succeeded()
        await (await _open_stream(board, "a")).failed()
    assert await board.gate("p", None, "a").admit()


@pytest.mark.asyncio
async def test_only_a_failure_of_a_known_tenant_makes_an_own_breaker():
    board, shared = _board(FakeClock())
    await (await _open_stream(board, "a")).succeeded()
    assert board.tenant("p", None, "a", create=False) is None
    nobodys = board.gate("p", None, None)
    assert await nobodys.admit()
    await nobodys.failed()
    assert board._tenants == {} and shared._failure_count == 1


@pytest.mark.asyncio
async def test_a_tenants_own_breaker_closes_when_its_test_stream_ends_or_runs_on():
    board, _ = _board(clock := FakeClock())
    for ends in (True, False):
        await (await _open_stream(board, "a")).failed()  # makes its breaker, which hears of the streams begun from now on
        broken = [await _open_stream(board, "a") for _ in range(4)]
        clock.advance(3)
        for gate in broken:
            await gate.failed()
        own = board.tenant("p", None, "a", create=False)
        assert own is not None and own.state is OPEN
        clock.advance(own.cooldown_s)
        gate = await _open_stream(board, "a")
        clock.advance(1 if ends else 3.5)
        gate.goes_on(waiting=True)
        if ends:
            assert own.state is HALF_OPEN
            await gate.succeeded()
        assert own.state is CLOSED
