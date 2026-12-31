"""A provider whose streams begin and then fall silent is kept out as one whose plain calls hang is (ROUTE-N1).

A half-open breaker closed once a test call's stream had been open for five seconds, though the provider had
said nothing since its first word. Everybody was then sent to it until five of those calls ran into the read
timeout, and that again and again: for as long as it was sick it got 22 to 43% of all streams, and 0.2% of the
plain calls. Each such stream waits for minutes and takes its whole bound from a capped tenant. By a clock the
test moves.
"""
import heapq
import itertools
import math
import random
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass

import pytest

from app.resilience.breakers import BreakerBoard, Gate
from app.resilience.circuit_breaker import PROVEN_AFTER_S, Admission, CircuitBreaker, CircuitBreakerState
from tests.fake_clock import FakeClock

CLOSED, OPEN, HALF_OPEN = CircuitBreakerState.CLOSED, CircuitBreakerState.OPEN, CircuitBreakerState.HALF_OPEN
COOLDOWN_S = 15


def _breaker(clock: FakeClock) -> CircuitBreaker:
    return CircuitBreaker("p", failure_threshold=5, cooldown_seconds=COOLDOWN_S, half_open_max_calls=3,
                          half_open_timeout_s=150, clock=clock, failure_rate=0.5, minimum_calls=10, window_s=60,
                          max_cooldown_s=300)


# -- an hour of traffic, by events in order --------------------------------------------------------------------------
@dataclass(frozen=True)
class Call:
    """What the provider makes of one call: how long it takes, whether it goes well, and for a stream when it speaks."""

    lasts_s: float
    well: bool
    says_at_s: Iterable[float] | None = None  # None: a plain call
    left: bool = False  # its client left it then
    refused: bool = False  # a 400 or a 429


def _spoken(until_s: float, every_s: float = 1.0) -> Iterator[float]:
    return itertools.takewhile(lambda at_s: at_s < until_s, itertools.count(every_s, every_s))


def whole(lasts_s: float, every_s: float = 1.0) -> Call:
    return Call(lasts_s, True, _spoken(lasts_s, every_s))


def breaks(after_s: float) -> Call:
    return Call(after_s, False, _spoken(after_s, 0.5))


def stalls(after_s: float, given_up_after_s: float, every_s: float = 0.5) -> Call:
    """It speaks for `after_s`, up to its last quarter second; the read timeout, or the silence limit, ends it so much
    later."""
    words = itertools.chain(_spoken(after_s - 0.25, every_s), [after_s - 0.25] if after_s > 0.25 else [])
    return Call(after_s + given_up_after_s, False, words)


def hangs(given_up_after_s: float) -> Call:
    return Call(given_up_after_s, False)


def refused() -> Call:
    return Call(0.2, False, refused=True)


def left_after(lasts_s: float, call: Call) -> Call:
    if lasts_s >= call.lasts_s:
        return call
    return Call(lasts_s, True, itertools.takewhile(lambda at_s: at_s < lasts_s, call.says_at_s), left=True)


def _from(began: float, says_at_s: Iterable[float]) -> Iterator[float]:
    return (began + said_s for said_s in says_at_s)


# The most events one simulation may take: a quarter of a second's work. One took 950,000, and ran out of the two
# minutes a test has on a busy machine. Counted, since a time would say how busy the machine is (ROUTE-T1).
MAX_EVENTS = 150_000


async def _traffic(provider: Callable[[float, random.Random], Call], *, seed: int, seconds: float = 3600,
                   rate: float = 4) -> tuple[list[tuple[float, bool]], int]:
    """Calls of 20 tenants at `rate` a second: when each was made and whether it was sent; and the openings."""
    clock, dice = FakeClock(), random.Random(seed)
    shared = _breaker(clock)
    board = BreakerBoard({"p": shared})
    events: list = []
    order = itertools.count()
    began = clock()

    def at(when: float, what: str, gate: Gate | None = None, words: Iterator[float] | None = None) -> None:
        heapq.heappush(events, (when, next(order), what, gate, words))

    def next_word(gate: Gate, words: Iterator[float]) -> None:
        said_at = next(words, None)
        if said_at is not None:
            at(said_at, "says", gate, words)

    calls: list[tuple[float, bool]] = []
    openings, was = 0, CLOSED
    at(began, "call")
    while events[0][0] - began <= seconds:
        now, number, what, gate, words = heapq.heappop(events)
        assert number < MAX_EVENTS, "a simulation this large runs out of time on a busy machine"
        clock.advance(now - clock())
        if what == "call":
            at(now + dice.expovariate(rate), "call")
            gate = board.gate("p", None, f"t{dice.randrange(20)}")
            sent = await gate.admit()
            calls.append((now - began, sent))
            if sent:
                call = provider(now - began, dice)
                if call.says_at_s is not None:
                    await gate.started()
                    next_word(gate, _from(now, call.says_at_s))
                at(now + call.lasts_s, "is refused" if call.refused else "is left" if call.left
                   else "ends" if call.well else "fails", gate)
        elif what == "says":
            gate.goes_on(waiting=False)
            gate.goes_on(waiting=True)
            next_word(gate, words)
        elif what == "ends":
            await gate.succeeded()
        elif what == "is left":
            await gate.left()
        elif what == "is refused":
            await gate.refused()
        else:
            await gate.failed()
        if what != "says":
            openings += shared.state is OPEN and was is not OPEN
            was = shared.state
    return calls, openings


def _sent_after(calls: list[tuple[float, bool]], since_s: float) -> tuple[int, int]:
    later = [sent for at, sent in calls if at >= since_s]
    return sum(later), len(later)


SICK = {
    "every stream stalls, given up after 120 s": lambda t, dice: stalls(dice.uniform(0, 3), 120),
    "every stream stalls, given up after 240 s": lambda t, dice: stalls(dice.uniform(0, 3), 240),
    "every stream stalls after its first word": lambda t, dice: stalls(0, 120),
    "every stream stalls after 0 to 20 s": lambda t, dice: stalls(dice.uniform(0, 20), 120),
    "half are plain calls, and all hang": lambda t, dice: hangs(120) if dice.random() < 0.5 else stalls(1, 120),
    "nine in ten are plain calls, and all hang": lambda t, dice: hangs(120) if dice.random() < 0.9 else stalls(1, 120),
    "some fail at once and the rest stall": lambda t, dice: hangs(1) if dice.random() < 0.4 else stalls(1, 120),
    "every stream breaks off after 30 s": lambda t, dice: breaks(30),
    "every stream breaks off after 10 to 60 s": lambda t, dice: breaks(dice.uniform(10, 60)),
    # A refusal says that the front door works, not that the model answers (ROUTE-N3). Each let everybody in again.
    "one in ten is refused at once, and the rest stall": lambda t, dice: refused() if dice.random() < 0.1 else stalls(1, 120),
    "half are refused at once, and the rest stall": lambda t, dice: refused() if dice.random() < 0.5 else stalls(1, 120),
    "half are refused at once, and the rest hang": lambda t, dice: refused() if dice.random() < 0.5 else hangs(120),
}


def _served(sick: Callable[[float, random.Random], Call], taken: list[float]):
    """`sick`, noting when it got each call that it did not refuse: a refused one costs nobody anything."""
    def provider(t: float, dice: random.Random) -> Call:
        call = sick(t, dice)
        if not call.refused:
            taken.append(t)
        return call
    return provider


@pytest.mark.parametrize("seed", [1, 2])
@pytest.mark.asyncio
async def test_a_provider_whose_plain_calls_hang_gets_a_handful_of_calls(seed):
    calls, _ = await _traffic(lambda t, dice: hangs(120), seed=seed)
    assert _sent_after(calls, 1800)[0] <= 20


@pytest.mark.parametrize("seed", [1, 2])
@pytest.mark.parametrize("sick", SICK)
@pytest.mark.asyncio
async def test_a_provider_whose_streams_all_fail_late_gets_as_few_calls_as_one_whose_plain_calls_hang(sick, seed):
    """Of 7,200 in the second half hour. It was 1,384 to 3,273 for the stalls, and 564 to 875 for the breaks; with one
    in ten refused 227 to 336, and with half of them 928 to 995."""
    taken: list[float] = []
    await _traffic(_served(SICK[sick], taken), seed=seed)
    assert len([t for t in taken if t >= 1800]) <= 25


WELL_FOR_S = 900


def _well_at_first(sick: Callable[[float, random.Random], Call], *, until_s: float = math.inf):
    """`sick` from WELL_FOR_S on: the streams that run then, of 5 to 10 minutes, fall silent and are given up."""
    def provider(t: float, dice: random.Random) -> Call:
        if WELL_FOR_S <= t < until_s:
            return sick(t, dice)
        lasts_s = dice.uniform(300, 600)
        return stalls(WELL_FOR_S - t, 120, 15) if t < WELL_FOR_S < t + lasts_s else whole(lasts_s, 15)
    return provider


@pytest.mark.parametrize("sick", SICK)
@pytest.mark.asyncio
async def test_so_it_does_when_it_was_well_until_the_trouble_began(sick):
    taken: list[float] = []
    await _traffic(_served(_well_at_first(SICK[sick]), taken), seed=1, seconds=WELL_FOR_S + 3600)
    assert len([t for t in taken if t >= WELL_FOR_S + 1800]) <= 25


@pytest.mark.parametrize("broken, breaks_after_s, at_most", [
    (0.6, (0, 0), 100), (0.8, (0, 0), 60),  # as before
    (0.6, (1, 20), 450), (0.8, (1, 20), 250),  # it was 419 to 511, and 246 to 332
])
@pytest.mark.parametrize("seed", [1, 2])
@pytest.mark.asyncio
async def test_one_that_breaks_most_of_its_streams_gets_no_more_than_it_did(broken, breaks_after_s, at_most, seed):
    lasts_s = (5, 40) if any(breaks_after_s) else (0, 0)
    calls, openings = await _traffic(
        lambda t, dice: breaks(dice.uniform(*breaks_after_s)) if dice.random() < broken
        else whole(dice.uniform(*lasts_s)), seed=seed)
    assert openings and _sent_after(calls, 1800)[0] <= at_most


@pytest.mark.parametrize("lasts_s, every_s", [
    ((5, 40), 1.0),
    ((30, 600), 15.0),
    ((60, 600), 45.0),  # quiet for longer than the broken ones ran
    ((60, 300), 900.0),  # thinks out of sight, and then ends
])
@pytest.mark.parametrize("rate, seconds", [(0.5, 1800), (4, 900)])
@pytest.mark.asyncio
async def test_a_healthy_provider_is_never_shut_however_long_or_quiet_its_streams(lasts_s, every_s, rate, seconds):
    """One in twenty breaks off or stalls. Silence counts against no stream while the breaker is closed."""
    def provider(t: float, dice: random.Random) -> Call:
        if dice.random() < 0.05:
            return dice.choice([breaks(dice.uniform(1, 10)), stalls(1, 120)])
        return whole(dice.uniform(*lasts_s), every_s)

    calls, openings = await _traffic(provider, seed=1, rate=rate, seconds=seconds)
    assert openings == 0 and _sent_after(calls, 0)[0] >= 0.99 * len(calls)


# -- well again: how soon it is back for everybody -------------------------------------------------------------------
async def _started(breaker: CircuitBreaker, source: str) -> Admission:
    admission = await breaker.admit(source)
    assert admission is not None
    await breaker.record_start(admission)
    return admission


async def _speaks(breaker: CircuitBreaker, clock: FakeClock, admission: Admission, for_s: float) -> None:
    """A word every half second, the last one now."""
    for _ in range(round(2 * for_s)):
        clock.advance(0.5)
        breaker.record_going_on(admission, waiting=False)
        breaker.record_going_on(admission, waiting=True)


async def _fail(breaker: CircuitBreaker, clock: FakeClock, sources: str, *, spoke_s: float, silent_s: float) -> None:
    """Streams begun together, which speak for `spoke_s` and fail after a further `silent_s`."""
    begun = [await _started(breaker, source) for source in sources]
    clock.advance(spoke_s)
    for admission in begun:
        breaker.record_going_on(admission, waiting=False)
        breaker.record_going_on(admission, waiting=True)
    clock.advance(silent_s)
    for source, admission in zip(sources, begun, strict=True):
        await breaker.record_failure(admission, source)


async def _half_open(clock: FakeClock, *, openings: int = 1, spoke_s: float = 1, silent_s: float = 120) -> CircuitBreaker:
    breaker = _breaker(clock)
    await _fail(breaker, clock, "abcde", spoke_s=spoke_s, silent_s=silent_s)
    for opening in range(openings):
        assert breaker.state is OPEN and breaker.cooldown_s == COOLDOWN_S * 2 ** opening
        clock.advance(breaker.cooldown_s)
        assert breaker.state is HALF_OPEN
        if opening + 1 < openings:
            clock.advance(COOLDOWN_S)  # the turn of those whose last test failed
            await _fail(breaker, clock, "ab", spoke_s=spoke_s, silent_s=silent_s)
            if breaker.state is CLOSED:  # they had passed the test before they broke off, and those let in then break too
                await _fail(breaker, clock, "cde", spoke_s=spoke_s, silent_s=silent_s)
    clock.advance(COOLDOWN_S)
    return breaker


@pytest.mark.parametrize("openings", [1, 2, 5])
@pytest.mark.asyncio
async def test_a_test_stream_that_is_only_open_closes_nothing_and_one_that_goes_on_does(openings):
    breaker = await _half_open(clock := FakeClock(), openings=openings)
    test = await _started(breaker, "x")
    clock.advance(60)
    assert breaker.state_now is HALF_OPEN and breaker.state is HALF_OPEN
    breaker.record_going_on(test, waiting=False)  # the first word after a long quiet
    breaker.record_going_on(test, waiting=True)
    assert breaker.state_now is CLOSED and breaker.state is CLOSED


@pytest.mark.parametrize("openings", [1, 2, 5])
@pytest.mark.asyncio
async def test_after_stalls_five_seconds_of_words_are_enough_however_often_it_opened(openings):
    breaker = await _half_open(clock := FakeClock(), openings=openings)
    test = await _started(breaker, "x")
    await _speaks(breaker, clock, test, PROVEN_AFTER_S - 0.5)
    assert breaker.state is HALF_OPEN
    await _speaks(breaker, clock, test, 0.5)
    assert breaker.state is CLOSED


@pytest.mark.parametrize("openings, words_s", [(1, 5), (2, 10), (3, 20), (4, 30.5), (5, 30.5)])
@pytest.mark.asyncio
async def test_after_streams_that_broke_off_later_the_words_asked_for_double_up_to_that_age(openings, words_s):
    """Every reply breaks off after 30 s: one that has run for 5 s shows nothing, and it was let back in each time."""
    breaker = await _half_open(clock := FakeClock(), openings=openings, spoke_s=30, silent_s=0)
    test = await _started(breaker, "x")
    await _speaks(breaker, clock, test, words_s - 0.5)
    assert breaker.state is HALF_OPEN
    await _speaks(breaker, clock, test, 0.5)
    assert breaker.state is CLOSED


@pytest.mark.asyncio
async def test_a_whole_test_stream_closes_it_at_its_end_however_short_or_quiet():
    for lasts_s in (0.2, 20):
        breaker = await _half_open(clock := FakeClock(), openings=5, spoke_s=30, silent_s=0)
        test = await _started(breaker, "x")
        clock.advance(lasts_s)
        assert breaker.state is HALF_OPEN
        await breaker.record_success(test, "x")
        assert breaker.state is CLOSED


@pytest.mark.asyncio
async def test_a_row_of_openings_that_is_over_asks_for_no_more_words():
    breaker = await _half_open(clock := FakeClock(), openings=5, spoke_s=30, silent_s=0)
    await breaker.record_success(await _started(breaker, "x"), "x")
    clock.advance(61)  # closed for a whole window
    await _fail(breaker, clock, "abcde", spoke_s=2, silent_s=0)
    clock.advance(COOLDOWN_S)
    assert breaker.state is HALF_OPEN and breaker.cooldown_s == COOLDOWN_S
    test = await _started(breaker, "x")
    await _speaks(breaker, clock, test, 2)
    assert breaker.state is CLOSED


@pytest.mark.parametrize("sick", [lambda t, dice: stalls(1, 120), lambda t, dice: hangs(1)])
@pytest.mark.asyncio
async def test_one_that_was_well_before_the_trouble_and_is_again_is_back_with_the_first_tests(sick):
    """A word every 15 s, so some 30 calls after the cooldown. It was 200: its streams were minutes old when it began."""
    for sick_s in (900, 1500):
        well_again_s = WELL_FOR_S + sick_s
        calls, _ = await _traffic(_well_at_first(sick, until_s=well_again_s), seed=1, rate=2, seconds=well_again_s + 700)
        after = [(at, sent) for at, sent in calls if at >= well_again_s]
        first_test = min(at for at, sent in after if sent)
        assert len([at for at, sent in after if at > first_test and not sent]) <= 50


@pytest.mark.parametrize("ran_s", [30, 0])
@pytest.mark.asyncio
async def test_a_stream_begun_before_the_trouble_asks_for_no_more_words(ran_s):
    """Up to the last word of those that brought the opening. Its age says nothing of a provider that stalls at once."""
    breaker = _breaker(clock := FakeClock())
    old = await _started(breaker, "u") if ran_s else None
    clock.advance(ran_s)
    begun = [await _started(breaker, source) for source in "abcde"]
    clock.advance(1)
    old = old or await _started(breaker, "u")
    for admission in begun:
        breaker.record_going_on(admission, waiting=True)
    clock.advance(10)
    breaker.record_going_on(old, waiting=True)
    clock.advance(110)
    for source, admission in [*zip("abcde", begun, strict=True), ("u", old)]:
        await breaker.record_failure(admission, source)
    clock.advance(breaker.cooldown_s)
    await _fail(breaker, clock, "xy", spoke_s=1, silent_s=120)
    assert breaker.state is OPEN
    clock.advance(breaker.cooldown_s)
    test = await _started(breaker, "z")
    await _speaks(breaker, clock, test, PROVEN_AFTER_S - 0.5)
    assert breaker.state is HALF_OPEN
    await _speaks(breaker, clock, test, 0.5)
    assert breaker.state is CLOSED


@pytest.mark.asyncio
async def test_the_trouble_begins_with_the_last_word_of_any_failed_stream_not_the_first_to_fall_silent():
    """A stream begun between the two ran well for ten seconds of a provider that still worked: no test need do so."""
    breaker = _breaker(clock := FakeClock())
    begun = [await _started(breaker, source) for source in "abcde"]
    clock.advance(1)
    for admission in begun[:4]:
        breaker.record_going_on(admission, waiting=True)
    clock.advance(1)
    between = await _started(breaker, "u")
    await _speaks(breaker, clock, begun[4], 1)
    await _speaks(breaker, clock, between, 9)
    clock.advance(110)
    for source, admission in [*zip("abcde", begun, strict=True), ("u", between)]:
        await breaker.record_failure(admission, source)
    clock.advance(breaker.cooldown_s)
    await _fail(breaker, clock, "xy", spoke_s=1, silent_s=120)
    assert breaker.state is OPEN
    clock.advance(breaker.cooldown_s)
    test = await _started(breaker, "z")
    await _speaks(breaker, clock, test, PROVEN_AFTER_S)
    assert breaker.state is CLOSED


@pytest.mark.asyncio
async def test_the_longest_of_the_failed_streams_says_how_long_a_test_must_go_on_not_the_last():
    breaker = _breaker(clock := FakeClock())
    await _fail(breaker, clock, "abcde", spoke_s=4, silent_s=0)
    clock.advance(COOLDOWN_S)
    await _fail(breaker, clock, "xy", spoke_s=1, silent_s=0)
    assert breaker.state is OPEN
    clock.advance(2 * COOLDOWN_S)
    test = await _started(breaker, "z")
    await _speaks(breaker, clock, test, 3.5)
    assert breaker.state is HALF_OPEN
    await _speaks(breaker, clock, test, 0.5)
    assert breaker.state is CLOSED


@pytest.mark.asyncio
async def test_streams_that_fail_once_it_is_open_say_how_long_a_test_must_go_on_too():
    """Plain calls opened it, without a reply. The streams that hung beside them are given up a moment later."""
    breaker = _breaker(clock := FakeClock())
    hung = [(source, await breaker.admit(source)) for source in "abcde"]
    clock.advance(1)
    stalled = [await _started(breaker, source) for source in "xy"]
    clock.advance(119)
    for source, admission in hung:
        await breaker.record_failure(admission, source)
    assert breaker.state is OPEN
    clock.advance(1)
    for admission in stalled:
        await breaker.record_failure(admission, "x")
    clock.advance(COOLDOWN_S)
    test = await _started(breaker, "z")
    assert breaker.state is HALF_OPEN
    await _speaks(breaker, clock, test, PROVEN_AFTER_S)
    assert breaker.state is CLOSED


@pytest.mark.parametrize("closed_for_s, cooldowns", [(59, 2), (60, 1)])
@pytest.mark.asyncio
async def test_calls_that_hung_opened_it_when_they_were_made_not_when_they_were_given_up(closed_for_s, cooldowns):
    """Two minutes later: it had not been well in them, so it stays open for twice as long."""
    breaker = _breaker(clock := FakeClock())
    for source in "abcde":
        await breaker.record_failure(await breaker.admit(source), source)
    clock.advance(COOLDOWN_S)
    await breaker.record_success(await breaker.admit("x"), "x")
    assert breaker.state is CLOSED
    clock.advance(closed_for_s)
    hung = [(source, await breaker.admit(source)) for source in "abcde"]
    clock.advance(120)
    for source, admission in hung:
        await breaker.record_failure(admission, source)
    assert (breaker.state, breaker.cooldown_s) == (OPEN, cooldowns * COOLDOWN_S)


# -- clients: slow ones, and those that leave ------------------------------------------------------------------------
@pytest.mark.asyncio
async def test_a_client_slow_to_read_is_no_silence_of_the_providers():
    """Nobody asks the provider for more meanwhile. Three such callers would hold every test place."""
    breaker = await _half_open(clock := FakeClock())
    test = await _started(breaker, "x")
    clock.advance(1)
    breaker.record_going_on(test, waiting=False)
    clock.advance(PROVEN_AFTER_S - 1.5)
    assert breaker.state is HALF_OPEN
    clock.advance(0.5)
    assert breaker.state is CLOSED


@pytest.mark.parametrize("silent_s, closes", [(PROVEN_AFTER_S - 0.1, True), (PROVEN_AFTER_S, False)])
@pytest.mark.asyncio
async def test_ten_test_streams_left_close_it_unless_they_were_left_in_a_long_silence(silent_s, closes):
    breaker = await _half_open(clock := FakeClock(), openings=2)
    for number in range(10):
        test = await _started(breaker, f"x{number}")
        await _speaks(breaker, clock, test, 1)
        clock.advance(silent_s)
        assert breaker.state is HALF_OPEN
        await breaker.record_left(test)
    assert (breaker.state is CLOSED) is closes and breaker._running == {}


async def _left_in_silence(breaker: CircuitBreaker, clock: FakeClock, after_s: float, tests: int) -> None:
    for number in range(tests):
        test = await _started(breaker, f"x{number}")
        clock.advance(after_s)
        assert breaker.state is HALF_OPEN
        await breaker.record_left(test)


@pytest.mark.parametrize("after_s, tests", [(12, 25), (30, 10), (40, 10)])  # ten of them, and 300 s
@pytest.mark.asyncio
async def test_a_model_whose_clients_never_wait_for_its_first_word_is_not_shut_for_good(after_s, tests):
    breaker = _breaker(clock := FakeClock())
    await _fail(breaker, clock, "abcde", spoke_s=1, silent_s=120)
    clock.advance(COOLDOWN_S)
    await _left_in_silence(breaker, clock, after_s, tests)
    assert breaker.state is CLOSED


@pytest.mark.asyncio
async def test_one_whose_client_stays_decides_while_it_is_out_and_when_it_fails_the_rest_count_anew():
    breaker = _breaker(clock := FakeClock())
    await _fail(breaker, clock, "abcde", spoke_s=1, silent_s=120)
    clock.advance(COOLDOWN_S)
    await _left_in_silence(breaker, clock, 12, 20)
    stays = await _started(breaker, "s")
    await _left_in_silence(breaker, clock, 12, 6)  # 312 s
    assert breaker.state is HALF_OPEN
    await breaker.record_failure(stays, "s")
    await _left_in_silence(breaker, clock, 12, 24)
    assert breaker.state is HALF_OPEN
    await _left_in_silence(breaker, clock, 12, 1)
    assert breaker.state is CLOSED


@pytest.mark.asyncio
async def test_a_stalled_provider_most_of_whose_clients_leave_stays_shut_and_a_quiet_one_that_works_does_not():
    """The one was sent a third of the calls, the other was still shut twenty minutes after it was well."""
    def leaves(t: float, dice: random.Random) -> Call:
        call = stalls(dice.uniform(0, 3), 120)
        return left_after(dice.uniform(5, 30), call) if dice.random() < 0.9 else call

    def quiet(t: float, dice: random.Random) -> Call:
        lasts_s = dice.uniform(100, 200)
        return left_after(dice.uniform(6, 18), Call(lasts_s, True, [20 + 2 * i for i in range(40)]))

    calls, _ = await _traffic(leaves, seed=1)
    assert _sent_after(calls, 1800)[0] <= 400
    calls, _ = await _traffic(lambda t, dice: stalls(1, 120) if t < 600 else quiet(t, dice), seed=1, seconds=1800)
    assert _sent_after(calls, 1200) == (len([at for at, _ in calls if at >= 1200]),) * 2


@pytest.mark.asyncio
async def test_both_breakers_of_a_gate_hear_that_a_stream_goes_on_and_a_gate_without_any_does_not_mind():
    board = BreakerBoard({"p": (shared := _breaker(clock := FakeClock()))})
    first = board.gate("p", None, "a")
    assert await first.admit()
    await first.failed()  # makes the tenant's own
    gate = board.gate("p", None, "a")
    assert await gate.admit()
    await gate.started()
    clock.advance(3)
    gate.goes_on(waiting=False)
    for breaker in (shared, board.tenant("p", None, "a", create=False)):
        [reply] = breaker._running.values()
        assert (reply.said - reply.began, reply.waiting) == (3, False)
    BreakerBoard({}).gate("p", None, "a").goes_on(waiting=True)
