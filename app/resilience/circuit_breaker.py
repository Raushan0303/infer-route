import math
import time
import logging
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import Enum
from app.core.config import settings
from app.core.constants import CIRCUIT_CLOSED, CIRCUIT_OPEN, CIRCUIT_HALF_OPEN
from app.observability.metrics import circuit_breaker_state

logger = logging.getLogger("inferroute")


class CircuitBreakerState(Enum):
    CLOSED = CIRCUIT_CLOSED
    OPEN = CIRCUIT_OPEN
    HALF_OPEN = CIRCUIT_HALF_OPEN


@dataclass(frozen=True, eq=False)  # each is its own call's, and no other's however alike
class Admission:
    """A call of `source` the breaker let through at `at`. `test_round` names the half-open round whose test slot it
    took, if any.

    Only the call holding a test slot may hand it back (record_no_verdict):
    a call let in while the breaker was closed, still running when it
    opened and cooled down, holds none, and must not free the slot the
    current test call holds.
    """

    test_round: int | None = None
    source: str | None = None
    at: float = math.inf  # of one nobody let through: it took no time


# The values the inferroute_circuit_breaker_state gauge documents.
GAUGE_VALUES = {CircuitBreakerState.CLOSED: 0, CircuitBreakerState.OPEN: 1, CircuitBreakerState.HALF_OPEN: 2}


def report_state_as(label: str, state: Callable[[], CircuitBreakerState]) -> None:
    """Show `state()` on the gauge under `label`, worked out at each scrape (RUN-O7).

    The gauge used to be set when a call changed the state, so a breaker
    nobody called after it opened showed "open" for ever, and ticketed.
    """
    circuit_breaker_state.labels(provider=label).set_function(lambda: GAUGE_VALUES[state()])


_WINDOW_BUCKETS = 10  # the failure window is counted in this many slices, so its memory does not grow with traffic
# Tenants counted apart in one slice of the window; the calls of any past them count as one tenant's.
MAX_SOURCES_PER_SLICE = 1024
_THE_REST = ""
_STREAK_KEPT = 1024  # failures in a row remembered: more than any threshold asks for
# For how long a test call's stream must go on saying something, at most, to close the breaker the first time it has
# opened (CircuitBreaker).
PROVEN_AFTER_S = 5.0
_LEFT_KEPT = 1024  # streams whose clients left, remembered for a window at most: the newest ones
# For how long a tenant whose test call was refused leaves the only place to the others, where there is but one.
_ONLY_PLACE_LEFT_S = 1.0


@dataclass
class _Tally:
    calls: int = 0
    failures: int = 0
    longest_s: float = 0.0  # how long the longest-lived of its failures had been replying; 0 when none had begun to
    failed_after_s: float = 0.0  # how long its failures had been replying, together
    young: int = 0  # streams begun in the window that ran, or run, and are not older than that (not in `calls`)

    def count(self, failed: bool, ran_s: float = 0.0) -> None:
        self.calls += 1
        self.failures += int(failed)
        self.failed_after_s += ran_s
        self.longest_s = max(self.longest_s, ran_s)

    def include(self, other: "_Tally") -> None:
        self.calls += other.calls
        self.failures += other.failures
        self.failed_after_s += other.failed_after_s
        self.longest_s = max(self.longest_s, other.longest_s)


@dataclass(frozen=True)
class _Failure:
    source: str | None
    at: float
    ran_s: float  # how long its reply had been arriving: 0 when none had begun
    well_until: float  # when the provider last said something in it; when it was let through, if it never did


@dataclass
class _Reply:
    """A stream that has begun and not ended."""

    began: float
    said: float  # when the provider last said something, or the gateway began to wait for more
    waiting: bool = True  # the gateway waits for more; not while a client is slow to read what has come

    def lasted_s(self, now: float) -> float:
        """How old it was when the provider last said something. Time in which nobody asked for more is no silence."""
        return (self.said if self.waiting else now) - self.began

    def silent_s(self, now: float) -> float:
        return now - self.said if self.waiting else 0.0


@dataclass
class _Slice:
    number: int
    total: _Tally = field(default_factory=_Tally)
    by_source: dict[str | None, _Tally] = field(default_factory=dict)


class FailureWindow:
    """Calls and failures over the last `window_s` seconds, in fixed slices, by whose calls they were.

    Reading it changes nothing and goes over copies: the metrics scrape asks
    too, from another thread.
    """

    def __init__(self, window_s: float, clock: Callable[[], float]):
        self._slice_s = window_s / _WINDOW_BUCKETS
        self._clock = clock
        self._slices: deque[_Slice] = deque()  # oldest first

    def add(self, failed: bool, source: str | None = None, *, ran_s: float = 0.0, at: float | None = None) -> None:
        """Count one call, now or in the slice of `at`: for nothing when the window has left that one behind."""
        now = int(self._clock() // self._slice_s)
        current = self._slice(now if at is None else int(at // self._slice_s))
        self._drop_old(now)
        if source not in current.by_source and len(current.by_source) >= MAX_SOURCES_PER_SLICE:
            source = _THE_REST
        current.by_source.setdefault(source, _Tally()).count(failed, ran_s)
        current.total.count(failed, ran_s)

    def _slice(self, number: int) -> _Slice:
        place = len(self._slices)
        while place and self._slices[place - 1].number > number:
            place -= 1
        if not place or self._slices[place - 1].number != number:
            self._slices.insert(place, _Slice(number))
            return self._slices[place]
        return self._slices[place - 1]

    def total(self) -> _Tally:
        """Everyone's calls and failures in the window, at the same small cost however many sources there are."""
        summed = _Tally()
        for counted in self._live():
            summed.include(counted.total)
        return summed

    def by_source(self) -> dict[str | None, _Tally]:
        """Each source's calls and failures in the window: over a millisecond with a thousand sources."""
        summed: dict[str | None, _Tally] = {}
        for counted in self._live():
            for source, tally in list(counted.by_source.items()):
                summed.setdefault(source, _Tally()).include(tally)
        return summed

    def _live(self) -> list[_Slice]:
        """The slices the window still covers; an old one stays in the table until the next call is counted."""
        number = int(self._clock() // self._slice_s)
        return [counted for counted in list(self._slices) if counted.number > number - _WINDOW_BUCKETS]

    def clear(self) -> None:
        self._slices.clear()

    def _drop_old(self, number: int) -> None:
        while self._slices and self._slices[0].number <= number - _WINDOW_BUCKETS:
            self._slices.popleft()


class CircuitBreaker:
    """Stops calls to a provider that keeps failing, and lets a few test calls through after a cooldown.

    Every half-open breaker reaches a verdict (RR-1). Only a test call's
    success or failure used to end half-open, so a test call that ended with
    neither (refused before sending, cancelled, stopped by the retry budget)
    kept the test slot for good: every later call to the provider was refused
    until the gateway restarted. Now such a call gives its slot back
    (record_no_verdict), and a slot held past `half_open_timeout_s` reopens
    the breaker for a new test after the cooldown.

    `half_open_max_calls` test calls may be out at once, the last of them
    never of a tenant that has one out already, and any that succeeds closes
    it, even when others of its round failed first and opened it again. With
    one, everybody waited for that one: a plain call of 100 s lengthened an
    outage that was over by 100 s (ROUTE-B2).

    A passing health probe does not close it: the probe is a models-list
    call, which passes while chat calls fail or hang (overload), and closing
    on it would send every call to such a provider where the breaker lets
    a few test calls through.

    It opens on `failure_threshold` failures in a row, or on a failure rate:
    at least `failure_rate` of the calls in the last `window_s`, once there
    are `minimum_calls` of them. Only failures in a row used to count, so a
    provider failing every other call never opened (RR-2). Each time it opens
    again without having stayed closed for a whole window, it stays open
    twice as long, up to `max_cooldown_s`, so a provider that keeps failing
    is tested less and less often.

    A breaker several tenants share is told whose call each result is
    (`source`), and one tenant alone can never open it, since its failures
    may be its own doing: a prompt the server answers with a 500, or one too
    long for the read timeout (WIRE-R1). Whatever its kind, a failure is
    evidence for everyone once other tenants have it too (WIRE-R3):

    - in a row: failures of at least two tenants, none of them counting for
      more than half the threshold (rounded up), so a tenant's string of bad
      calls plus one unlucky call of another's is not enough;
    - by rate: the calls of everyone but the tenant that failed most must be
      at least half of `minimum_calls` and fail at the rate as well. Without
      the first, ten bad calls one tenant had in flight at once and a single
      failed call of another's opened it: one of one is 100%.
    - half-open: a tenant whose test call failed gives its slot to the
      others, and leaves the tests to them for one base cooldown, now and
      each time the breaker is half-open again until it closes. Only failed
      tests of two tenants open it again, for twice as long. One was enough:
      a tenant whose calls failed at once ended each round while another's
      good test call was still out, and kept a provider that worked shut for
      everybody, five minutes at a time (SHARE-N1).

    Without a source (one tenant's own breaker, an MCP replica's) every
    failure counts alike.

    A refusal (a 4xx about the request, a 429) is an answer while the breaker
    is closed. Of a test call it is no verdict (record_refusal): it shows that
    the front door works, not that the model answers. One quick 400 used to
    let everybody back in to a provider whose streams still stalled, and with
    one refusal in ten calls it got 18 times as many of them (ROUTE-N3).

    - Its place is free again at once, so refusals keep nobody out: the first
      call the model does answer closes the breaker. With nothing but refused
      calls it stays half-open, and goes on letting them through.
    - A tenant whose test call was refused never takes the last free place for
      a base cooldown after it, or tenants that send nothing but bad requests
      could hold all of them. Where there is one place only, it leaves that to
      the others for a second, and only if another found it taken within the
      last cooldown: left for nobody, it kept out a client that repairs its
      refused call at once, for good.

    A stream is one call, judged by how it ends (ROUTE-C1). Its start used to
    count as a success and its break as a failure, so a provider that broke
    off 80% of its replies never had failures in a row, nor half of its calls
    failed. But the broken ones end first: with only the ends counted, a
    provider whose replies take minutes, and that breaks off one in twenty
    after seconds, showed nothing but breaks for its first minutes, and was
    closed. So a stream still running counts as gone well once it has run for
    longer than those that failed (_proven_since): it has come past the point
    where they broke. While the only failures are calls that got no reply at
    all, that is its start, as before.

    - half-open: a test call's stream closes the breaker when the provider
      still says something past the age at which the failed ones ended,
      PROVEN_AFTER_S at most, or when it ends whole before that; until then it
      keeps its slot. So its length never holds back a provider that is well
      again, and when no reply had begun its start is enough. Being open is
      not enough: a provider whose replies begin and then stall was let back
      in after five seconds of silence, each time, and was sent 22 to 43% of
      all streams for as long as it was sick (ROUTE-N1).
    - each opening in a row doubles that most, as it does the cooldown, up to
      the age at which the failed streams fell silent: a provider that breaks
      every reply off after 30 s passes a test of 5 s. Only streams
      begun since the trouble did say that age (_sick_since): those that had
      run well for ten minutes by then had minutes of words asked of a
      provider that worked again.

    A stream whose client left says what it had shown by then (record_left).
    Dropped without a word, those of an autocomplete, where 99 in 100 leave
    within seconds, took the good calls out of the count and left the breaks:
    one in twenty shut a provider that worked. So one that had outlived the
    broken ones counts as gone well. One that had outlived the average of
    them, but not all, weighs as a young running one does. A younger one is
    nothing: a provider that breaks every reply off after ten seconds would
    never be shut if those who left after one spoke for it.

    - half-open: once `minimum_calls` test streams have been left, and none
      has failed, it closes. Clients that never stay for PROVEN_AFTER_S kept
      it half-open for good. Those left in a silence that long show no more
      than a stall does, so they close it only once a test call that its
      client stays for would have failed (_left_for_as_long_as_it_takes): a
      model that thinks for longer than its clients wait stayed shut for good.
    """

    def __init__(
        self,
        provider_id: str,
        failure_threshold: int = None,
        cooldown_seconds: int = None,
        half_open_max_calls: int = None,
        half_open_timeout_s: float | None = None,
        clock: Callable[[], float] = time.monotonic,  # never the time of day: a clock set back would keep it open
        *,
        failure_rate: float | None = None,
        minimum_calls: int | None = None,
        window_s: float | None = None,
        max_cooldown_s: float | None = None,
        report_state: bool = True,
    ):
        self.provider_id = provider_id
        self._failure_threshold = failure_threshold or settings.circuit_breaker_failure_threshold
        self._cooldown = cooldown_seconds or settings.circuit_breaker_cooldown_seconds
        self._half_open_max = half_open_max_calls or settings.circuit_breaker_half_open_max_calls
        self._half_open_timeout = half_open_timeout_s or settings.circuit_breaker_half_open_timeout_s
        self._clock = clock
        self._failure_rate = failure_rate or settings.circuit_breaker_failure_rate
        self._minimum_calls = minimum_calls or settings.circuit_breaker_minimum_calls
        self._window_s = window_s or settings.circuit_breaker_window_s
        self._max_cooldown = max(self._cooldown, max_cooldown_s or settings.circuit_breaker_max_cooldown_seconds)
        self._window = FailureWindow(self._window_s, clock)
        self._trips = 0  # times opened since it last stayed closed for a whole window
        self._open_for = float(self._cooldown)  # this opening's cooldown
        self._closed_at = clock()
        self._streak: deque[_Failure] = deque(maxlen=_STREAK_KEPT)  # failures in a row, oldest first
        self._running: dict[Admission, _Reply] = {}  # the calls whose streams have begun and not ended
        self._test_streams: list[Admission] = []  # those of them that are test calls'; all a refused call looks through
        self._left: deque[tuple[float, str | None]] = deque(maxlen=_LEFT_KEPT)  # of young ones: when begun, and whose
        # When the trouble of these openings in a row began: none of the calls that brought the first of them heard
        # anything later. Of the streams begun since then that failed: how long the longest ran, and up to which
        # age the provider said something in any.
        self._sick_since = math.inf
        self._failed_after_s = 0.0
        self._fell_silent_after_s = -math.inf
        self._last_failure_time = 0.0  # the one that opened it, which its cooldown runs from
        self._test_round = 0  # counts the half-open rounds, so a slot is handed back only to its own round
        # Test calls of rounds before this one are overtaken by a later
        # failure verdict (each opening sets it), so their success no longer closes.
        self._first_live_round = 1
        self._tests: list[Admission] = []  # while half-open: this round's test calls that are out, oldest first
        # Test calls' streams whose clients left, since a test call last failed: those that were saying something, and
        # those that had long been silent.
        self._tests_left = 0
        self._left_in_silence = 0
        self._failed_tests: dict[str | None, float] = {}  # since it last closed: each tenant's last failed test call
        self._refused_tests: dict[str, float] = {}  # the tenants that leave the last place to others for it, and since when
        # Who found every place taken last, and when: the last two of them, so that whoever asks next can be told
        # from another who waits.
        self._found_it_full: dict[str | None, float] = {}
        self._state = CircuitBreakerState.CLOSED
        # False for a breaker whose name must not become a metric label (a tenant, a model name a caller typed).
        if report_state:
            report_state_as(provider_id, lambda: self.state_now)

    def spawn(self, name: str, *, report_state: bool = True) -> "CircuitBreaker":
        """A new, closed breaker with this one's settings and clock: one for another deployment, or a tenant."""
        return CircuitBreaker(
            name, self._failure_threshold, self._cooldown, self._half_open_max, self._half_open_timeout,
            self._clock, failure_rate=self._failure_rate, minimum_calls=self._minimum_calls,
            window_s=self._window_s, max_cooldown_s=self._max_cooldown, report_state=report_state)

    @property
    def cooldown_s(self) -> float:
        """How long the current (or last) opening lasts before a test call."""
        return self._open_for

    @property
    def _failure_count(self) -> int:
        """Failures in a row."""
        return len(self._streak)

    @property
    def state_now(self) -> CircuitBreakerState:
        """The state a call arriving now would meet, found without changing anything.

        For the metrics scrape, which runs on another thread, and for a
        breaker nobody calls: its cooldown ends whether or not a call comes.
        """
        if self._state != CircuitBreakerState.CLOSED and self._test_stream_runs_on():
            return CircuitBreakerState.CLOSED
        if self._state == CircuitBreakerState.OPEN and self._clock() - self._last_failure_time >= self._open_for:
            return CircuitBreakerState.HALF_OPEN
        if self._state == CircuitBreakerState.HALF_OPEN and self._test_overdue():
            return CircuitBreakerState.OPEN
        return self._state

    @property
    def state(self) -> CircuitBreakerState:
        return self._catch_up()

    def _catch_up(self) -> CircuitBreakerState:
        """Step to the state the clock says it is in by now."""
        self._close_if_a_test_runs_on()
        now = self.state_now
        if self._state == CircuitBreakerState.OPEN and now == CircuitBreakerState.HALF_OPEN:
            self._state = now
            self._test_round += 1
            self._tests_left = self._left_in_silence = 0
            logger.info("Circuit breaker %s: OPEN → HALF_OPEN", self.provider_id)
        elif self._state == CircuitBreakerState.HALF_OPEN and now == CircuitBreakerState.OPEN:
            # Its test call never reported (lost to a path that records
            # nothing): open again, and test anew after the cooldown.
            self._reopen()
            logger.warning("Circuit breaker %s: HALF_OPEN → OPEN (no verdict from its test call in %ss)",
                           self.provider_id, self._half_open_timeout)
        return self._state

    def seconds_until_admitted(self, source: str | None = None) -> float:
        """How long until this breaker may let a call of `source` through: a client's Retry-After when it refuses.

        Open: the rest of its cooldown. Half-open with its test calls out:
        1 s, since one can close it at any moment. Otherwise 0. A tenant that
        leaves the next test to the others waits for its own turn besides.
        """
        state = self.state
        if state == CircuitBreakerState.OPEN:
            cooldown_left = max(0.0, self._open_for - (self._clock() - self._last_failure_time))
            return cooldown_left + self._head_start_for_others(source)
        if state == CircuitBreakerState.HALF_OPEN:
            if self._tests_out(source):
                return 1.0
            return self._turn_in(source)
        return 0.0

    @property
    def seconds_until_test(self) -> float:
        """How long until this breaker may let the next call through, whoever makes it."""
        return self.seconds_until_admitted()

    def _head_start_for_others(self, source: str | None) -> float:
        """How long a test of `source` waits after the others' may go: 0, unless its last one failed."""
        return float(self._cooldown) if source is not None and source in self._failed_tests else 0.0

    def _turn_in(self, source: str | None) -> float:
        """Seconds until a half-open breaker takes a test call of `source`."""
        others_go_from = max(self._half_open_since, self._failed_tests.get(source, 0.0))
        return max(0.0, others_go_from + self._head_start_for_others(source) - self._clock())

    @property
    def _half_open_since(self) -> float:
        return self._last_failure_time + self._open_for

    def _tests_out(self, source: str | None) -> bool:
        """Whether every test call this tenant may make now is out already."""
        kept_for_others = source is not None and (any(test.source == source for test in self._tests)
                                                  or self._was_refused_lately(source))
        return len(self._tests) >= self._half_open_max - kept_for_others

    def _was_refused_lately(self, source: str) -> bool:
        now = self._clock()
        if self._half_open_max > 1:
            lately_s = float(self._cooldown)
        elif any(whose != source and now - at < self._cooldown for whose, at in self._found_it_full.items()):
            lately_s = _ONLY_PLACE_LEFT_S
        else:
            return False  # nobody waits for the only place: left free, it would keep this tenant itself out
        return now - self._refused_tests.get(source, -math.inf) < lately_s

    def _test_overdue(self) -> bool:
        return bool(self._tests) and self._clock() - self._tests[0].at >= self._half_open_timeout

    def _reopen(self) -> None:
        self._last_failure_time = self._clock()
        self._tests.clear()
        self._state = CircuitBreakerState.OPEN

    @property
    def state_value(self) -> int:
        return GAUGE_VALUES[self.state]

    async def can_execute(self) -> bool:
        return await self.admit() is not None

    async def admit(self, source: str | None = None) -> Admission | None:
        """Let a call of `source` through (its Admission), or None while the breaker refuses it."""
        state = self.state
        if state == CircuitBreakerState.CLOSED:
            return Admission(source=source, at=self._clock())
        if state == CircuitBreakerState.HALF_OPEN and len(self._tests) >= self._half_open_max:
            self._found_it_full.pop(source, None)
            self._found_it_full = dict([*self._found_it_full.items(), (source, self._clock())][-2:])
        if state == CircuitBreakerState.OPEN or self._tests_out(source) or self._turn_in(source) > 0:
            return None
        self._found_it_full.pop(source, None)
        test = Admission(self._test_round, source, self._clock())
        self._tests.append(test)
        return test

    async def record_no_verdict(self, admission: Admission) -> None:
        """An admitted call ended without showing whether the provider works: give back its test slot, if it holds one.

        It was refused before anything was sent, cancelled, or never made.
        The slot goes to the next call, which becomes the test. A call let in
        while the breaker was closed, or in an earlier half-open round, holds
        no slot of the current round, and hands nothing back: else every such
        call ending at once (a shutdown) would let one more test call out.
        """
        self._close_if_a_test_runs_on()  # this one's may have, before it stopped
        self._running.pop(admission, None)
        self._tests = [test for test in self._tests if test is not admission]

    async def record_refusal(self, admission: Admission, source: str | None = None) -> None:
        """The provider answered the call `admission` let through with a refusal: a 4xx about the request, or a 429.

        An answer while the breaker is closed. Of a test call it is no verdict, and the place goes to the next call.
        """
        if self._state == CircuitBreakerState.CLOSED:
            await self.record_success(admission, source)
            return
        if source is not None and admission in self._tests:
            now = self._clock()
            self._refused_tests = {whose: at for whose, at in self._refused_tests.items() if now - at < self._cooldown}
            self._refused_tests[source] = now
        await self.record_no_verdict(admission)

    async def record_left(self, admission: Admission) -> None:
        """Nobody reads the call on: its client left, or a limit of the gateway's or a shutdown ended it.

        A stream had run well until then, and that counts for as much as it shows (the class says how much).
        Any other call has shown nothing.
        """
        reply = self._running.get(admission)
        if reply is not None and self._state == CircuitBreakerState.CLOSED:
            ran_s = self._clock() - reply.began
            every = self._window.total()
            if ran_s > max(every.longest_s, self._streak_longest_s()):
                await self.record_success(admission, admission.source)
            elif ran_s * every.failures > every.failed_after_s:
                self._left.append((reply.began, admission.source))
        elif reply is not None and admission in self._tests:
            if reply.silent_s(self._clock()) < PROVEN_AFTER_S:
                self._tests_left += 1
            else:
                self._left_in_silence += 1
            if self._tests_left >= self._minimum_calls or self._left_for_as_long_as_it_takes(admission):
                logger.info("Circuit breaker %s: HALF_OPEN → CLOSED (%d test streams were left, and none failed)",
                            self.provider_id, self._tests_left + self._left_in_silence)
                self._close()
        await self.record_no_verdict(admission)

    def _left_for_as_long_as_it_takes(self, admission: Admission) -> bool:
        """Whether test streams were left in silence for so long that one whose client stays would have shown a stall.

        None failed for twice the time a test call may take, and none that is out is older than the one left now: one
        that somebody waits out is the oldest until it fails. After once that time, a provider that stalled, nine in
        ten of whose clients left, was let back in every fifteenth time.
        """
        since = max([self._half_open_since, *self._failed_tests.values()])
        return (self._left_in_silence >= self._minimum_calls and self._tests[0] is admission
                and self._clock() - since >= 2 * self._half_open_timeout)

    async def record_start(self, admission: Admission) -> None:
        """The reply to the call `admission` let through has begun, as a stream: how it goes on, and ends, says more."""
        now = self._clock()
        self._running[admission] = _Reply(now, now)
        if admission.test_round is not None:
            self._test_streams = [test for test in self._test_streams if test in self._running] + [admission]

    def record_going_on(self, admission: Admission, *, waiting: bool) -> None:
        """More of the stream has come, or (`waiting`) is asked for. Twice for every event of every stream: cheap."""
        reply = self._running.get(admission)
        if reply is not None:
            reply.said, reply.waiting = self._clock(), waiting

    def _test_stream_runs_on(self) -> bool:
        """Whether the provider has gone on with a test call's stream past where the failed ones broke off."""
        return any(self._shows_it_works(test) for test in self._test_streams)

    def _shows_it_works(self, test: Admission) -> bool:
        reply = self._running.get(test)
        if reply is None or not self._is_the_verdict(test):
            return False
        lasted_s = reply.lasted_s(self._clock())
        at_most_s = PROVEN_AFTER_S * self._open_for / self._cooldown
        return (lasted_s >= min(PROVEN_AFTER_S, self._failed_after_s)
                and (lasted_s >= at_most_s or lasted_s > self._fell_silent_after_s))

    def _close_if_a_test_runs_on(self) -> None:
        if self._state != CircuitBreakerState.CLOSED and self._test_stream_runs_on():
            logger.info("Circuit breaker %s: %s → CLOSED (a test call's stream runs on)", self.provider_id,
                        self._state.name)
            self._close()

    async def record_success(self, admission: Admission | None = None, source: str | None = None) -> None:
        """The provider answered the call `admission` let through, a stream to its end.

        Only a test call closes a breaker that opened. A success of a call let
        in while the breaker was closed is no verdict, or a half-broken
        provider under load would be closed again by the next call that
        happened to succeed, while the real test call is still out.

        A test call still counts when it outlasts the half-open timeout and
        the breaker has moved on to a new round, half-open or open again:
        healthy Claude calls can last longer than that timeout, and ignoring
        them would keep such a provider's breaker from ever closing. It stops
        counting once a newer verdict exists (a failed test call, or a close
        and a new opening), since its answer is older than that verdict.

        A caller that keeps no admissions (None: the MCP gateway) has its
        success taken as the test call's while half-open.
        """
        reply = self._running.pop(admission, None) if admission is not None else None
        if self._state == CircuitBreakerState.CLOSED:
            at = self._clock()
            every = self._window.total()
            if reply is not None and (every.failures or self._streak):
                # It went well from the moment it had outlived those that failed: long ago, for a long stream,
                # which says nothing of what the provider has done since.
                at = min(at, reply.began + max(every.longest_s, self._streak_longest_s()))
            self._window.add(failed=False, source=source, at=at)
            self._end_streak(at)
        elif self._is_the_verdict(admission):
            logger.info("Circuit breaker %s: %s → CLOSED (test call succeeded)",
                        self.provider_id, self._state.name)
            self._close()

    def _streak_longest_s(self) -> float:
        return max((failure.ran_s for failure in self._streak), default=0.0)

    def _end_streak(self, at: float) -> None:
        """Forget the failures up to `at`, when a call went well."""
        while self._streak and self._streak[0].at <= at:
            self._streak.popleft()

    def _proven_since(self, longest_s: float) -> list[float]:
        """Since when each running stream has been older than `longest_s`, the longest-lived failure's age.

        Its age, silent or not. A model may think for minutes before its first word: with only streams that had
        spoken counted, a healthy one that broke off one reply in twenty was shut. A stalled stream counts here
        until the first of them fails, minutes old, and none outlives that one.
        """
        now = self._clock()
        return [reply.began + longest_s for reply in list(self._running.values()) if reply.began + longest_s < now]

    def _with_running(self, ended: _Tally, *, but: str | None = None) -> _Tally:
        """`ended`, the calls that ended in the window, with the streams proven well in it: but not those of `but`."""
        now = self._clock()
        proven = young = 0
        for admission, reply in list(self._running.items()):
            age_s = now - reply.began
            if but is not None and admission.source == but:
                continue
            if age_s > ended.longest_s:
                proven += age_s - ended.longest_s < self._window_s
            else:
                young += age_s < self._window_s
        young += sum(now - began < self._window_s and (but is None or source != but) for began, source in self._left)
        return _Tally(ended.calls + proven, ended.failures, ended.longest_s, young=young)

    def _is_the_verdict(self, admission: Admission | None) -> bool:
        """Whether a result decides this opening: a test call's, from a round no verdict has overtaken."""
        if admission is None:
            return self._state == CircuitBreakerState.HALF_OPEN
        return admission.test_round is not None and admission.test_round >= self._first_live_round

    async def record_failure(self, admission: Admission | None = None, source: str | None = None) -> None:
        """The provider failed a call of `source` that `admission` let through.

        Once the breaker has opened, only a test call says anything new: a
        call let in earlier that fails late neither opens it again nor
        lengthens its cooldown, as its success would not close it.
        """
        self._close_if_a_test_runs_on()  # this one's may have, before it broke off
        now = self._clock()
        reply = self._running.pop(admission, None) if admission is not None else None
        ran_s = now - reply.began if reply is not None else 0.0
        took_s = max(ran_s, now - admission.at) if admission is not None else 0.0
        if reply is not None and reply.began > self._sick_since:
            self._failed_after_s = max(self._failed_after_s, ran_s)
            self._fell_silent_after_s = max(self._fell_silent_after_s, reply.lasted_s(now))
        if self._state == CircuitBreakerState.HALF_OPEN and self._is_the_verdict(admission):
            self._tests = [test for test in self._tests if test is not admission]
            self._failed_tests[source] = now
            self._tests_left = self._left_in_silence = 0
            failed = [tenant for tenant, at in self._failed_tests.items() if at >= self._half_open_since]
            if source is not None and len(failed) < 2:
                logger.info("Circuit breaker %s: a test call failed; the others' decide", self.provider_id)
                return
            self._trip(took_s)
            logger.warning("Circuit breaker %s: HALF_OPEN → OPEN (test calls of %d tenant(s) failed; open for %.0fs)",
                           self.provider_id, len(failed), self._open_for)
        if self._state != CircuitBreakerState.CLOSED:
            return
        longest_s = max(ran_s, self._streak_longest_s())
        self._end_streak(max(self._proven_since(longest_s), default=-math.inf))
        well_until = now - (reply.silent_s(now) if reply is not None else took_s)
        self._streak.append(_Failure(source, now, ran_s, well_until))
        self._window.add(failed=True, source=source, ran_s=ran_s)
        why = self._reason_to_open()
        if why is not None:
            self._trip(took_s)
            logger.warning("Circuit breaker %s: CLOSED → OPEN (%s; open for %.0fs)",
                           self.provider_id, why, self._open_for)

    def _reason_to_open(self) -> str | None:
        """What the failures so far show, in words for the log, or None while they are not enough to open on."""
        if self._streak_opens():
            sources = {failure.source for failure in self._streak}
            return f"{self._failure_count} consecutive failures, of {len(sources)} tenant(s)"
        # Every failed call comes here, so the tenants are told apart only once
        # the calls together fail at the rate. That is rare while the breaker
        # stays closed: one tenant must be the cause, and its own breaker,
        # at the same rate, stops its calls.
        every = self._with_running(self._window.total())
        if (every.calls >= self._minimum_calls and self._failing(every)
                and self._others_fail_too(self._window.by_source())):
            return f"{every.failures} of the last {every.calls} calls failed"
        return None

    def _streak_opens(self) -> bool:
        if self._streak_is_of_few():
            return False
        by_source = Counter(failure.source for failure in self._streak)
        if None in by_source:
            return self._failure_count >= self._failure_threshold
        most_of_one = (self._failure_threshold + 1) // 2
        return (len(by_source) >= 2
                and sum(min(n, most_of_one) for n in by_source.values()) >= self._failure_threshold)

    def _are_few(self, failures: int, calls: int) -> bool:
        """Whether `failures` are few among `calls`, with the streams that are too young to judge taken as well.

        In the first seconds of a burst (a start, the end of an outage) hardly any stream can have outlived
        the broken ones, and a provider that broke one in twenty showed five breaks in a row, or half of ten calls.
        """
        return failures < self._failure_rate / 2 * calls

    def _streak_is_of_few(self) -> bool:
        """_are_few() for the streak: among the streams that began when those that broke in it did."""
        began = [failure.at - failure.ran_s for failure in self._streak if failure.ran_s > 0]
        if not began:
            return False
        first, last = min(began), max(began)
        with_them = sum(first <= since <= last
                        for since in [*(reply.began for reply in self._running.values()),
                                      *(since for since, _ in self._left)])
        return self._are_few(self._failure_count, self._failure_count + with_them)

    def _failing(self, tally: _Tally) -> bool:
        return (tally.failures >= self._failure_rate * tally.calls
                and not self._are_few(tally.failures, tally.calls + tally.young))

    def _others_fail_too(self, tallies: dict[str | None, _Tally]) -> bool:
        """Whether, with the tenant that failed most left out, enough calls are left and they still fail at the rate."""
        if None in tallies:
            return True
        worst = max(tallies, key=lambda source: tallies[source].failures)
        others = _Tally()
        for source, tally in tallies.items():
            if source != worst:
                others.include(tally)
        others = self._with_running(others, but=worst)
        return others.calls * 2 >= self._minimum_calls and self._failing(others)

    @property
    def answering(self) -> bool:
        """Whether a call in the window succeeded, or a stream runs on."""
        every = self._window.total()
        return every.calls > every.failures or bool(self._proven_since(every.longest_s))

    def _trip(self, took_s: float) -> None:
        """Open, for twice as long as last time unless it stayed closed for a whole window since.

        Up to when the call that opens it was let through, `took_s` ago: a provider that breaks its
        streams off after two minutes, or never answers, was no better in those.

        The test calls of the round it ends are still out, and the success of one closes it: a newer
        answer than the failures. Those of the rounds before are not.
        """
        now = self._clock()
        if self._state == CircuitBreakerState.CLOSED and now - took_s - self._closed_at >= self._window_s:
            self._trips = 0
        if self._trips == 0:
            self._sick_since = max((failure.well_until for failure in self._streak), default=now)
            self._failed_after_s = self._window.total().longest_s
            self._fell_silent_after_s = -math.inf
        self._trips += 1
        self._open_for = min(self._cooldown * 2 ** (self._trips - 1), self._max_cooldown)
        self._first_live_round = self._test_round + (self._state == CircuitBreakerState.CLOSED)
        self._last_failure_time = now
        self._tests.clear()
        self._state = CircuitBreakerState.OPEN

    def _close(self) -> None:
        self._closed_at = self._clock()
        self._window.clear()  # what failed before the opening has been judged already
        self._streak.clear()
        self._left.clear()
        self._failed_tests.clear()
        self._refused_tests.clear()
        self._found_it_full.clear()
        self._test_streams = []
        self._state = CircuitBreakerState.CLOSED

    def reset(self) -> None:
        self._trips = 0
        self._open_for = float(self._cooldown)
        self._close()
