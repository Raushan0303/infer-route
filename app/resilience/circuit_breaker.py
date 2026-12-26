import time
import logging
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from app.core.config import settings
from app.core.constants import CIRCUIT_CLOSED, CIRCUIT_OPEN, CIRCUIT_HALF_OPEN
from app.observability.metrics import circuit_breaker_state

logger = logging.getLogger("inferroute")


class CircuitBreakerState(Enum):
    CLOSED = CIRCUIT_CLOSED
    OPEN = CIRCUIT_OPEN
    HALF_OPEN = CIRCUIT_HALF_OPEN


def _wall_clock() -> float:
    return time.time()  # looked up at each call, so a test can stand in for the clock


@dataclass(frozen=True)
class Admission:
    """A call the breaker let through. `test_round` names the half-open round whose test slot it took, if any.

    Only the call holding a test slot may hand it back (record_no_verdict):
    a call let in while the breaker was closed, still running when it
    opened and cooled down, holds none, and must not free the slot the
    current test call holds.
    """

    test_round: int | None = None


# The values the inferroute_circuit_breaker_state gauge documents.
_GAUGE_VALUES = {CircuitBreakerState.CLOSED: 0, CircuitBreakerState.OPEN: 1, CircuitBreakerState.HALF_OPEN: 2}

_WINDOW_BUCKETS = 10  # the failure window is counted in this many slices, so its memory does not grow with traffic


class FailureWindow:
    """Calls and failures over the last `window_s` seconds, in fixed slices."""

    def __init__(self, window_s: float, clock: Callable[[], float]):
        self._slice_s = window_s / _WINDOW_BUCKETS
        self._clock = clock
        self._slices: deque[list[int]] = deque()  # [slice number, calls, failures], oldest first

    def add(self, failed: bool) -> None:
        number = int(self._clock() // self._slice_s)
        self._drop_old(number)
        if not self._slices or self._slices[-1][0] != number:
            self._slices.append([number, 0, 0])
        self._slices[-1][1] += 1
        self._slices[-1][2] += int(failed)

    def counts(self) -> tuple[int, int]:
        """(calls, failures) in the window."""
        self._drop_old(int(self._clock() // self._slice_s))
        return sum(s[1] for s in self._slices), sum(s[2] for s in self._slices)

    def clear(self) -> None:
        self._slices.clear()

    def _drop_old(self, number: int) -> None:
        while self._slices and self._slices[0][0] <= number - _WINDOW_BUCKETS:
            self._slices.popleft()


class CircuitBreaker:
    """Stops calls to a provider that keeps failing, and lets one test call through after a cooldown.

    Every half-open breaker reaches a verdict (RR-1). Only a test call's
    success or failure used to end half-open, so a test call that ended with
    neither (refused before sending, cancelled, stopped by the retry budget)
    kept the test slot for good: every later call to the provider was refused
    until the gateway restarted. Now such a call gives its slot back
    (record_no_verdict), and a slot held past `half_open_timeout_s` reopens
    the breaker for a new test after the cooldown.

    A passing health probe does not close it: the probe is a models-list
    call, which passes while chat calls fail or hang (overload), and closing
    on it would send every call to such a provider where the breaker lets
    one test call through.

    It opens on `failure_threshold` failures in a row, or on a failure rate:
    at least `failure_rate` of the calls in the last `window_s`, once there
    are `minimum_calls` of them. Only failures in a row used to count, so a
    provider failing every other call never opened (RR-2). Each time it opens
    again without having stayed closed for a whole window, it stays open
    twice as long, up to `max_cooldown_s`, so a provider that keeps failing
    is tested less and less often.
    """

    def __init__(
        self,
        provider_id: str,
        failure_threshold: int = None,
        cooldown_seconds: int = None,
        half_open_max_calls: int = None,
        half_open_timeout_s: float | None = None,
        clock: Callable[[], float] = _wall_clock,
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
        # False for a breaker whose name must not become a metric label (one per tenant).
        self._report_state = report_state

        self._window = FailureWindow(self._window_s, clock)
        self._trips = 0  # times opened since it last stayed closed for a whole window
        self._open_for = float(self._cooldown)  # this opening's cooldown
        self._closed_at = clock()
        self._failure_count = 0
        self._last_failure_time = 0.0
        self._half_open_calls = 0
        self._test_round = 0  # counts the half-open rounds, so a slot is handed back only to its own round
        # Test calls of rounds before this one are overtaken by a later
        # failure verdict (each opening sets it), so their success no longer closes.
        self._first_live_round = 1
        self._test_started_at = 0.0  # when the oldest test call still out took its slot
        self._set_state(CircuitBreakerState.CLOSED)

    def _set_state(self, state: CircuitBreakerState) -> None:
        # Every state change goes through here, so the gauge always shows the
        # state routing acts on (it used to be set once, to 0, at startup).
        self._state = state
        if self._report_state:
            circuit_breaker_state.labels(provider=self.provider_id).set(_GAUGE_VALUES[state])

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
    def state(self) -> CircuitBreakerState:
        if self._state == CircuitBreakerState.OPEN:
            if self._clock() - self._last_failure_time >= self._open_for:
                self._set_state(CircuitBreakerState.HALF_OPEN)
                self._half_open_calls = 0
                self._test_round += 1
                logger.info("Circuit breaker %s: OPEN → HALF_OPEN", self.provider_id)
        elif self._state == CircuitBreakerState.HALF_OPEN and self._test_overdue():
            # Its test call never reported (lost to a path that records
            # nothing): open again, and test anew after the cooldown.
            self._reopen()
            logger.warning("Circuit breaker %s: HALF_OPEN → OPEN (no verdict from its test call in %ss)",
                           self.provider_id, self._half_open_timeout)
        return self._state

    @property
    def seconds_until_test(self) -> float:
        """How long until this breaker may let a call through: a client's Retry-After when it refuses every one.

        Open: the rest of its cooldown. Half-open with its test call out: 1 s,
        since that call can close it at any moment. Otherwise 0.
        """
        state = self.state
        if state == CircuitBreakerState.OPEN:
            return max(0.0, self._open_for - (self._clock() - self._last_failure_time))
        if state == CircuitBreakerState.HALF_OPEN and self._half_open_calls >= self._half_open_max:
            return 1.0
        return 0.0

    def _test_overdue(self) -> bool:
        return self._half_open_calls > 0 and self._clock() - self._test_started_at >= self._half_open_timeout

    def _reopen(self) -> None:
        self._last_failure_time = self._clock()
        self._half_open_calls = 0
        self._set_state(CircuitBreakerState.OPEN)

    @property
    def state_value(self) -> int:
        return _GAUGE_VALUES[self.state]

    async def can_execute(self) -> bool:
        return await self.admit() is not None

    async def admit(self) -> Admission | None:
        """Let a call through (its Admission), or None while the breaker refuses calls."""
        s = self.state
        if s == CircuitBreakerState.CLOSED:
            return Admission()
        if s == CircuitBreakerState.HALF_OPEN:
            if self._half_open_calls < self._half_open_max:
                if self._half_open_calls == 0:
                    self._test_started_at = self._clock()
                self._half_open_calls += 1
                return Admission(test_round=self._test_round)
            return None
        return None

    async def record_no_verdict(self, admission: Admission) -> None:
        """An admitted call ended without showing whether the provider works: give back its test slot, if it holds one.

        It was refused before anything was sent, cancelled, or never made.
        The slot goes to the next call, which becomes the test. A call let in
        while the breaker was closed, or in an earlier half-open round, holds
        no slot of the current round, and hands nothing back: else every such
        call ending at once (a shutdown) would let one more test call out.
        """
        if (admission.test_round == self._test_round and self._state == CircuitBreakerState.HALF_OPEN
                and self._half_open_calls > 0):
            self._half_open_calls -= 1

    async def record_success(self, admission: Admission | None = None):
        """The provider answered the call `admission` let through.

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
        if self._state == CircuitBreakerState.CLOSED:
            self._window.add(failed=False)
        elif self._closes_on_success(admission):
            logger.info("Circuit breaker %s: %s → CLOSED (test call succeeded)",
                        self.provider_id, self._state.name)
            self._close()
        else:
            return
        self._failure_count = 0
        self._half_open_calls = 0

    def _closes_on_success(self, admission: Admission | None) -> bool:
        """Whether a success ends this opening: a test call's, from a round no verdict has overtaken."""
        if admission is None:
            return self._state == CircuitBreakerState.HALF_OPEN
        return admission.test_round is not None and admission.test_round >= self._first_live_round

    async def record_failure(self):
        self._failure_count += 1
        self._last_failure_time = self._clock()

        if self._state == CircuitBreakerState.HALF_OPEN:
            self._trip()
            logger.warning("Circuit breaker %s: HALF_OPEN → OPEN (probe failed; open for %.0fs)",
                           self.provider_id, self._open_for)
            return
        if self._state != CircuitBreakerState.CLOSED:
            return  # a call let in before it opened: the opening already counted
        self._window.add(failed=True)
        calls, failures = self._window.counts()
        if self._failure_count >= self._failure_threshold:
            self._trip()
            logger.warning("Circuit breaker %s: CLOSED → OPEN (%d consecutive failures; open for %.0fs)",
                           self.provider_id, self._failure_count, self._open_for)
        elif calls >= self._minimum_calls and failures >= self._failure_rate * calls:
            self._trip()
            logger.warning("Circuit breaker %s: CLOSED → OPEN (%d of the last %d calls failed; open for %.0fs)",
                           self.provider_id, failures, calls, self._open_for)

    def _trip(self) -> None:
        """Open, for twice as long as last time unless it stayed closed for a whole window since."""
        now = self._clock()
        if self._state == CircuitBreakerState.CLOSED and now - self._closed_at >= self._window_s:
            self._trips = 0
        self._trips += 1
        self._open_for = min(self._cooldown * 2 ** (self._trips - 1), self._max_cooldown)
        self._first_live_round = self._test_round + 1
        self._last_failure_time = now
        self._half_open_calls = 0
        self._set_state(CircuitBreakerState.OPEN)

    def _close(self) -> None:
        self._closed_at = self._clock()
        self._window.clear()  # what failed before the opening has been judged already
        self._set_state(CircuitBreakerState.CLOSED)

    def reset(self):
        self._failure_count = 0
        self._half_open_calls = 0
        self._trips = 0
        self._open_for = float(self._cooldown)
        self._close()
