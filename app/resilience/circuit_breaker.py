import time
import logging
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
    """

    def __init__(
        self,
        provider_id: str,
        failure_threshold: int = None,
        cooldown_seconds: int = None,
        half_open_max_calls: int = None,
        half_open_timeout_s: float | None = None,
        clock: Callable[[], float] = _wall_clock,
    ):
        self.provider_id = provider_id
        self._failure_threshold = failure_threshold or settings.circuit_breaker_failure_threshold
        self._cooldown = cooldown_seconds or settings.circuit_breaker_cooldown_seconds
        self._half_open_max = half_open_max_calls or settings.circuit_breaker_half_open_max_calls
        self._half_open_timeout = half_open_timeout_s or settings.circuit_breaker_half_open_timeout_s
        self._clock = clock

        self._failure_count = 0
        self._last_failure_time = 0.0
        self._half_open_calls = 0
        self._test_round = 0  # counts the half-open rounds, so a slot is handed back only to its own round
        self._test_started_at = 0.0  # when the oldest test call still out took its slot
        self._set_state(CircuitBreakerState.CLOSED)

    def _set_state(self, state: CircuitBreakerState) -> None:
        # Every state change goes through here, so the gauge always shows the
        # state routing acts on (it used to be set once, to 0, at startup).
        self._state = state
        circuit_breaker_state.labels(provider=self.provider_id).set(_GAUGE_VALUES[state])

    @property
    def state(self) -> CircuitBreakerState:
        if self._state == CircuitBreakerState.OPEN:
            if self._clock() - self._last_failure_time >= self._cooldown:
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

    async def record_success(self):
        if self._state == CircuitBreakerState.HALF_OPEN:
            logger.info("Circuit breaker %s: HALF_OPEN → CLOSED (probe succeeded)", self.provider_id)
        self._failure_count = 0
        self._half_open_calls = 0
        if self._state != CircuitBreakerState.CLOSED:
            self._set_state(CircuitBreakerState.CLOSED)

    async def record_failure(self):
        self._failure_count += 1
        self._last_failure_time = self._clock()

        if self._state == CircuitBreakerState.HALF_OPEN:
            self._reopen()
            logger.warning("Circuit breaker %s: HALF_OPEN → OPEN (probe failed)", self.provider_id)
        elif self._failure_count >= self._failure_threshold:
            self._set_state(CircuitBreakerState.OPEN)
            logger.warning(
                "Circuit breaker %s: CLOSED → OPEN (%d consecutive failures)",
                self.provider_id, self._failure_count,
            )

    def reset(self):
        self._failure_count = 0
        self._half_open_calls = 0
        self._set_state(CircuitBreakerState.CLOSED)
