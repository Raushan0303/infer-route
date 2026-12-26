"""A clock that moves only when a test moves it (Q-13).

Code that reads the time through a `clock=` parameter (a breaker's cooldown, a quota's period, a
cache's expiry) is tested by passing a FakeClock and calling advance(), not by sleeping: the test
takes no time, and it cannot pass or fail by how busy the machine is.

    clock = FakeClock()
    breaker = CircuitBreaker("p", failure_threshold=3, cooldown_seconds=1, clock=clock)
    clock.advance(1.1)
"""


class FakeClock:
    """Seconds, as time.time() or time.monotonic() give them; the same value until advance()."""

    def __init__(self, start: float = 1_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        assert seconds >= 0, "time does not go back"
        self.now += seconds
