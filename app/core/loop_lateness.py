"""How long the event loop has kept everybody waiting lately (PERF-N1).

A timeout says "no answer came in time", but on a loop that was busy the
answer may have come and not been read: the timer is only looked at when the
loop gets round to it, and so is the socket. What was slow is then this
process, not the server it asked. LoopLateness tells the two apart: a timer
that should fire every TICK_S notes each stretch in which it could not.

It watches only while somebody waits for Redis. observe_delay() measures for
as long as the process runs, for the operator (RUN-R1).
"""
import asyncio
import time
from collections import deque
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

TICK_S = 0.05
_NOISE_S = 0.005  # a timer is a little late on an idle loop too
_REMEMBERED_S = 60.0
_STOPS_AFTER_S = 5.0  # nobody has asked for this long: an idle process wakes up for nothing
FORGIVEN_S = 3.0  # of the loop's lateness in one wait: with no end to it, a request waited as long as an overload lasts
DELAY_EVERY_S = 0.5  # often enough for a rate over a minute, and nothing to an idle process
A_CALLS_TURNS = 50  # about how often a call that is not streamed goes through the loop


class LoopLateness:
    """Watches the running loop from watch() on, until nobody has called it for a few seconds."""

    def __init__(self) -> None:
        self._late: deque[tuple[float, float]] = deque()  # stretches in which the loop ran nothing on time
        self._loop: asyncio.AbstractEventLoop | None = None
        self._due: float | None = None  # when the next tick should come; None: not watching
        self._watched_at = 0.0

    def watch(self) -> None:
        """Call before the wait that late_since() is to be asked about."""
        self._watched_at = time.monotonic()
        loop = asyncio.get_running_loop()
        if self._due is None or self._loop is not loop:
            self._loop = loop
            self._schedule(self._watched_at)

    def late_since(self, began: float) -> float:
        """Of the seconds since `began` (time.monotonic()), how many the loop was late."""
        now = time.monotonic()
        late = sum(max(0.0, end - max(start, began)) for start, end in self._late)
        if self._due is not None:  # the tick may be due now, and run after whoever asks
            late += max(0.0, now - max(self._due, began))
        return late

    @asynccontextmanager
    async def timeout(self, seconds: float) -> AsyncIterator[None]:
        """asyncio.timeout(seconds), and on top the time the loop was late meanwhile, up to FORGIVEN_S of it.

        asyncio's own ends a wait whose answer has come, or was never asked for, because the loop had no time.
        """
        loop, began = asyncio.get_running_loop(), time.monotonic()
        timer: asyncio.TimerHandle

        def look() -> None:
            nonlocal timer
            left = began + seconds + min(self.late_since(began), FORGIVEN_S) - time.monotonic()
            if left > 0.001:
                timer = loop.call_later(left, look)
            else:
                limit.reschedule(loop.time())

        self.watch()
        async with asyncio.timeout(None) as limit:
            timer = loop.call_later(seconds, look)
            try:
                yield
            finally:
                timer.cancel()

    def _schedule(self, now: float) -> None:
        assert self._loop is not None
        self._due = now + TICK_S
        self._loop.call_later(TICK_S, self._tick, self._loop, self._due)

    def _tick(self, loop: asyncio.AbstractEventLoop, due: float) -> None:
        if loop is not self._loop or due != self._due:
            return  # a timer of a loop watched before this one
        now = time.monotonic()
        if now - due > _NOISE_S:
            self._late.append((due, now))
        while self._late and self._late[0][1] < now - _REMEMBERED_S:
            self._late.popleft()
        if now - self._watched_at > _STOPS_AFTER_S:
            self._due = None
        else:
            self._schedule(now)


async def observe_delay(observe: Callable[[float], None]) -> None:
    """Tell `observe` every DELAY_EVERY_S how many seconds A_CALLS_TURNS turns of the loop took, until cancelled.

    A timer's lateness alone says little: it is one turn, and on a process far
    past its CPU a turn takes 20 to 50 ms. But a call waits a turn at each of
    its steps, one after another, so the same process adds seconds to it.
    """
    now = asyncio.get_running_loop().time
    while True:
        due = now() + DELAY_EVERY_S
        await asyncio.sleep(DELAY_EVERY_S)
        for _ in range(A_CALLS_TURNS):
            await asyncio.sleep(0)
        observe(max(0.0, now() - due))
