"""Closing the books of calls Redis did not answer for, once it answers again (MONEY-N2).

A reserve whose reply is late is refused with a 503, and Redis may have taken
the hold all the same: three refused $15 calls used to leave $45 spent on a
$50 cap once their holds expired. A settle that Redis did not answer leaves
the whole hold in place of the call's cost. Either way the gateway knows what
the ledger should say, and only has to say it later.

LateCloses keeps each such close and tries it, one at a time, until Redis
answers. Each close must be safe to run twice, since a reply can be lost
again: the ledger's and the quota's scripts act only on a hold that is still
there. The queue is this process's: a process that dies first leaves its
holds to expire, charged in full (python -m app.admin ledger reset corrects
that).
"""
import asyncio
import logging
import time
from collections import deque
from collections.abc import Awaitable, Callable

from app.core.redis_store import retry_after_s
from app.observability.logs import start_outside_request

logger = logging.getLogger("inferroute")

Close = Callable[[], Awaitable[object]]

# More calls than one process has in flight, many times over. Past it the oldest is let go: its hold expires.
_MOST_WAITING = 10_000
# Redis has just failed to answer: asked again at once, it would most likely fail again.
_FIRST_WAIT_S = 1.0


class LateCloses:
    """Closes waiting for Redis, each run until it succeeds or is older than `keep_s`."""

    def __init__(self, what: str, *, keep_s: float, let_go: str = "charged in full when it expires",
                 sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
                 clock: Callable[[], float] = time.monotonic):
        self._what = what  # "budget hold" or "quota hold", for the log
        self._let_go = let_go  # what becomes of one that is never closed, for the log
        self._keep_s = keep_s
        self._sleep = sleep
        self._clock = clock
        self._waiting: deque[tuple[float, Close]] = deque()  # (when it was added, the close)
        self._worker: asyncio.Task | None = None

    def __len__(self) -> int:
        return len(self._waiting)

    def add(self, close: Close) -> None:
        """Run `close` in the background until it succeeds. Never waits, never raises."""
        if len(self._waiting) >= _MOST_WAITING:
            self._waiting.popleft()
            logger.error("More than %d %ss wait to be closed: the oldest is let go, %s",
                         _MOST_WAITING, self._what, self._let_go)
        self._waiting.append((self._clock(), close))
        if self._worker is None or self._worker.done():
            self._worker = start_outside_request(self._run())

    async def _run(self) -> None:
        await self._sleep(_FIRST_WAIT_S)
        while self._waiting:
            wait_s = await self._try_first()
            if wait_s:
                await self._sleep(wait_s)

    async def _try_first(self) -> int:
        """Try the oldest close; the seconds to wait before the next try (0 when this one is done with).

        One that fails goes to the back, so a close Redis refuses cannot keep the others waiting.
        """
        added_at, close = self._waiting.popleft()
        try:
            await close()
        except asyncio.CancelledError:
            self._waiting.appendleft((added_at, close))  # stop() tries it once more
            raise
        except Exception as e:
            if self._clock() - added_at < self._keep_s:
                self._waiting.append((added_at, close))
            else:
                logger.error("A %s could not be closed for %.0f s and is let go, %s (%s: %s)",
                             self._what, self._keep_s, self._let_go, type(e).__name__, e)
            return retry_after_s(e)
        return 0

    async def stop(self) -> None:
        """At shutdown, before Redis closes: one last try of each close, then the rest are left to expire."""
        if self._worker is not None:
            self._worker.cancel()
            await asyncio.gather(self._worker, return_exceptions=True)
        while self._waiting:
            if await self._try_first():  # Redis still does not answer: it will not for the others either
                break
        if self._waiting:
            logger.error("Stopping with %d %ss not closed: each is %s",
                         len(self._waiting), self._what, self._let_go)
            self._waiting.clear()
