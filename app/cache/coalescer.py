import asyncio
import logging
from collections.abc import Callable
from typing import Any

logger = logging.getLogger("inferroute")


class _NothingToShare(Exception):
    """The leader's call ended with nothing for its followers (cancelled, or refused for a reason of its own):
    each makes its own."""


class RequestCoalescer:

    def __init__(self):
        self._in_flight: dict[str, asyncio.Future] = {}

    async def coalesce(self, key: str, factory) -> Any:
        result, _ = await self.join(key, factory)
        return result

    async def join(self, key: str, factory, then=None, *,
                   leaders_own: Callable[[Exception], bool] | None = None) -> tuple[Any, bool]:
        """Run factory once per key; returns (result, True) to the caller that ran it.

        Followers that arrive while it is in flight share its result and get
        False: they were not billed. (Comparing in_flight_count before and
        after, as the pipeline did, mislabelled a billed leader as coalesced
        whenever another key finished during its call.)

        `then(result)` is the leader's work on the result after the
        followers have it (a cache write), while the key is still in flight,
        so a call arriving meanwhile shares the result too. A cancel landing
        in it cannot take the result from the followers, who would each have
        called the provider again (SK-P2-3).

        `leaders_own(error)`: whether the leader failed for a reason that is
        its own (its key's budget) and says nothing about the followers'
        calls. They then call again, as when it is cancelled.
        """
        while key in self._in_flight:
            logger.debug("Coalescing request for key=%s", key)
            shared = self._in_flight[key]
            # Waited for, not awaited: a follower that leaves does not cancel the result the others wait for.
            # Not asyncio.shield: from Python 3.14 it logs the failure of a call whose follower had left as an
            # unhandled error, one per follower.
            await asyncio.wait({shared})
            try:
                return shared.result(), False
            except _NothingToShare:
                # The first follower to wake runs the call as the new leader;
                # the others follow it (RR-11: they used to wait forever).
                logger.debug("The leader for key=%s has no answer to share; calling again", key)

        future = asyncio.get_running_loop().create_future()
        self._in_flight[key] = future

        try:
            result = await self._lead(future, factory, leaders_own)
            if then is not None:
                await then(result)
            return result, True
        finally:
            self._in_flight.pop(key, None)

    @staticmethod
    async def _lead(future: asyncio.Future, factory, leaders_own: Callable[[Exception], bool] | None) -> Any:
        """factory's result, also handed to the followers waiting on `future`; or its error, to them too."""
        try:
            result = await factory()
        except Exception as e:
            future.set_exception(_NothingToShare() if leaders_own is not None and leaders_own(e) else e)
            # Mark the exception retrieved, so a leader failing with no
            # followers does not log "Future exception was never retrieved".
            future.exception()
            raise
        except BaseException:
            # Cancelled: not an answer, and not the followers' cancel either.
            future.set_exception(_NothingToShare())
            future.exception()
            raise
        future.set_result(result)
        return result

    @property
    def in_flight_count(self) -> int:
        return len(self._in_flight)
