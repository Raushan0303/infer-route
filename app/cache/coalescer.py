import asyncio
import logging
from typing import Any

logger = logging.getLogger("inferroute")


class _LeaderCancelled(Exception):
    """The call the followers waited on was cancelled before it answered: each follower makes its own."""


class RequestCoalescer:

    def __init__(self):
        self._in_flight: dict[str, asyncio.Future] = {}

    async def coalesce(self, key: str, factory) -> Any:
        result, _ = await self.join(key, factory)
        return result

    async def join(self, key: str, factory, then=None) -> tuple[Any, bool]:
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
        """
        while key in self._in_flight:
            logger.debug("Coalescing request for key=%s", key)
            try:
                return await asyncio.shield(self._in_flight[key]), False
            except _LeaderCancelled:
                # The first follower to wake runs the call as the new leader;
                # the others follow it (RR-11: they used to wait forever).
                logger.debug("The leader for key=%s was cancelled; calling again", key)

        future = asyncio.get_running_loop().create_future()
        self._in_flight[key] = future

        try:
            result = await self._lead(future, factory)
            if then is not None:
                await then(result)
            return result, True
        finally:
            self._in_flight.pop(key, None)

    @staticmethod
    async def _lead(future: asyncio.Future, factory) -> Any:
        """factory's result, also handed to the followers waiting on `future`; or its error, to them too."""
        try:
            result = await factory()
        except Exception as e:
            future.set_exception(e)
            # Mark the exception retrieved, so a leader failing with no
            # followers does not log "Future exception was never retrieved".
            future.exception()
            raise
        except BaseException:
            # Cancelled: not an answer, and not the followers' cancel either.
            future.set_exception(_LeaderCancelled())
            future.exception()
            raise
        future.set_result(result)
        return result

    @property
    def in_flight_count(self) -> int:
        return len(self._in_flight)
