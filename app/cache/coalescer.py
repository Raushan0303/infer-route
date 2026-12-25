import asyncio
import logging

logger = logging.getLogger("inferroute")


class RequestCoalescer:

    def __init__(self):
        self._in_flight: dict[str, asyncio.Future] = {}

    async def coalesce(self, key: str, factory) -> any:
        result, _ = await self.join(key, factory)
        return result

    async def join(self, key: str, factory) -> tuple[any, bool]:
        """Run factory once per key; returns (result, True) to the caller that ran it.

        Followers that arrive while it is in flight share its result and get
        False: they were not billed. (Comparing in_flight_count before and
        after, as the pipeline did, mislabelled a billed leader as coalesced
        whenever another key finished during its call.)
        """
        if key in self._in_flight:
            logger.debug("Coalescing request for key=%s", key)
            return await asyncio.shield(self._in_flight[key]), False

        future = asyncio.get_running_loop().create_future()
        self._in_flight[key] = future

        try:
            result = await factory()
            future.set_result(result)
            return result, True
        except Exception as e:
            future.set_exception(e)
            # Mark the exception retrieved, so a leader failing with no
            # followers does not log "Future exception was never retrieved".
            future.exception()
            raise
        finally:
            self._in_flight.pop(key, None)

    @property
    def in_flight_count(self) -> int:
        return len(self._in_flight)
