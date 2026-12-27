"""One provider's connections in several small httpx clients behind one transport (PERF-N1).

httpcore 1.0.9, under httpx, goes over its whole pool each time a request
enters or leaves it, and for each idle connection it finds it goes over the
pool again (_assign_requests_to_connections). With 400 calls in flight that
was half of the process's CPU: at about 100 calls a second the event loop
fell behind, and every tenant with it. The work grows with the square of the
pool, so the pool is split: a shard's calls look only at their own shard.

The limit is kept here and not by the shards. A call takes one of
`max_connections` places first, waiting for one as long as the pool's own
timeout allows, and then the first shard with room: there always is one, so a
call is refused only when every place is taken. The shards have no limit of
their own, because httpcore can lose a place: a connection made for a request
that was cancelled just then is counted for ever. Lost from 512 places that
did no harm; from a shard's 32 it would refuse calls while others had room.

The first shard with room, not the emptiest: few calls then share few
connections, and find one that is already open.

app/adapters/anthropic.py needs none of this. Its SDK is on httpx2, whose pool
goes over its connections once (httpcore2 2.18).
"""
import asyncio
import time
from collections.abc import AsyncIterator, Callable

import httpx

from app.adapters.exchange import observe_answer_bytes, transports_of

# At 32 a call's share of the pool work is lost in the rest of what a call costs, and the default 512
# connections are at most 16 shards to look through.
SHARD_CONNECTIONS = 32


class _Shard:
    """One of the clients, and how many calls are on it."""

    def __init__(self, client: httpx.AsyncClient) -> None:
        self.client = client
        self.calls = 0
        self.unused_since: float | None = None  # None: in use, or its connections are closed already


class _HeldStream(httpx.AsyncByteStream):
    """An answer's body, which gives the call's place back when it is closed, read to its end or not."""

    def __init__(self, stream: httpx.AsyncByteStream, give_back: Callable[[], None]) -> None:
        self._stream = stream
        self._give_back = give_back
        self._closed = False

    async def __aiter__(self) -> AsyncIterator[bytes]:
        try:
            async for part in self._stream:
                yield part
        except BaseException:  # httpcore has given the connection up by now: so must we
            await self.aclose()
            raise

    async def aclose(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            await self._stream.aclose()
        finally:
            self._give_back()


class SplitTransport(httpx.AsyncBaseTransport):
    """At most `max_connections` calls at once, over clients of SHARD_CONNECTIONS each.

    A whole client per shard, not a bare transport: httpx works out the
    environment's proxies (HTTPS_PROXY, NO_PROXY) only for a client it makes
    the transports of. Shards are made as calls need them.
    """

    def __init__(self, max_connections: int, *, clock: Callable[[], float] = time.monotonic) -> None:
        self.max_connections = max_connections
        self._places = asyncio.Semaphore(max_connections)
        self._limits = httpx.Limits(max_connections=None)  # see the module's docstring
        self._ssl_context = httpx.create_ssl_context()  # shared: reading the root certificates takes 3 ms
        self._shards: list[_Shard] = []
        self._clock = clock

    @property
    def calls(self) -> int:
        """Calls that hold a place now."""
        return sum(shard.calls for shard in self._shards)

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        await self._take_place(request)
        shard = self._shard_with_room()  # no await since the place was taken: nobody else can have it
        shard.calls += 1
        shard.unused_since = None
        try:
            await self._close_unused_shards()
            transport = shard.client._transport_for_url(request.url)
            response = await transport.handle_async_request(request)
        except BaseException:
            self._leave(shard)
            raise
        assert isinstance(response.stream, httpx.AsyncByteStream)
        response.stream = _HeldStream(response.stream, lambda: self._leave(shard))
        return response

    async def aclose(self) -> None:
        for shard in self._shards:
            await shard.client.aclose()

    async def _take_place(self, request: httpx.Request) -> None:
        """One of the places, first come first served; httpx.PoolTimeout when none came free in time."""
        if not self._places.locked():
            await self._places.acquire()
            return
        try:
            async with asyncio.timeout(request.extensions.get("timeout", {}).get("pool")):
                await self._places.acquire()
        except TimeoutError:
            raise httpx.PoolTimeout("no connection came free in time", request=request) from None

    def _shard_with_room(self) -> _Shard:
        for shard in self._shards:
            if shard.calls < SHARD_CONNECTIONS:
                return shard
        self._shards.append(_Shard(observe_answer_bytes(
            httpx.AsyncClient(limits=self._limits, verify=self._ssl_context))))
        return self._shards[-1]

    def _leave(self, shard: _Shard) -> None:
        shard.calls -= 1
        if shard.calls == 0:
            shard.unused_since = self._clock()
        self._places.release()

    async def _close_unused_shards(self) -> None:
        """Close the connections of shards nobody has called for longer than a connection is kept.

        httpcore closes an expired connection when the next request comes to
        its pool. After a burst none comes to the last shards, and they would
        hold hundreds of dead sockets.
        """
        keep_s = self._limits.keepalive_expiry
        for shard in self._shards:
            if keep_s is None or shard.unused_since is None or self._clock() - shard.unused_since <= keep_s:
                continue
            shard.unused_since = None
            for transport in transports_of(shard.client):
                if transport is not None:
                    await transport.aclose()  # its connections; the transport opens new ones when called again
