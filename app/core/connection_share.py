"""Who may hold the Postgres pool's connections, so that no tenant takes them all (SEC-S1).

One small pool serves everything, and each reader and writer used to take a
connection straight from it. Three times a review found one that a tenant can
run as often as it likes: the rebuild of its counters (SK-MONEY-15), its usage
reads (SEC-R2), and then its RAG upserts, which took every connection, so that
other tenants' documents were not stored. So the rule is now in one place, for
whatever is added next:

- What a tenant's request asks of Postgres goes through tenant_connection().
  A tenant has TENANT_READS short jobs at a time and one write of many rows,
  and all tenants together have half the pool, a fifth of it for such writes.
  The others wait in order, and since no tenant has more than its few in that
  line, a tenant that asks once is served after a few jobs, however many
  another has sent.
- Other work that may run long (a usage read, the sum a counter is rebuilt
  from) has a share of its own, and takes its connections with
  shared_connection().
- Both leave KEPT_FREE connections alone, which only what every call needs may
  take: key lookups, usage rows and the readiness check, from the pool itself.

tests/core/test_connection_share.py holds the list of who takes a connection
from the pool itself, and why: a new one fails there until somebody has decided.
"""
import asyncio
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any
from weakref import WeakKeyDictionary, WeakValueDictionary

from app.core.config import settings
from app.core.database import POOL_ACQUIRE_TIMEOUT_S

KEPT_FREE = 2
TENANT_READS = 2
EVERY_TENANT = "*"  # whose turn the operator's reads of every tenant take
# How long a write of many rows waits for its place among all tenants': it holds nothing while it waits, and the
# documents' embeddings are paid for by then. Its request's deadline (app/gateway/write_deadline.py) bounds it too.
WRITE_PLACE_WAIT_S = 30.0


class PoolBusy(Exception):
    """Postgres may be well, but no connection came free in time: a later try can succeed."""


class NoPlace(Exception):
    """The place waited for did not come free in time."""


@asynccontextmanager
async def held(place: asyncio.Semaphore, within_s: float | None) -> AsyncIterator[None]:
    """`place`, taken within `within_s` (None: however long it takes), or NoPlace."""
    try:
        await asyncio.wait_for(place.acquire(), within_s)
    except TimeoutError:
        raise NoPlace from None
    try:
        yield
    finally:
        place.release()


class _Places:
    """The places of one pool of `size` connections, on one event loop."""

    def __init__(self, size: int):
        self.loop = asyncio.get_running_loop()  # a semaphore belongs to one; the app has one, each test its own
        self.at_once = max(1, size - KEPT_FREE)
        self.shared = asyncio.Semaphore(self.at_once)
        self.connected = 0  # of those places, the ones whose holder has got its connection
        self.tenants = asyncio.Semaphore(max(1, size // 2))
        self.writes = asyncio.Semaphore(max(1, size // 5))
        # (tenant, whether for writes) -> its turn; gone once nothing of the tenant holds or awaits it
        self.turns: WeakValueDictionary[tuple[str, bool], asyncio.Semaphore] = WeakValueDictionary()

    def turn_of(self, tenant_id: str, many_rows: bool) -> asyncio.Semaphore:
        return self.turns.setdefault((tenant_id, many_rows), asyncio.Semaphore(1 if many_rows else TENANT_READS))


_places: WeakKeyDictionary[Any, _Places] = WeakKeyDictionary()  # by Database: each has a pool of its own


def _places_of(database: Any, pool: Any) -> _Places:
    places = _places.get(database)
    if places is None or places.loop is not asyncio.get_running_loop():
        size = pool.get_max_size() if hasattr(pool, "get_max_size") else settings.postgres_pool_max_size
        places = _places[database] = _Places(size)
    return places


def _all_in_use(pool: Any) -> bool:
    """Whether every connection the pool may open is open and in use, so that waiting for one says nothing of Postgres."""
    return hasattr(pool, "get_idle_size") and pool.get_idle_size() == 0 and pool.get_size() >= pool.get_max_size()


def none_free(database: Any) -> bool:
    """Whether whoever waits for a shared_connection() now waits for others' work to end, which says nothing of Postgres."""
    places = _places.get(database)
    pool = database._pool  # as it is: get_pool() would connect, and wait for that
    return (places is not None and places.connected >= places.at_once) or (pool is not None and _all_in_use(pool))


@asynccontextmanager
async def shared_connection(database: Any, *, within_s: float | None = POOL_ACQUIRE_TIMEOUT_S) -> AsyncIterator[Any]:
    """A connection of the pool, never one of the last KEPT_FREE. PoolBusy when none came free within `within_s`.

    A TimeoutError is Postgres's own: a new connection to it could not be opened in that time.
    """
    pool = await database.get_pool()  # under no limit of ours: a connect cut off part way keeps everyone out for 30 s
    try:
        async with AsyncExitStack() as stack:
            places = _places_of(database, pool)
            await stack.enter_async_context(held(places.shared, within_s))
            try:
                conn = await stack.enter_async_context(pool.acquire(timeout=within_s))
            except TimeoutError:
                if _all_in_use(pool):
                    raise NoPlace from None
                raise
            places.connected += 1
            try:
                yield conn
            finally:
                places.connected -= 1
    except NoPlace:
        raise PoolBusy("every Postgres connection is in use") from None


@asynccontextmanager
async def tenant_connection(database: Any, tenant_id: str, *, many_rows: bool = False) -> AsyncIterator[Any]:
    """A connection for work `tenant_id` asked for, in its turn. `many_rows`: a write that may take seconds.

    PoolBusy when none came free in time: 5 s, or for a write of many rows as
    long as the tenant's own earlier ones take, and then WRITE_PLACE_WAIT_S.
    """
    pool = await database.get_pool()
    places = _places_of(database, pool)
    turn = places.turn_of(tenant_id, many_rows)
    wait_s = WRITE_PLACE_WAIT_S if many_rows else POOL_ACQUIRE_TIMEOUT_S
    async with AsyncExitStack() as stack:
        try:
            await stack.enter_async_context(held(turn, None if many_rows else wait_s))
            if many_rows:
                await stack.enter_async_context(held(places.writes, wait_s))
            await stack.enter_async_context(held(places.tenants, wait_s))
        except NoPlace:
            raise PoolBusy("tenants' reads and writes have every Postgres connection they may take") from None
        yield await stack.enter_async_context(shared_connection(database))
