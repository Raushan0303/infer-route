"""What each tenant has stored in the shared Postgres, and the limits on it (SEC-T1).

One disk holds every tenant's documents and feedback, the keys and the bill.
Nothing kept a tenant from filling it: 43 upserts of small texts with 28 KB of
metadata each grew rag_documents by 387 MiB in 11 s, for $0.0003. So each
store a tenant writes to has a row for the tenant in tenant_storage with what
it holds, and two limits, both from the one number a plan sets:

- What it holds, in bytes: `limit`.
- What it writes, `limit` an hour, all of it at once if it likes. A row that
  is replaced or deleted keeps its room on the disk until autovacuum has been
  there, a minute or two later. 600 documents replaced again and again held 17 MiB
  and took 1.4 GiB in 80 s. So does a row whose write was rolled back, and
  nothing else tells of it: upserts that Postgres refused at their last document
  took 1.7 GiB in 60 s, under a limit of 20 MiB, and no count moved (SEC-R5-1).

So a write is counted twice (counted()). What it is about to write is taken off
the hour's allowance in a transaction of its own, before the first row goes
out: whatever ends the write then (Postgres's refusal, the request's deadline,
a lost connection, this process's death), it has been counted. What it holds is
counted in the write's own transaction, and comes and goes with the rows. What
never went out is given back.

A tenant's writes to a store wait for each other in every gateway process, and
each sees what the one before it left. The row is locked for the write's own
transaction too: the deletion of the tenant waits for that one.

The row also keeps when the tenant last deleted something, by namespace
(note_deletion): an instance may have a document that Postgres never took, and
so finds no missing row to tell it that the document is deleted.

A tenant's row is made, and its bytes counted from the table itself, at its
first write; no migration has to count a large table. They are counted again
at the first write after RECOUNT_AFTER: rows come and go that no count hears
of (the release before this one during a deploy, an operator's DELETE).
"""
import asyncio
import json
import logging
import math
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Iterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from typing import Any

from app.core.connection_share import PoolBusy, tenant_connection
from app.core.database import LockNotAvailableError
from app.observability.logs import start_outside_request

logger = logging.getLogger("inferroute")

RECOUNT_AFTER = "1 day"
# How long a write waits for the tenant's others, in this process and the rest. Less than a statement may take (30 s):
# that would read as Postgres failing, and leave the documents in this process's memory only.
LOCK_WAIT = "20s"
WRITTEN_PER_S = 1 / 3600  # of the limit
# When what a failed write did not send is given back, in seconds from one try to the next: Postgres may be away.
# After the last try the hour makes it good.
GIVE_BACK_AFTER_S = (0, 1, 5, 30, 120, 600)

_OPEN = "INSERT INTO tenant_storage (tenant_id, store) VALUES ($1, $2) ON CONFLICT DO NOTHING"
_READ = f"""SELECT bytes, counted_at > clock_timestamp() - interval '{RECOUNT_AFTER}' AS counted_lately, written,
    EXTRACT(EPOCH FROM clock_timestamp() - written_at)::float8 AS written_s_ago
    FROM tenant_storage WHERE tenant_id = $1 AND store = $2"""
_COUNTED = "UPDATE tenant_storage SET bytes = $3, counted_at = clock_timestamp() WHERE tenant_id = $1 AND store = $2"
_ADD = """UPDATE tenant_storage SET bytes = GREATEST(bytes + $3, 0), written = $4, written_at = clock_timestamp()
    WHERE tenant_id = $1 AND store = $2"""
_DELETIONS = """SELECT deletions, EXTRACT(EPOCH FROM clock_timestamp())::float8 AS now FROM tenant_storage
    WHERE tenant_id = $1 AND store = $2"""
# Held to the end of the session, over both transactions of a write: the pool lets go of it with the connection (asyncpg's
# reset). Beside the other advisory locks' 7349001 to 7349004.
_TURN = "SELECT pg_advisory_lock(7349005, hashtext($1 || ' ' || $2))"
# As of written_at, as `written` is. No row is made: the tenant may be deleted by now.
_GIVE_BACK = "UPDATE tenant_storage SET written = GREATEST(written - $3, 0) WHERE tenant_id = $1 AND store = $2"
_NOTE_DELETION = "UPDATE tenant_storage SET deletions = $3::jsonb WHERE tenant_id = $1 AND store = $2"
# A tenant makes up as many namespaces as it likes: past this many, the oldest deletion counts for all of them.
_DELETIONS_KEPT = 20
_ANY_NAMESPACE = ""  # no namespace has this name (check_namespace)


@dataclass(frozen=True)
class Store:
    name: str
    what: str  # what it holds, in the error a caller reads
    how_to_make_room: str  # and what the caller can do about it, there too
    count_sql: str  # the bytes of tenant $1's rows


class StorageFull(Exception):
    """The write would take the tenant past what it may store. Nothing was written."""

    def __init__(self, store: Store, limit: int, used: int, needed: int):
        super().__init__(f"This tenant's {store.what} would pass its storage limit: it may hold {limit} bytes, holds "
                         f"{used}, and this request adds {needed}")
        self.store, self.limit, self.used, self.needed = store, limit, used, needed


class WrittenTooMuch(Exception):
    """The tenant has written as much as it may for now. Nothing was written, and a retry after `retry_after_s` can be."""

    def __init__(self, store: Store, limit: int, retry_after_s: int):
        super().__init__(f"This tenant has written too much to its {store.what} lately: it may write {limit} bytes an "
                         "hour, with what it replaces and what writes that failed had sent")
        self.store, self.limit, self.retry_after_s = store, limit, retry_after_s


class DataRefused(Exception):
    """Postgres refused the values themselves (SQLSTATE class 22): it would again. Nothing was stored."""

    def __init__(self, sqlstate: str):
        super().__init__(f"Postgres cannot store the text of this request (SQLSTATE {sqlstate})")
        self.sqlstate = sqlstate


@dataclass(frozen=True)
class Held:
    """What a tenant holds in a store, and what it has written lately, less what an hour's allowance has made good."""

    store: Store
    limit: int
    bytes: int
    written: float

    def refuse(self, change: int, written: int) -> None:
        """Raise when a write of `written` bytes, which changes what is held by `change`, may not be made.

        One that adds nothing is never StorageFull: a tenant past a limit
        that came later, or was lowered, can still correct what it has.
        """
        if change > 0 and self.bytes + change > self.limit:
            raise StorageFull(self.store, self.limit, self.bytes, change)
        too_much = self.written + written - self.limit
        if self.written > 0 and too_much > 0:
            raise WrittenTooMuch(self.store, self.limit, math.ceil(min(too_much, self.written)
                                                                   / (self.limit * WRITTEN_PER_S)))


def _held(row: Any, store: Store, limit: int, counted: int) -> Held:
    if row is None:
        return Held(store, limit, counted, 0.0)
    made_good = max(row["written_s_ago"] or 0.0, 0.0) * limit * WRITTEN_PER_S
    return Held(store, limit, counted, max(row["written"] - made_good, 0.0))


async def read(conn: Any, tenant_id: str, store: Store, limit: int, *, before_a_write: bool = False) -> Held:
    """What the tenant holds now, for a look that locks nothing: hold() decides.

    `before_a_write`: a count that is due (none yet, or RECOUNT_AFTER) is made
    here and kept, as hold() does. A look that went by the old one refused a
    full tenant whose rows an operator had deleted, so no write came that
    counts again.
    """
    row = await conn.fetchrow(_READ, tenant_id, store.name)
    if before_a_write and row is not None and (row["bytes"] is None or not row["counted_lately"]):
        async with conn.transaction():
            return await hold(conn, tenant_id, store, limit)
    counted = row["bytes"] if row is not None else None
    if counted is None:
        counted = int(await conn.fetchval(store.count_sql, tenant_id))
    return _held(row, store, limit, counted)


@contextmanager
def _busy_past_the_wait() -> Iterator[None]:
    try:
        yield
    except LockNotAvailableError:
        raise PoolBusy("the tenant's other writes hold its count") from None


async def hold(conn: Any, tenant_id: str, store: Store, limit: int) -> Held:
    """The tenant's row, locked until the transaction ends, and what it says. PoolBusy after LOCK_WAIT."""
    await conn.execute(f"SET LOCAL lock_timeout = '{LOCK_WAIT}'")
    return await _locked(conn, tenant_id, store, limit)


async def _locked(conn: Any, tenant_id: str, store: Store, limit: int) -> Held:
    with _busy_past_the_wait():
        row = await conn.fetchrow(_READ + " FOR UPDATE", tenant_id, store.name)
        if row is None:
            await conn.execute(_OPEN, tenant_id, store.name)
            row = await conn.fetchrow(_READ + " FOR UPDATE", tenant_id, store.name)
    counted = row["bytes"]
    if counted is None or not row["counted_lately"]:
        counted = int(await conn.fetchval(store.count_sql, tenant_id))
        await conn.execute(_COUNTED, tenant_id, store.name, counted)
    return _held(row, store, limit, counted)


async def add(conn: Any, tenant_id: str, held: Held, change: int, written: int = 0) -> None:
    """Count a write made in this transaction, under hold()'s lock."""
    await conn.execute(_ADD, tenant_id, held.store.name, change, max(math.ceil(held.written) + written, 0))


@dataclass
class Write:
    """A write under way (counted()): what it was counted for, and how much of that may be on the disk by now."""

    held: Held
    counted: int
    sent: int = 0

    def sending(self, size: int) -> None:
        """`size` bytes go to Postgres now. Before the statement: how far one that fails has come, nobody hears."""
        self.sent += size  # less than nothing: a statement that went out has left that much alone


async def _nothing() -> int:
    return 0


@asynccontextmanager
async def counted(database: Any, conn: Any, tenant_id: str, store: Store, limit: int, size: int,
                  replaced: Callable[[], Awaitable[int]] = _nothing) -> AsyncIterator[Write]:
    """The transaction of a write of `size` bytes, in place of rows that count for replaced(): counted before it begins.

    The block says what it sends (Write.sending), and calls finish() when all
    is written. Raises StorageFull, WrittenTooMuch or PoolBusy before the block.
    """
    refused: StorageFull | WrittenTooMuch | None = None
    async with conn.transaction():
        # The count need not outlive a crash of Postgres itself, which no tenant can bring about; of this process it
        # does. So this commit waits for no disk, and costs a few round trips.
        await conn.execute(f"SET LOCAL synchronous_commit = off; SET LOCAL lock_timeout = '{LOCK_WAIT}'")
        with _busy_past_the_wait():
            await conn.execute(_TURN, tenant_id, store.name)
        held = await _locked(conn, tenant_id, store, limit)
        try:
            held.refuse(size - await replaced(), size)
            await add(conn, tenant_id, held, 0, size)
        except (StorageFull, WrittenTooMuch) as e:
            refused = e  # raised below: rolled back, a count that was due would be made again at each refusal
    if refused is not None:
        raise refused
    write = None
    try:
        async with conn.transaction():
            write = Write(await hold(conn, tenant_id, store, limit), size)
            yield write
    except BaseException:
        unsent = size - (write.sent if write is not None else 0)
        if unsent > 0:
            _give_back_soon(_give_back(database, tenant_id, store, limit, unsent))
        raise


async def finish(conn: Any, tenant_id: str, write: Write, change: int, written: int) -> None:
    """Count the write as Postgres has it: `written` bytes, which changed what the tenant holds by `change`."""
    await add(conn, tenant_id, write.held, change, written - write.counted)


_giving_back: set[asyncio.Task] = set()  # the loop keeps no task alive by itself


def _give_back_soon(giving: Coroutine[Any, Any, None]) -> None:
    """In a task of its own: the request may be past its deadline, or its connection lost."""
    task = start_outside_request(giving)
    _giving_back.add(task)
    task.add_done_callback(_giving_back.discard)


async def _give_back(database: Any, tenant_id: str, store: Store, limit: int, size: int) -> None:
    """Take `size` bytes that were counted and never sent off what the tenant has written, once Postgres answers."""
    since = time.monotonic()
    for wait_s in GIVE_BACK_AFTER_S:
        await asyncio.sleep(wait_s)
        # The hour has made good some of it already: given back whole, it would take from what was written since.
        rest = math.floor(size - (time.monotonic() - since) * limit * WRITTEN_PER_S)
        if rest <= 0:
            return
        asked = False
        try:
            async with tenant_connection(database, tenant_id, many_rows=True) as conn:
                asked = True
                await conn.execute(_GIVE_BACK, tenant_id, store.name, rest)
        except Exception as e:
            logger.debug("Could not give back what a failed write did not send: %s", e)
        if asked:  # a lost connection does not say whether it was done: twice would let the tenant write more than its limit
            return


async def note_deletion(conn: Any, tenant_id: str, store: Store, namespace: str) -> None:
    """Something of the namespace is deleted in this transaction, under hold()'s lock."""
    row = await conn.fetchrow(_DELETIONS, tenant_id, store.name)
    deletions = json.loads(row["deletions"] or "{}")
    of_the_rest = deletions.pop(_ANY_NAMESPACE, 0.0)
    deletions[namespace] = row["now"]
    if len(deletions) > _DELETIONS_KEPT:
        of_the_rest = max(of_the_rest, deletions.pop(min(deletions, key=deletions.__getitem__)))
    if of_the_rest:
        deletions[_ANY_NAMESPACE] = of_the_rest
    await conn.execute(_NOTE_DELETION, tenant_id, store.name, json.dumps(deletions))


async def since_deletion(conn: Any, tenant_id: str, store: Store, namespace: str) -> float:
    """How many seconds ago, by Postgres's clock, the tenant last deleted something of the namespace: inf for never."""
    row = await conn.fetchrow(_DELETIONS, tenant_id, store.name)
    deletions = json.loads(row["deletions"] or "{}") if row is not None else {}
    return min((row["now"] - deletions[name] for name in (namespace, _ANY_NAMESPACE) if name in deletions),
               default=math.inf)
