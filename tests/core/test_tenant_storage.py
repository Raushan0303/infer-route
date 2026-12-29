"""The arithmetic of a tenant's storage limit; what it does on Postgres is in tests/rag/test_storage_limit_postgres.py."""
import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest

from app.core import tenant_storage
from app.core.connection_share import PoolBusy
from app.core.database import LockNotAvailableError
from app.core.tenant_storage import DataRefused, Held, StorageFull, Store, WrittenTooMuch, _held

STORE = Store(name="things", what="things", how_to_make_room="Delete some.", count_sql="")
LIMIT = 3600  # so that an hour's allowance makes good a byte a second


def refusal(held: Held, change: int, written: int) -> Exception | None:
    try:
        held.refuse(change, written)
    except (StorageFull, WrittenTooMuch) as e:
        return e
    return None


@pytest.mark.parametrize("held, change, refused", [
    (3000, 600, False), (3000, 601, True), (0, 3600, False), (0, 3601, True), (3600, 1, True), (3600, 0, False),
    (5000, 0, False), (5000, -1, False), (5000, 1, True),  # a limit that was lowered: what adds nothing goes through
])
def test_a_tenant_holds_its_limit_and_not_a_byte_more(held, change, refused):
    full = refusal(Held(STORE, LIMIT, held, 0.0), change, 0)
    assert isinstance(full, StorageFull) == refused
    if refused:
        assert (full.limit, full.used, full.needed) == (LIMIT, held, change)
        assert str(full) == (f"This tenant's things would pass its storage limit: it may hold 3600 bytes, holds {held}, "
                             f"and this request adds {change}")


@pytest.mark.parametrize("lately, written, wait", [
    (100, 3500, None), (100, 3501, 1), (100, 3550, 50), (0.5, 3600, 1), (90.4, 3509.7, 1),
    (0.0, 9000, None),  # a batch larger than the limit an hour, when nothing was written before it
    (100, 9000, 100),  # and otherwise it waits for that much, not for ever
])
def test_a_tenant_writes_its_limit_an_hour(lately, written, wait):
    too_much = refusal(Held(STORE, LIMIT, 0, lately), 0, written)
    assert (too_much.retry_after_s if too_much else None) == wait
    if too_much:
        assert isinstance(too_much, WrittenTooMuch) and too_much.limit == LIMIT
        assert str(too_much) == ("This tenant has written too much to its things lately: it may write 3600 bytes an "
                                 "hour, with what it replaces and what writes that failed had sent")


@pytest.mark.parametrize("row, written", [
    (None, 0.0),
    ({"written": 100, "written_s_ago": None}, 100.0),
    ({"written": 100, "written_s_ago": 40.0}, 60.0),
    ({"written": 100, "written_s_ago": 99.5}, 0.5),
    ({"written": 100, "written_s_ago": 500.0}, 0.0),
    ({"written": 100, "written_s_ago": -40.0}, 100.0),  # the server's clock was set back
])
def test_what_was_written_is_made_good_with_time(row, written):
    assert _held(row, STORE, LIMIT, 7) == Held(STORE, LIMIT, 7, pytest.approx(written))


# --- A write is counted before it begins (SEC-R5-1). That the disk agrees: tests/gateway/test_failed_writes_postgres.py ---


class Count:
    """tenant_storage with one tenant's row, as counted() and its giving back use it: a transaction commits or leaves nothing."""

    def __init__(self, row: dict | None = None):
        self.row, self.turn, self.away, self.steps = row, True, 0, []
        self.lost_after = None  # the statement whose answer never arrives

    async def get_pool(self):
        if self.away:
            self.away -= 1
            raise ConnectionRefusedError
        return self

    @asynccontextmanager
    async def acquire(self, timeout=None):  # noqa: ASYNC109 - asyncpg's Pool.acquire names it
        yield self

    @asynccontextmanager
    async def transaction(self):
        before = dict(self.row) if self.row is not None else None
        try:
            yield
        except BaseException:
            self.row = before
            self.steps.append("rollback")
            raise
        self.steps.append("commit")

    async def execute(self, sql, *args):
        assert sql.startswith("SET LOCAL") or args[:2] == ("t1", "things")
        if sql == tenant_storage._TURN:
            self.steps.append("turn")
            if not self.turn:
                raise LockNotAvailableError
        elif sql == tenant_storage._OPEN:
            self.row = {"bytes": None, "counted_lately": None, "written": 0, "written_s_ago": None}
        elif sql == tenant_storage._COUNTED:
            self.row |= {"bytes": args[2], "counted_lately": True}
        elif sql == tenant_storage._ADD:
            self.row |= {"bytes": max(self.row["bytes"] + args[2], 0), "written": args[3]}
        elif sql == tenant_storage._GIVE_BACK:
            if self.row is not None:
                self.row["written"] = max(self.row["written"] - args[2], 0)
        else:
            assert sql.startswith("SET LOCAL")
            self.steps.append(sql)
        if sql == self.lost_after:
            raise ConnectionResetError

    async def fetchrow(self, sql, *args):
        assert sql in (tenant_storage._READ, tenant_storage._READ + " FOR UPDATE") and args == ("t1", "things")
        return dict(self.row) if self.row is not None else None

    async def fetchval(self, sql, *args):
        assert (sql, args) == (STORE.count_sql, ("t1",))
        return 1000


def held_and_written(held: int, written: int) -> dict:
    return {"bytes": held, "counted_lately": True, "written": written, "written_s_ago": 0.0}


@pytest.fixture
def clock(monkeypatch):
    """A clock moved by hand, by whoever sleeps."""
    clock = SimpleNamespace(now=1000.0, slept=[])

    async def sleep(seconds):
        clock.now += seconds
        clock.slept.append(seconds)

    monkeypatch.setattr(tenant_storage, "time", SimpleNamespace(monotonic=lambda: clock.now))
    monkeypatch.setattr(tenant_storage, "asyncio", SimpleNamespace(sleep=sleep, Task=asyncio.Task))
    return clock


async def _all_given_back() -> None:
    while tenant_storage._giving_back:
        await asyncio.wait(set(tenant_storage._giving_back))


def counted(count: Count, size: int, *replaced):
    return tenant_storage.counted(count, count, "t1", STORE, LIMIT, size, *replaced)


@pytest.mark.asyncio
async def test_a_write_is_counted_and_committed_before_it_begins_and_as_postgres_has_it_when_it_is_in(clock):
    count = Count(held_and_written(1000, 100))
    async with counted(count, 500) as write:
        assert count.steps.count("commit") == 1 and (count.row["bytes"], count.row["written"]) == (1000, 600)
        write.sending(500)
        await tenant_storage.finish(count, "t1", write, 300, 400)  # packed, and in place of a smaller one
    assert (count.row["bytes"], count.row["written"]) == (1300, 500)
    await _all_given_back()
    assert (count.row["bytes"], count.row["written"]) == (1300, 500)
    # The first commit waits for no disk; and whoever waits for the tenant's other writes does so there, before it counts.
    assert count.steps == ["SET LOCAL synchronous_commit = off; SET LOCAL lock_timeout = '20s'", "turn", "commit",
                           "SET LOCAL lock_timeout = '20s'", "commit"]


@pytest.mark.asyncio
async def test_the_first_write_makes_the_row_and_counts_what_is_there(clock):
    count = Count()
    async with counted(count, 500) as write:
        write.sending(500)
        await tenant_storage.finish(count, "t1", write, 500, 500)
    assert (count.row["bytes"], count.row["written"]) == (1500, 500)


@pytest.mark.asyncio
@pytest.mark.parametrize("of_the_row, held, held_by_a_look", [
    ({}, 50, 50),
    ({"counted_lately": False}, 1000, 50),  # a day old: the write counts again, a look before it does not
    ({"bytes": None, "counted_lately": None}, 1000, 1000),  # never counted, or an operator asked for it
])
async def test_what_is_there_is_counted_again_by_the_first_write_after_a_day(clock, of_the_row, held, held_by_a_look):
    count = Count(held_and_written(50, 100) | of_the_row)
    assert await tenant_storage.read(count, "t1", STORE, LIMIT) == Held(STORE, LIMIT, held_by_a_look, 100.0)
    async with counted(count, 500) as write:
        assert write.held == Held(STORE, LIMIT, held, 600.0)
        write.sending(500)
    assert (count.row["bytes"], count.row["counted_lately"]) == (held, True)


@pytest.mark.asyncio
@pytest.mark.parametrize("before_a_write", [False, True])
async def test_a_tenant_without_a_row_holds_what_is_there(clock, before_a_write):
    count = Count()
    assert await tenant_storage.read(count, "t1", STORE, LIMIT, before_a_write=before_a_write) == Held(STORE, LIMIT, 1000, 0.0)
    assert count.row is None


@pytest.mark.asyncio
@pytest.mark.parametrize("of_the_row, held", [
    ({}, 50), ({"counted_lately": False}, 1000), ({"bytes": None, "counted_lately": None}, 1000),
    ({"bytes": None}, 1000),  # an operator asked for it
])
async def test_a_look_before_a_write_makes_the_count_that_is_due_and_keeps_it(clock, of_the_row, held):
    """Kept, so that a full tenant which goes on trying is not counted at each try."""
    count = Count(held_and_written(50, 100) | of_the_row)
    assert await tenant_storage.read(count, "t1", STORE, LIMIT, before_a_write=True) == Held(STORE, LIMIT, held, 100.0)
    assert count.row == held_and_written(held, 100)
    assert count.steps == (["SET LOCAL lock_timeout = '20s'", "commit"] if held == 1000 else [])


@pytest.mark.asyncio
@pytest.mark.parametrize("sent, written", [([], 100), ([200], 300), ([200, 299], 599), ([200, 300], 600)])
@pytest.mark.parametrize("end", [DataRefused("22021"), asyncio.CancelledError(), ConnectionResetError()], ids=repr)
async def test_a_write_that_fails_counts_for_what_it_sent(clock, sent, written, end):
    count = Count(held_and_written(1000, 100))
    with pytest.raises(type(end)):
        async with counted(count, 500) as write:
            for size in sent:
                write.sending(size)
            raise end
    await _all_given_back()
    assert (count.row["bytes"], count.row["written"]) == (1000, written)
    assert clock.slept == ([] if sum(sent) == 500 else [0])  # with nothing to give back, nobody asks Postgres again


@pytest.mark.asyncio
async def test_a_write_past_a_limit_is_refused_before_it_is_counted(clock):
    async def replaced():
        return 400

    count = Count(held_and_written(3500, 100))
    for size, there, refusal_ in ((101, (), StorageFull), (501, (replaced,), StorageFull), (3600, (), StorageFull)):
        with pytest.raises(refusal_):
            async with counted(count, size, *there):
                raise AssertionError("it began")
    async with counted(count, 500, replaced) as write:  # in place of 400: just room for it
        write.sending(500)
    count.row = held_and_written(0, 3500)
    with pytest.raises(WrittenTooMuch):
        async with counted(count, 101):
            raise AssertionError("it began")
    await _all_given_back()
    assert count.row == held_and_written(0, 3500)


@pytest.mark.asyncio
async def test_a_count_that_was_due_is_kept_when_the_write_is_refused_by_it(clock):
    """Else a full tenant that goes on trying has all it holds counted at each try."""
    count = Count(held_and_written(50, 100) | {"counted_lately": False})
    with pytest.raises(StorageFull) as full:
        async with counted(count, 2601):
            raise AssertionError("it began")
    assert (full.value.used, count.row) == (1000, held_and_written(1000, 100))
    assert "rollback" not in count.steps and not tenant_storage._giving_back


@pytest.mark.asyncio
async def test_a_write_that_never_got_its_turn_is_not_counted(clock):
    count = Count(held_and_written(1000, 100))
    count.turn = False
    with pytest.raises(PoolBusy, match="the tenant's other writes"):
        async with counted(count, 500):
            raise AssertionError("it began")
    assert count.row["written"] == 100 and not tenant_storage._giving_back


@pytest.mark.asyncio
async def test_a_write_whose_own_transaction_cannot_begin_is_given_back_whole(clock):
    """Another release's write, or the tenant's deletion, may hold the row then."""
    count, hold = Count(held_and_written(1000, 100)), tenant_storage.hold

    async def busy(*args):
        raise PoolBusy("the row is held")

    tenant_storage.hold = busy
    try:
        with pytest.raises(PoolBusy):
            async with counted(count, 500):
                raise AssertionError("it began")
    finally:
        tenant_storage.hold = hold
    await _all_given_back()
    assert count.row["written"] == 100


@pytest.mark.asyncio
@pytest.mark.parametrize("away, slept, left", [
    (0, [0], 1000), (1, [0, 1], 1001), (2, [0, 1, 5], 1006),  # a byte a second is made good meanwhile
    (99, [0, 1, 5, 30, 120, 600], 1500)])
async def test_what_was_not_sent_is_given_back_when_postgres_answers_again(clock, away, slept, left):
    count = Count(held_and_written(1000, 1500))
    count.away = away
    await tenant_storage._give_back(count, "t1", STORE, LIMIT, 500)
    assert (clock.slept, count.row["written"]) == (slept, left)


@pytest.mark.asyncio
async def test_what_may_have_been_given_back_is_not_given_back_again(clock):
    count = Count(held_and_written(1000, 1500))
    count.lost_after = tenant_storage._GIVE_BACK
    await tenant_storage._give_back(count, "t1", STORE, LIMIT, 500)
    assert (clock.slept, count.row["written"]) == ([0], 1000)


@pytest.mark.asyncio
async def test_giving_back_takes_the_place_of_one_of_the_tenants_writes_and_not_of_its_reads(clock, monkeypatch):
    count, asked = Count(held_and_written(1000, 1500)), []

    @asynccontextmanager
    async def connection(database, tenant_id, *, many_rows=False):
        asked.append((tenant_id, many_rows))
        yield database

    monkeypatch.setattr(tenant_storage, "tenant_connection", connection)
    await tenant_storage._give_back(count, "t1", STORE, LIMIT, 500)
    assert (asked, count.row["written"]) == ([("t1", True)], 1000)


@pytest.mark.asyncio
async def test_what_the_hour_has_made_good_is_not_given_back_and_nothing_is_made_for_a_deleted_tenant(clock):
    count = Count(held_and_written(1000, 1500))
    count.away = 99
    await tenant_storage._give_back(count, "t1", STORE, LIMIT, 36)  # after 36 s, a byte a second: all of it
    assert (clock.slept, count.row["written"]) == ([0, 1, 5, 30], 1500)
    count.row, count.away = None, 0
    await tenant_storage._give_back(count, "t1", STORE, LIMIT, 500)
    assert count.row is None


@pytest.mark.asyncio
async def test_a_count_never_falls_below_nothing(clock):
    """What it was counted for may have been made good by the time it is in, and take less than was thought."""
    count = Count(held_and_written(1000, 0))
    async with counted(count, 500) as write:
        write.sending(500)
        write.held = Held(STORE, LIMIT, 1000, 20.0)
        await tenant_storage.finish(count, "t1", write, 0, 400)
    assert count.row["written"] == 0


def test_the_values_postgres_refused_are_named_by_its_code():
    assert str(DataRefused("22021")) == "Postgres cannot store the text of this request (SQLSTATE 22021)"
    assert DataRefused("22021").sqlstate == "22021"
