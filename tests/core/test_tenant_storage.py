"""The arithmetic of a tenant's storage limit; what it does on Postgres is in tests/rag/test_storage_limit_postgres.py."""
import pytest

from app.core.tenant_storage import Held, StorageFull, Store, WrittenTooMuch, _held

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
                                 "hour, documents it replaces included")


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
