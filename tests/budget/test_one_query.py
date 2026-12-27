"""Sums one query can answer, asked for in the same moment, are one query (app/budget/rebuild.py, SK-MONEY-17)."""
import asyncio
import gc

import pytest

from app.budget.rebuild import _OneQuery

pytestmark = pytest.mark.asyncio


class Query:
    """usage_log's answer for the keys it is given, held until let go."""

    def __init__(self):
        self.sent: list[list[str]] = []
        self.stopped = 0
        self.begun, self.go_on = asyncio.Event(), asyncio.Event()
        self.error: Exception | None = None

    async def __call__(self, keys: list[str]) -> dict[str, int]:
        self.sent.append(keys)
        self.begun.set()
        try:
            await self.go_on.wait()
        except asyncio.CancelledError:
            self.stopped += 1
            raise
        if self.error is not None:
            raise self.error
        return {key: len(key) for key in keys if key != "none"}


def ask(sums: _OneQuery, key: str, query: Query, window: str = "month") -> asyncio.Task:
    return asyncio.create_task(sums.sum(window, key, query))


async def test_one_query_answers_the_keys_of_one_moment_and_another_the_later_ones():
    sums, query = _OneQuery(), Query()
    first = [ask(sums, "a", query), ask(sums, "none", query), ask(sums, "a", query, window="day")]
    await query.begun.wait()
    later = ask(sums, "abc", query)  # the first may have read past its rows already
    query.go_on.set()
    assert await asyncio.gather(*first, later) == [1, 0, 1, 3]
    assert query.sent == [["a", "none"], ["a"], ["abc"]]
    assert sums._asked == {}


async def test_what_the_query_raises_every_caller_gets():
    sums, query = _OneQuery(), Query()
    query.error = ConnectionError("Postgres is away")
    query.go_on.set()
    asked = [ask(sums, "a", query), ask(sums, "b", query)]
    assert await asyncio.gather(*asked, return_exceptions=True) == [query.error] * 2


async def test_the_query_goes_on_until_its_last_caller_has_left():
    # A run that is stopped because it is slow must give its connection back.
    sums, query = _OneQuery(), Query()
    asked = [ask(sums, "a", query), ask(sums, "b", query)]
    await query.begun.wait()
    for caller, stopped in zip(asked, (0, 1), strict=True):
        caller.cancel()
        await asyncio.wait([caller])
        await asyncio.sleep(0)
        assert query.stopped == stopped


async def test_an_error_that_no_caller_is_left_to_read_is_not_reported():
    unhandled = []
    asyncio.get_running_loop().set_exception_handler(lambda loop, context: unhandled.append(context))
    sums = _OneQuery()

    async def fails_when_stopped(keys):
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            raise ConnectionError("the connection was lost") from None

    caller = asyncio.create_task(sums.sum("month", "a", fails_when_stopped))
    for _ in range(5):
        await asyncio.sleep(0)
    caller.cancel()
    await asyncio.wait([caller])
    for _ in range(5):
        await asyncio.sleep(0)
    del caller
    gc.collect()  # where asyncio reports an error nobody read
    assert unhandled == []


async def test_callers_that_leave_before_the_query_is_sent_leave_nothing_behind():
    sums, query = _OneQuery(), Query()
    caller = ask(sums, "a", query)
    asyncio.get_running_loop().call_soon(caller.cancel)
    await asyncio.wait([caller])
    await asyncio.sleep(0)
    assert query.sent == [] and sums._asked == {}
    query.go_on.set()
    assert await sums.sum("month", "a", query) == 1
