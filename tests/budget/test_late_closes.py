"""The queue of closes Redis did not answer for: what is tried, when, and what is let go."""
import asyncio

import pytest

from app.budget import late_closes
from app.budget.late_closes import LateCloses
from app.core.redis_store import RedisUnavailable

pytestmark = pytest.mark.asyncio


class Pauses:
    """A sleep that takes no time: it notes each wait, and moves the clock on by it."""

    def __init__(self):
        self.now = 0.0
        self.waits: list[float] = []

    async def sleep(self, seconds: float) -> None:
        self.waits.append(seconds)
        self.now += seconds
        await asyncio.sleep(0)

    def clock(self) -> float:
        return self.now


def queue(pauses: Pauses, keep_s: float = 100.0) -> LateCloses:
    return LateCloses("budget hold", keep_s=keep_s, sleep=pauses.sleep, clock=pauses.clock)


def close_that(failures: int, ran: list[str], name: str = "a", error: Exception | None = None):
    """A close that fails `failures` times, then works."""
    left = [failures]

    async def close() -> None:
        ran.append(name)
        if left[0]:
            left[0] -= 1
            raise error or ConnectionError("no answer")

    return close


async def finished(closes: LateCloses) -> None:
    await asyncio.wait_for(closes._worker, timeout=5)


async def test_a_close_waits_a_moment_then_runs_until_it_succeeds():
    pauses, ran = Pauses(), []
    closes = queue(pauses)
    closes.add(close_that(2, ran))
    assert ran == [] and len(closes) == 1  # never on the request's time
    await finished(closes)
    assert ran == ["a"] * 3 and len(closes) == 0
    assert pauses.waits == [1.0, 1, 1]  # before the first try, and after each failure


async def test_a_refusing_breaker_says_when_to_ask_again():
    pauses, ran = Pauses(), []
    closes = queue(pauses)
    closes.add(close_that(1, ran, error=RedisUnavailable("ledger", 4.2)))
    await finished(closes)
    assert pauses.waits == [1.0, 5]


async def test_one_that_keeps_failing_does_not_hold_up_the_others_and_is_let_go_in_time(caplog):
    pauses, ran = Pauses(), []
    closes = queue(pauses, keep_s=3.0)
    closes.add(close_that(10**6, ran, "broken"))
    closes.add(close_that(0, ran, "fine"))
    await finished(closes)
    assert ran[:2] == ["broken", "fine"]
    assert ran.count("broken") == 3 and len(closes) == 0  # tried at 1, 2 and 3 s: then 3 s old
    assert "let go" in caplog.text


async def test_one_added_later_starts_the_work_again():
    pauses, ran = Pauses(), []
    closes = queue(pauses)
    closes.add(close_that(0, ran, "first"))
    await finished(closes)
    closes.add(close_that(0, ran, "second"))
    await finished(closes)
    assert ran == ["first", "second"]


async def test_the_queue_is_bounded_and_the_oldest_goes_first(monkeypatch, caplog):
    monkeypatch.setattr(late_closes, "_MOST_WAITING", 2)
    pauses, ran = Pauses(), []
    closes = queue(pauses)
    for name in ("a", "b", "c"):
        closes.add(close_that(0, ran, name))
    assert len(closes) == 2 and "the oldest is let go, charged in full when it expires" in caplog.text
    await finished(closes)
    assert ran == ["b", "c"]


async def test_stopping_tries_each_once_more_and_nothing_waits_after():
    ran: list[str] = []
    closes = LateCloses("budget hold", keep_s=100)  # the real sleep: the worker is still in its first wait
    closes.add(close_that(0, ran, "a"))
    closes.add(close_that(0, ran, "b"))
    await asyncio.sleep(0)
    await closes.stop()
    assert ran == ["a", "b"] and len(closes) == 0 and closes._worker.done()


async def test_stopping_while_redis_is_still_away_does_not_wait_for_each_one(caplog):
    ran: list[str] = []
    closes = LateCloses("budget hold", keep_s=100)
    closes.add(close_that(9, ran, "a"))
    closes.add(close_that(9, ran, "b"))
    await closes.stop()
    assert ran == ["a"] and len(closes) == 0
    assert "Stopping with 2 budget holds not closed: each is charged in full when it expires" in caplog.text


async def test_what_is_let_go_is_said_in_the_words_of_what_waits(caplog):
    closes = LateCloses("outage hand-in", keep_s=100, let_go="missing from the token quotas")
    closes.add(close_that(9, []))
    await closes.stop()
    assert "1 outage hand-ins not closed: each is missing from the token quotas" in caplog.text


async def test_a_close_cut_off_by_the_stop_is_tried_once_more():
    ran: list[str] = []
    started = asyncio.Event()

    async def hangs_once() -> None:
        ran.append("a")
        started.set()
        if len(ran) == 1:
            await asyncio.Event().wait()

    closes = LateCloses("budget hold", keep_s=100, sleep=lambda seconds: asyncio.sleep(0))
    closes.add(hangs_once)
    await started.wait()
    await closes.stop()
    assert ran == ["a", "a"] and len(closes) == 0


async def test_stopping_with_nothing_waiting_is_quiet(caplog):
    await LateCloses("budget hold", keep_s=100).stop()
    assert caplog.text == ""
