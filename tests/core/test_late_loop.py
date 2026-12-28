"""A Redis timeout that a late event loop caused says nothing about Redis (PERF-N1).

At about 100 calls a second one process had no time to finish its connects to Redis. Each counted as a
failure, the breaker opened on a Redis that was well, and every capped tenant got 503 limits_unavailable.
Both event loops: production runs on uvloop, which orders timers and sockets differently.
"""
import asyncio
import socket
import socketserver
import threading
import time
from types import SimpleNamespace

import pytest
import uvloop
from redis.exceptions import TimeoutError as RedisTimeoutError

from app.budget.ledger import BudgetLedger, BudgetStoreUnavailable, budget_scopes
from app.core.config import settings
from app.core.loop_lateness import A_CALLS_TURNS, DELAY_EVERY_S, LoopLateness, observe_delay
from app.core.redis_store import RedisBreaker, RedisUnavailable, redis_client
from app.observability.metrics import event_loop_delay, redis_late_loop_timeouts_total
from tests.core.test_redis_store import Clock, _simple_answers
from tests.virtual_time import run_in_virtual_time, stall

LOOPS = pytest.mark.parametrize("new_loop", [asyncio.new_event_loop, uvloop.new_event_loop],
                                ids=["asyncio", "uvloop"])
TRIES = 40  # on a busy machine the loop may be late for other reasons too


def run(new_loop, coroutine):
    with asyncio.Runner(loop_factory=new_loop) as runner:
        return runner.run(coroutine)


@pytest.fixture(autouse=True)
def quick_breaker(monkeypatch):
    for name, value in {"redis_socket_timeout_s": 0.2, "redis_connect_timeout_s": 0.2,
                        "redis_breaker_failures": 3, "redis_breaker_cooldown_s": 30.0}.items():
        monkeypatch.setattr(settings, name, value)


class _Healthy(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        while data := self.request.recv(65536):
            self.request.sendall(_simple_answers(data))


@pytest.fixture
def healthy_redis():
    """A Redis on a thread of its own: it answers at once, whatever the client's loop does."""
    with socketserver.ThreadingTCPServer(("127.0.0.1", 0), _Healthy) as server:
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        yield f"redis://127.0.0.1:{server.server_address[1]}/0"
        server.shutdown()


async def _late_for_its_connect(client) -> None:
    """The next command opens a connection, and once it waits for it the loop is busy past the timeout (0.2 s)."""
    await client.connection_pool.disconnect()
    asyncio.get_running_loop().call_soon(time.sleep, 0.3)


@LOOPS
def test_timeouts_of_a_late_loop_do_not_open_the_breaker_and_a_cap_still_refuses(new_loop, healthy_redis):
    # What opened it under load: more commands at once than connections, so new ones, each a few rounds of the loop.
    async def main():
        client = redis_client(healthy_redis, name="late-loop")
        breaker, before = client.connection_pool.breaker, redis_late_loop_timeouts_total._value.get()
        try:
            for _ in range(settings.redis_breaker_failures + 1):
                await _late_for_its_connect(client)
                with pytest.raises(RedisTimeoutError):
                    await client.get("x")
                assert not breaker.is_open
            assert redis_late_loop_timeouts_total._value.get() == before + settings.redis_breaker_failures + 1
            await _late_for_its_connect(client)
            with pytest.raises(BudgetStoreUnavailable):
                await BudgetLedger(client).reserve(
                    budget_scopes("t-late", None, tenant_monthly_usd=1.0, tenant_daily_usd=None), 0.10)
            assert await client.get("x") is not None  # and Redis is still asked
        finally:
            await client.aclose()

    run(new_loop, main())


@LOOPS
def test_a_hung_redis_opens_the_breaker_on_a_loop_that_is_busy_too(new_loop):
    async def main():
        async def busy():
            while True:
                time.sleep(0.02)  # noqa: ASYNC251 - a third of the loop's time, in short pieces
                await asyncio.sleep(0.04)

        hung = socket.create_server(("127.0.0.1", 0))  # the kernel accepts connections; nobody answers them
        work = asyncio.create_task(busy())
        client = redis_client(f"redis://127.0.0.1:{hung.getsockname()[1]}/0", name="busy-hung")
        try:
            for tried in range(1, TRIES + 1):
                with pytest.raises(Exception, match="Timeout"):
                    await client.get("x")
                if client.connection_pool.breaker.is_open:
                    return tried
        finally:
            work.cancel()
            await client.aclose()
            hung.close()

    assert run(new_loop, main())


def test_a_test_command_that_met_a_late_loop_leaves_the_breaker_open_and_the_next_one_tests():
    clock = Clock()
    breaker = RedisBreaker("late-test", failures=1, cooldown_s=5.0, clock=clock)
    breaker.record_failure(ConnectionError("refused"))
    clock.now += 5.0
    breaker.admit()
    breaker.record_late_loop(TimeoutError(), clock.now, 1.0)
    assert breaker.is_open
    breaker.admit()  # at once: nothing was learned, and nobody should wait a cooldown for it


def test_an_older_command_that_met_a_late_loop_does_not_end_the_test_of_another():
    clock = Clock()
    breaker = RedisBreaker("late-old", failures=1, cooldown_s=5.0, clock=clock)
    old = clock.now
    breaker.record_failure(ConnectionError("refused"))
    clock.now += 5.0
    breaker.admit()
    breaker.record_late_loop(TimeoutError(), old, 1.0)
    with pytest.raises(RedisUnavailable):
        breaker.admit()  # one test at a time


def test_a_redis_that_answers_nothing_for_two_cooldowns_opens_the_breaker_on_a_late_loop_too():
    """Else each request waits out every Redis step for as long as the overload lasts."""
    clock = Clock()
    breaker = RedisBreaker("late-hung", failures=3, cooldown_s=5.0, clock=clock)

    def late(at: float, times: int = 1) -> None:
        clock.now = at
        for _ in range(times):
            breaker.record_late_loop(TimeoutError(), clock.now, 1.0)

    start = clock.now
    late(start, times=400)  # one stall ends every command that is out: that is one moment, not 400 failures
    late(start + 9.9)
    assert not breaker.is_open
    breaker.record_success()  # it lives
    late(start + 10.0, times=50)
    late(start + 19.9)
    assert not breaker.is_open
    late(start + 20.0)
    assert breaker.is_open
    with pytest.raises(RedisUnavailable):
        breaker.admit()
    clock.now += 5.0
    breaker.admit()
    for _ in range(3):
        late(clock.now)
        breaker.admit()  # the count began again: the next test need not wait another cooldown

    quiet = RedisBreaker("late-quiet", failures=3, cooldown_s=5.0, clock=clock)
    for at in (100.0, 200.0):  # two in a minute and a half with nothing between them say little
        clock.now = start + at
        quiet.record_late_loop(TimeoutError(), clock.now, 1.0)
    assert not quiet.is_open


def test_as_many_late_timeouts_as_failures_open_it_and_the_log_says_how_many(caplog):
    clock = Clock()
    breaker = RedisBreaker("late-count", failures=3, cooldown_s=5.0, clock=clock)
    for _ in range(3):
        assert not breaker.is_open
        breaker.record_late_loop(TimeoutError("no answer"), clock.now, 1.0)
        clock.now += 5.0
    assert breaker.is_open
    assert "Redis (late-count) failed 3 times in a row (TimeoutError: no answer)" in caplog.records[-1].getMessage()


def test_a_late_loop_is_logged_once_a_cooldown(caplog):
    """Overload ends hundreds of commands a second this way; a line for each would be load of its own."""
    clock = Clock()
    breaker = RedisBreaker("late-log", failures=1000, cooldown_s=5.0, clock=clock)
    lines = []
    for at in (0.0, 0.0, 4.9, 5.0, 5.1, 9.9, 10.0):
        clock.now = 1000.0 + at
        breaker.record_late_loop(TimeoutError(), clock.now, 0.75)
        lines.append(len(caplog.records))
    assert lines == [1, 1, 1, 2, 2, 2, 3]
    assert "Redis (late-log) timed out while this process's event loop was 0.8s late" in caplog.text


@LOOPS
def test_lateness_is_the_time_the_loop_could_not_run_inside_the_window_asked_about(new_loop):
    async def main():
        lateness = LoopLateness()
        lateness.watch()
        await asyncio.sleep(0.2)
        began = time.monotonic()
        time.sleep(0.5)  # noqa: ASYNC251 - the loop is held: that is the test
        pending = lateness.late_since(began)  # its timer is due, and has not run
        await asyncio.sleep(0)
        after = time.monotonic()
        await asyncio.sleep(0.01)
        return pending, lateness.late_since(began), lateness.late_since(after), time.monotonic() - after

    pending, noted, afterwards, waited = run(new_loop, main())
    assert pending >= 0.44 and noted >= 0.44  # all but the part before the timer was due
    assert afterwards <= waited


def test_the_watch_ends_by_itself_and_starts_again_on_another_loop(monkeypatch):
    monkeypatch.setattr("app.core.loop_lateness._STOPS_AFTER_S", 0.05)
    lateness = LoopLateness()

    async def main():
        lateness.watch()
        assert lateness._due is not None
        for _ in range(3000):
            if lateness._due is None:
                return
            await asyncio.sleep(0.01)
        raise AssertionError("still watching")

    async def abandoned():
        lateness.watch()  # its loop ends with the tick outstanding

    asyncio.run(main())
    asyncio.run(abandoned())
    asyncio.run(main())


# The rules of the watch, in virtual time: every stall below is exactly as long as it says.


def _watched(monkeypatch, scenario) -> None:
    async def main():
        loop = asyncio.get_running_loop()
        monkeypatch.setattr("app.core.loop_lateness.time", SimpleNamespace(monotonic=loop.time))
        await scenario(LoopLateness(), loop.time)

    run_in_virtual_time(main())


def test_a_short_stall_counts_and_a_timer_a_little_late_does_not(monkeypatch):
    async def scenario(lateness, now):
        lateness.watch()
        began = now()
        await asyncio.sleep(0.049)
        stall(0.005)  # the tick was due 1 ms into it: 4 ms late, as on an idle loop
        await asyncio.sleep(0.02)
        assert lateness.late_since(began) == 0
        await asyncio.sleep(0.02)
        stall(0.017)
        await asyncio.sleep(0.02)
        assert 0.006 < lateness.late_since(began) < 0.009

    _watched(monkeypatch, scenario)


def test_a_stall_is_known_for_a_minute_and_then_forgotten(monkeypatch):
    """Kept for good, a gateway that runs for weeks would hold, and add up, every stall it ever had."""
    async def scenario(lateness, now):
        lateness.watch()
        began = now()
        stall(1.0)
        for second in range(63):
            lateness.watch()  # commands go on
            await asyncio.sleep(1)
            if second == 57:
                assert lateness.late_since(began) == pytest.approx(0.95)
        assert lateness.late_since(began) == 0

    _watched(monkeypatch, scenario)


def test_the_watch_stops_five_seconds_after_the_last_command_and_starts_with_the_next_on_the_same_loop(monkeypatch):
    async def scenario(lateness, now):
        lateness.watch()
        await asyncio.sleep(3)
        lateness.watch()
        await asyncio.sleep(4.9)
        assert lateness._due is not None
        await asyncio.sleep(0.3)
        assert lateness._due is None  # an idle process is not woken twenty times a second
        await asyncio.sleep(100)
        lateness.watch()
        began = now()
        stall(0.5)
        await asyncio.sleep(0.01)
        assert lateness.late_since(began) == pytest.approx(0.45)

    _watched(monkeypatch, scenario)


def test_a_timer_left_from_an_earlier_watch_of_the_same_loop_notes_no_stall(monkeypatch):
    """The loop was not running meanwhile: nobody waited on it, and nothing on it was late."""
    clock = Clock()
    monkeypatch.setattr("app.core.loop_lateness.time", SimpleNamespace(monotonic=clock))
    lateness = LoopLateness()

    async def watch(then_wait_s: float = 0.0):
        lateness.watch()
        await asyncio.sleep(then_wait_s)

    with asyncio.Runner() as one, asyncio.Runner() as other:
        one.run(watch())
        other.run(watch())
        clock.now += 100
        one.run(watch(then_wait_s=0.2))  # both of its timers fire
        assert lateness.late_since(clock.now - 50) == 0


@LOOPS
def test_the_operator_s_metric_says_how_late_the_loop_is_and_nothing_of_an_idle_one(new_loop):
    """An instance past one CPU made everybody wait for seconds, and nothing it exported said so (RUN-R1)."""
    async def main():
        seen: asyncio.Queue[float] = asyncio.Queue()
        watch = asyncio.ensure_future(observe_delay(seen.put_nowait))
        for _ in range(TRIES):
            if await seen.get() < 0.05:
                break
        else:
            pytest.fail("an idle loop was never on time")
        time.sleep(DELAY_EVERY_S + 0.3)  # noqa: ASYNC251 - the loop is held past the next look: that is the test
        assert 0.25 < await seen.get()
        watch.cancel()
        with pytest.raises(asyncio.CancelledError):
            await watch
        await asyncio.sleep(DELAY_EVERY_S + 0.1)
        assert seen.empty()  # and it leaves no timer behind

    run(new_loop, main())


def test_the_metric_counts_every_turn_a_call_waits_and_not_only_one():
    """At twice its load the loop was 20 ms late a turn, and its callers waited for seconds (RUN-R1)."""
    async def main():
        seen: list[float] = []

        async def others():
            while True:
                stall(0.02)  # the other calls' steps, in every turn
                await asyncio.sleep(0)

        busy, watch = asyncio.ensure_future(others()), asyncio.ensure_future(observe_delay(seen.append))
        await asyncio.sleep(10)
        busy.cancel()
        watch.cancel()
        return seen

    assert min(run_in_virtual_time(main())) >= 0.02 * A_CALLS_TURNS


def test_the_metric_s_help_says_what_is_measured():
    text = event_loop_delay._documentation
    assert f"What {A_CALLS_TURNS} turns " in text and "twice a second" in text and DELAY_EVERY_S == 1 / 2
