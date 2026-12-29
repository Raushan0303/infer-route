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
    # The loop to make late in place of an answer: held for 0.3 s once the command that Redis has just got waits for
    # its reply. Sooner, and a machine could be done with the connect alone.
    hold: asyncio.AbstractEventLoop | None = None

    def handle(self) -> None:
        while data := self.request.recv(65536):
            if self.hold and (b"GET" in data or b"EVALSHA" in data):
                self.hold.call_soon_threadsafe(self.hold.call_later, 0.01, time.sleep, 0.3)
            else:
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
@pytest.mark.parametrize("waits_for", ["its connect", "its answer"])
def test_a_command_that_waits_only_for_a_late_loop_gets_its_answer(new_loop, healthy_redis, waits_for):
    """On a slow machine a hundred connects of one burst all ran out of time: their holds were refused, Redis well."""
    async def main():
        client = redis_client(healthy_redis, name="late-answer")
        before = redis_late_loop_timeouts_total._value.get()
        try:
            for _ in range(3):
                if waits_for == "its connect":
                    await _late_for_its_connect(client)
                else:
                    await client.get("x")  # opens the connection that the next one uses
                    asyncio.get_running_loop().call_soon(time.sleep, 0.3)
                assert await client.get("x") is not None
            assert redis_late_loop_timeouts_total._value.get() == before
            connection = client.connection_pool.make_connection()  # its limits are the settings' again after each wait
            await connection.connect()
            await connection.send_command("GET", "x")
            await connection.read_response()
            assert (connection.socket_connect_timeout, connection.socket_timeout) == (0.2, 0.2)
            await connection.disconnect()
        finally:
            await client.aclose()

    run(new_loop, main())


@LOOPS
def test_lateness_is_watched_before_a_command_is_sent_on_an_open_connection(new_loop, healthy_redis):
    """The send has a timeout too, and after a quiet while nobody watched the loop yet: a send that ran out of time
    on a late loop counted against Redis."""
    async def main():
        client = redis_client(healthy_redis, name="late-send")
        pool = client.connection_pool
        try:
            await client.get("x")  # opens the connection that the next one uses
            pool.breaker.lateness = LoopLateness()  # as after a quiet while: the watch has ended
            connection = await pool.get_connection()
            began = time.monotonic()
            asyncio.get_running_loop().call_soon(time.sleep, 0.3)
            await asyncio.sleep(0)
            assert pool.breaker.lateness.late_since(began) > 0.15
            await pool.release(connection)
        finally:
            await client.aclose()

    run(new_loop, main())


@LOOPS
def test_timeouts_of_a_late_loop_do_not_open_the_breaker_and_a_cap_still_refuses(new_loop, healthy_redis, monkeypatch):
    # What opened it under load: more commands at once than connections, so new ones, each a few rounds of the loop.
    monkeypatch.setattr("app.core.loop_lateness.FORGIVEN_S", 0.0)  # past it, that is: 3 s of holding the loop

    async def main():
        monkeypatch.setattr(_Healthy, "hold", asyncio.get_running_loop())
        client = redis_client(healthy_redis, name="late-loop")
        breaker, before = client.connection_pool.breaker, redis_late_loop_timeouts_total._value.get()
        try:
            for _ in range(settings.redis_breaker_failures + 1):
                with pytest.raises(RedisTimeoutError):
                    await client.get("x")
                assert not breaker.is_open
            assert redis_late_loop_timeouts_total._value.get() == before + settings.redis_breaker_failures + 1
            with pytest.raises(BudgetStoreUnavailable):
                await BudgetLedger(client).reserve(
                    budget_scopes("t-late", None, tenant_monthly_usd=1.0, tenant_daily_usd=None), 0.10)
            monkeypatch.setattr(_Healthy, "hold", None)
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


@pytest.mark.parametrize("late_s, counted", [(0.0, True), (0.45, True), (0.55, False)])
def test_a_timeout_counts_when_the_loop_was_on_time_for_half_of_it(late_s, counted):
    connection = redis_client("redis://127.0.0.1:1/0", name="late-half").connection_pool.make_connection()
    breaker = connection.breaker
    breaker.lateness.late_since = lambda began: late_s
    connection._record_failure(TimeoutError(), time.monotonic() - 1.0, 1.0)
    assert (breaker._failures, breaker._late_timeouts) == ((1, 0) if counted else (0, 1))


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


def test_the_two_cooldowns_begin_with_the_first_wait_or_with_the_last_answer():
    """A wait may be seconds long. Counted from its end, a hung Redis kept an overloaded gateway waiting that much longer."""
    clock = Clock()
    breaker = RedisBreaker("late-since", failures=2, cooldown_s=5.0, clock=clock)
    start = clock.now

    def late(began: float, ended: float) -> bool:
        clock.now = start + ended
        breaker.record_late_loop(TimeoutError(), start + began, 1.0)
        return breaker.is_open

    assert not late(0.0, 4.0) and not late(4.0, 9.9)
    clock.now = start + 9.95
    breaker.record_success()
    assert not late(9.0, 14.0) and not late(14.0, 19.9)  # it answered a while after the first of them began
    assert late(14.0, 19.95)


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


@pytest.mark.parametrize("held_s, ends_after_s", [
    ((), 1.0),
    ((0.95,), 1.9),        # the first 0.05 s of each are not known to be late
    ((0.95, 0.95), 2.8),
    ((2.05,), 3.0),
    ((3.05,), 4.0),
    ((3.5,), 4.0),         # 3 s are forgiven, and no more
    ((9.0,), 9.0),
])
def test_a_timeout_gives_back_the_time_the_loop_was_late_up_to_three_seconds(monkeypatch, held_s, ends_after_s):
    async def scenario(lateness, now):
        began = now()
        with pytest.raises(TimeoutError):
            async with lateness.timeout(1.0):
                for seconds in held_s:
                    stall(seconds)
                    await asyncio.sleep(0.01)
                await asyncio.Event().wait()
        assert now() - began == pytest.approx(ends_after_s, abs=0.03)

    _watched(monkeypatch, scenario)


def test_a_timeout_ends_nothing_that_is_done_and_passes_on_a_cancellation(monkeypatch):
    async def scenario(lateness, now):
        problems = []
        asyncio.get_running_loop().set_exception_handler(lambda _loop, context: problems.append(context))
        async with lateness.timeout(1.0):
            stall(2.0)
        await asyncio.sleep(10)  # past its time: this task is not cancelled for it, and no timer is left
        assert not problems

        async def waits():
            async with lateness.timeout(1.0):
                await asyncio.Event().wait()

        waiting = asyncio.ensure_future(waits())
        await asyncio.sleep(0.5)
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting

    _watched(monkeypatch, scenario)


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
