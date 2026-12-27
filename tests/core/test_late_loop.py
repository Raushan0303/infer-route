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

import pytest
import uvloop
from redis.exceptions import TimeoutError as RedisTimeoutError

from app.budget.ledger import BudgetLedger, BudgetStoreUnavailable, budget_scopes
from app.core.config import settings
from app.core.loop_lateness import LoopLateness
from app.core.redis_store import RedisBreaker, RedisUnavailable, redis_client
from app.observability.metrics import redis_late_loop_timeouts_total
from tests.core.test_redis_store import Clock, _simple_answers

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
    late(clock.now)
    breaker.admit()  # the count began again: the next test need not wait another cooldown

    quiet = RedisBreaker("late-quiet", failures=3, cooldown_s=5.0, clock=clock)
    for at in (100.0, 200.0):  # two in a minute and a half with nothing between them say little
        clock.now = start + at
        quiet.record_late_loop(TimeoutError(), clock.now, 1.0)
    assert not quiet.is_open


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
