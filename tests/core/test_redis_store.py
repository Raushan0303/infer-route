"""The gateway's Redis clients: short timeouts, and a breaker that stops asking a Redis that does not answer.

A Redis that accepts connections and never answers (hung, or a network that
drops replies) cost every Redis step redis-py's default 5 s socket timeout,
and nothing remembered it: probe_hung.py waited 15 s for three rate-limit
checks at rpm=1, let all three through, and did the same for the quota (RR-7).
The servers here listen on loopback only: one that never answers, and one
that answers every command with an error.
"""
import asyncio
import socket
import time

import pytest
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import ResponseError
from redis.exceptions import TimeoutError as RedisTimeoutError

from app.budget.ledger import BudgetLedger, BudgetStoreUnavailable, budget_scopes
from app.core.config import settings
from app.core.redis_store import RedisBreaker, RedisUnavailable, redis_client, retry_after_s
from app.ratelimit.outage import LimitsUnavailable
from app.ratelimit.quota import QuotaEnforcer
from app.ratelimit.token_bucket import BucketSize, TokenBucketRateLimiter


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def test_the_breaker_opens_after_its_failures_and_refuses_until_its_cooldown_ends():
    clock = Clock()
    breaker = RedisBreaker("test", failures=3, cooldown_s=5.0, clock=clock)
    for _ in range(2):
        breaker.record_failure(TimeoutError("no answer"))
        breaker.admit()  # two failures: still closed
    breaker.record_failure(TimeoutError("no answer"))
    with pytest.raises(RedisUnavailable) as refused:
        breaker.admit()
    assert refused.value.retry_after_s == 5.0 and retry_after_s(refused.value) == 5
    clock.now += 4.2
    with pytest.raises(RedisUnavailable) as refused:
        breaker.admit()
    assert retry_after_s(refused.value) == 1  # 0.8 s left, rounded up


def test_after_the_cooldown_one_test_command_goes_through_and_its_answer_decides():
    clock = Clock()
    breaker = RedisBreaker("test", failures=1, cooldown_s=5.0, clock=clock)
    breaker.record_failure(ConnectionError("refused"))
    clock.now += 5.0
    breaker.admit()  # the test command
    with pytest.raises(RedisUnavailable):
        breaker.admit()  # everyone else waits for its verdict
    breaker.record_failure(ConnectionError("refused"))  # it failed: open again, for a whole cooldown
    clock.now += 4.9
    with pytest.raises(RedisUnavailable):
        breaker.admit()
    clock.now += 0.1
    breaker.admit()
    breaker.record_success()  # it answered: closed
    breaker.admit()
    breaker.admit()
    assert not breaker.is_open


def test_a_test_command_that_never_reports_frees_its_slot_after_a_cooldown():
    clock = Clock()
    breaker = RedisBreaker("test", failures=1, cooldown_s=5.0, clock=clock)
    breaker.record_failure(ConnectionError("refused"))
    clock.now += 5.0
    breaker.admit()  # its caller is cancelled: no verdict ever comes
    clock.now += 5.0
    breaker.admit()  # a new test command


def test_a_failure_while_closed_is_forgotten_after_an_answer():
    breaker = RedisBreaker("test", failures=2, cooldown_s=5.0, clock=Clock())
    for _ in range(5):
        breaker.record_failure(TimeoutError("no answer"))
        breaker.record_success()
    breaker.admit()  # never two in a row


@pytest.fixture
def hung_redis():
    """A Redis that accepts connections (the kernel's backlog does) and never answers."""
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(64)
    yield f"redis://127.0.0.1:{server.getsockname()[1]}/0"
    server.close()


@pytest.fixture
def quick_breaker(monkeypatch):
    monkeypatch.setattr(settings, "redis_socket_timeout_s", 0.2)
    monkeypatch.setattr(settings, "redis_connect_timeout_s", 0.2)
    monkeypatch.setattr(settings, "redis_breaker_failures", 3)
    monkeypatch.setattr(settings, "redis_breaker_cooldown_s", 30.0)


def test_each_client_takes_its_timeouts_from_the_settings(monkeypatch):
    monkeypatch.setattr(settings, "redis_socket_timeout_s", 0.7)
    monkeypatch.setattr(settings, "redis_connect_timeout_s", 0.3)
    client = redis_client("redis://127.0.0.1:1/0", name="test")
    kwargs = client.connection_pool.connection_kwargs
    assert (kwargs["socket_timeout"], kwargs["socket_connect_timeout"]) == (0.7, 0.3)


@pytest.mark.asyncio
async def test_one_command_that_times_out_on_a_hung_redis_is_one_failure(hung_redis, quick_breaker):
    # A connect's handshake times out in read_response, and the same error leaves connect_check_health:
    # it used to count twice, so a breaker set to 3 failures opened after 2 commands (SK7-05).
    client = redis_client(hung_redis, name="test-count")
    breaker = client.connection_pool.breaker
    try:
        for _ in range(2):
            with pytest.raises(RedisTimeoutError):
                await client.get("x")
        assert not breaker.is_open
        with pytest.raises(RedisTimeoutError):
            await client.get("x")
        assert breaker.is_open
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_a_hung_redis_costs_a_few_timeouts_then_every_limit_answers_at_once_and_holds(hung_redis,
                                                                                             quick_breaker):
    client = redis_client(hung_redis, name="test-hung")
    limiter, quota, ledger = TokenBucketRateLimiter(client), QuotaEnforcer(client), BudgetLedger(client)
    one_per_hour = BucketSize(capacity=1, refill_per_s=1 / 3600)
    try:
        started = time.monotonic()
        results = [await limiter.check("t-hung", size=one_per_hour) for _ in range(10)]
        rate_s = time.monotonic() - started
        # Three timeouts open the breaker; the other seven are refused by it at once.
        assert rate_s < 3 * 0.2 + 0.5, rate_s
        # The rpm=1 limit holds, counted in this process: one call in, nine refused.
        assert [r.allowed for r in results] == [True] + [False] * 9
        assert all(r.counted_locally for r in results)

        started = time.monotonic()
        with pytest.raises(LimitsUnavailable) as refused:
            await quota.reserve("t-hung", 100, daily_limit=1000, monthly_limit=1000)
        assert time.monotonic() - started < 0.1
        assert 29 <= refused.value.retry_after_s <= 30  # the breaker's cooldown left

        scopes = budget_scopes("t-hung", None, tenant_monthly_usd=1.0, tenant_daily_usd=None)
        with pytest.raises(BudgetStoreUnavailable) as unavailable:
            await ledger.reserve(scopes, 0.10)
        assert 29 <= unavailable.value.retry_after_s <= 30
    finally:
        await client.aclose()


async def _always_errors(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    """Answers every RESP command with an error reply."""
    try:
        while line := await reader.readline():
            if line.startswith(b"*"):
                for _ in range(int(line[1:])):
                    await reader.readline()  # $<length>
                    await reader.readline()  # the argument
                writer.write(b"-ERR not today\r\n")
                await writer.drain()
    finally:
        writer.close()


@pytest.mark.asyncio
async def test_an_error_reply_is_an_answer_and_never_opens_the_breaker(quick_breaker):
    server = await asyncio.start_server(_always_errors, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    client = redis_client(f"redis://127.0.0.1:{port}/0", name="test-errors")
    try:
        for _ in range(5):
            with pytest.raises(ResponseError):
                await client.get("anything")
        assert not client.connection_pool.breaker.is_open
    finally:
        await client.aclose()
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
async def test_a_redis_that_is_down_opens_the_breaker_and_its_refusals_wait_out_the_cooldown(quick_breaker):
    client = redis_client("redis://127.0.0.1:1/0", name="test-down")
    try:
        for _ in range(3):
            with pytest.raises(RedisConnectionError) as failed:
                await client.get("anything")
            assert not isinstance(failed.value, RedisUnavailable)  # Redis was asked
        with pytest.raises(RedisUnavailable):
            await client.get("anything")
    finally:
        await client.aclose()
