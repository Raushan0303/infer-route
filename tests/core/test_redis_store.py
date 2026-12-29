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
from prometheus_client import REGISTRY
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import ResponseError
from redis.exceptions import TimeoutError as RedisTimeoutError

from app.budget.ledger import BudgetLedger, BudgetStoreUnavailable, budget_scopes
from app.core.config import settings
from app.core.redis_store import RedisBreaker, RedisBreakers, RedisUnavailable, redis_client, retry_after_s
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
    assert str(refused.value) == "Redis (test) is not answering; next try in 5.0s"
    clock.now += 4.2
    with pytest.raises(RedisUnavailable) as refused:
        breaker.admit()
    assert retry_after_s(refused.value) == 1  # 0.8 s left, rounded up


def test_a_redis_error_that_names_no_wait_is_worth_a_second():
    assert retry_after_s(ConnectionError("refused")) == 1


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


# One breaker per Redis server (SK-P21-2). The gateway's clients (the limits, the caches, the classifier's cache)
# share one Redis unless INFERROUTE_LEDGER_REDIS_URL names another. With a breaker each, a request on a hung Redis
# met each breaker shut in turn: five timeouts for the first request, one more for the next.

def breaker_gauge(client: str) -> float | None:
    return REGISTRY.get_sample_value("inferroute_redis_breaker_open", {"client": client})


def test_clients_of_one_redis_server_share_its_breaker_whatever_the_database_or_the_user(quick_breaker):
    breakers = RedisBreakers()
    clients = [redis_client("redis://127.0.0.1:6399/0", name="shared-ledger", breakers=breakers),
               redis_client("redis://127.0.0.1:6399/3", name="shared-cache", breakers=breakers),
               redis_client("redis://someone:secret@127.0.0.1:6399", name="shared-classifier", breakers=breakers)]
    assert len({id(client.connection_pool.breaker) for client in clients}) == 1
    assert clients[0].connection_pool.breaker.name == "shared-ledger, shared-cache, shared-classifier"
    # Each keeps its own pool: cache traffic cannot take the connections a cap is checked with (PERF-06).
    assert len({id(client.connection_pool) for client in clients}) == 3


@pytest.mark.parametrize("url, other", [
    ("redis://127.0.0.1:6399/0", "redis://127.0.0.1:6400/0"),  # another port
    ("redis://127.0.0.1:6399/0", "redis://127.0.0.2:6399/0"),  # another host
    ("unix:///tmp/one.sock", "unix:///tmp/two.sock"),  # another socket
    ("redis://localhost/0", "redis://localhost:6380/0"),  # the default port is 6379
])
def test_clients_of_different_redis_servers_have_breakers_of_their_own(quick_breaker, url, other):
    breakers = RedisBreakers()
    one = redis_client(url, name="apart-one", breakers=breakers)
    two = redis_client(other, name="apart-two", breakers=breakers)
    assert one.connection_pool.breaker is not two.connection_pool.breaker


def test_the_default_port_is_the_same_server_as_6379_named(quick_breaker):
    breakers = RedisBreakers()
    one = redis_client("redis://localhost/0", name="port-one", breakers=breakers)
    two = redis_client("redis://localhost:6379/1", name="port-two", breakers=breakers)
    assert one.connection_pool.breaker is two.connection_pool.breaker


def test_without_a_registry_and_across_registries_no_breaker_is_shared(quick_breaker):
    url = "redis://127.0.0.1:6399/0"
    assert redis_client(url, name="alone").connection_pool.breaker is not \
        redis_client(url, name="alone").connection_pool.breaker
    assert redis_client(url, name="first", breakers=RedisBreakers()).connection_pool.breaker is not \
        redis_client(url, name="second", breakers=RedisBreakers()).connection_pool.breaker


@pytest.mark.asyncio
async def test_failures_on_one_client_open_the_breaker_for_every_client_of_that_server(hung_redis, quick_breaker):
    breakers = RedisBreakers()
    limits = redis_client(hung_redis, name="gauge-ledger", breakers=breakers)
    cache = redis_client(hung_redis, name="gauge-cache", breakers=breakers)
    try:
        with pytest.raises(RedisTimeoutError):
            await limits.get("x")
        with pytest.raises(RedisTimeoutError):
            await cache.get("x")
        assert breaker_gauge("gauge-ledger") == breaker_gauge("gauge-cache") == 0
        with pytest.raises(RedisTimeoutError):
            await cache.get("x")  # the third failure in a row, wherever it happens
        for client in (limits, cache):
            with pytest.raises(RedisUnavailable) as refused:
                await client.get("x")  # at once: no client waits on this server now
            assert "gauge-ledger, gauge-cache" in str(refused.value)
        assert breaker_gauge("gauge-ledger") == breaker_gauge("gauge-cache") == 1
        # A client that joins while the breaker is open shows it open too.
        late = redis_client(hung_redis, name="gauge-late", breakers=breakers)
        assert breaker_gauge("gauge-late") == 1
        await late.aclose()
    finally:
        await limits.aclose()
        await cache.aclose()


def test_a_client_with_a_breaker_of_its_own_shows_it_shut_from_the_start(quick_breaker):
    redis_client("redis://127.0.0.1:6399/0", name="gauge-alone")
    assert breaker_gauge("gauge-alone") == 0  # an alert on a gauge that is not there never fires


def test_an_answer_on_any_client_closes_the_shared_breaker_for_all(quick_breaker):
    breakers = RedisBreakers()
    breaker = breakers.for_url("redis://127.0.0.1:6399/0", name="close-ledger")
    assert breakers.for_url("redis://127.0.0.1:6399/1", name="close-cache") is breaker
    for _ in range(3):
        breaker.record_failure(TimeoutError("no answer"))
    assert breaker.is_open and breaker_gauge("close-ledger") == breaker_gauge("close-cache") == 1
    breaker.record_success()
    assert not breaker.is_open and breaker_gauge("close-ledger") == breaker_gauge("close-cache") == 0


def _simple_answers(data: bytes) -> bytes:
    """An answer to each command in `data`: HELLO gets the map redis-py expects, anything else +OK."""
    hello = data.count(b"HELLO")
    return b"%1\r\n$5\r\nproto\r\n:3\r\n" * hello + b"+OK\r\n" * (data.count(b"*") - hello)


async def _trickle_big(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    """A healthy Redis with one huge value: `GET big` streams for longer than any timeout here, all else is +OK."""
    try:
        while data := await reader.read(65536):
            if b"big" in data:
                writer.write(b"$100000000\r\n")
                while True:
                    writer.write(b"x" * 1000)
                    await writer.drain()
                    await asyncio.sleep(0.02)
            writer.write(_simple_answers(data))
    except (ConnectionError, asyncio.CancelledError):
        pass
    finally:
        writer.close()


@pytest.mark.asyncio
async def test_a_reply_still_arriving_at_its_timeout_does_not_open_the_limits_breaker(quick_breaker):
    # RC2-P21-1: the semantic cache reads a tenant's whole index in one MGET. On a healthy Redis three such reads
    # outlasted the timeout, opened the breaker the limits share, and capped tenants got 503 for a cooldown.
    server = await asyncio.start_server(_trickle_big, "127.0.0.1", 0)
    url = f"redis://127.0.0.1:{server.sockets[0].getsockname()[1]}/0"
    breakers = RedisBreakers()
    cache = redis_client(url, name="big-cache", breakers=breakers)
    ledger = redis_client(url, name="big-ledger", breakers=breakers)
    try:
        for _ in range(settings.redis_breaker_failures + 1):
            with pytest.raises(RedisTimeoutError):  # the command itself still fails
                await cache.get("big")
        assert not ledger.connection_pool.breaker.is_open
        assert await ledger.get("small") is not None
    finally:
        await cache.aclose()
        await ledger.aclose()
        server.close()


@pytest.mark.asyncio
async def test_a_reply_still_arriving_at_its_timeout_counts_as_an_answer(quick_breaker):
    server = await asyncio.start_server(_trickle_big, "127.0.0.1", 0)
    client = redis_client(f"redis://127.0.0.1:{server.sockets[0].getsockname()[1]}/0", name="big-answer")
    breaker = client.connection_pool.breaker
    try:
        for _ in range(3):
            for _ in range(settings.redis_breaker_failures - 1):
                breaker.record_failure(TimeoutError("no answer"))
            with pytest.raises(RedisTimeoutError):
                await client.get("big")
            assert not breaker.is_open  # the failures before it were not in a row with those after
    finally:
        await client.aclose()
        server.close()


@pytest.mark.asyncio
async def test_an_ordinary_answer_closes_the_breaker_and_ends_a_row_of_failures(quick_breaker):
    server = await asyncio.start_server(_trickle_big, "127.0.0.1", 0)
    client = redis_client(f"redis://127.0.0.1:{server.sockets[0].getsockname()[1]}/0", name="ordinary")
    breaker = client.connection_pool.breaker
    try:
        for _ in range(3):
            for _ in range(settings.redis_breaker_failures - 1):
                breaker.record_failure(TimeoutError("no answer"))
            assert await client.get("small") == "OK"  # text, as every caller expects it, not bytes
        assert not breaker.is_open
        for _ in range(settings.redis_breaker_failures):
            breaker.record_failure(TimeoutError("no answer"))
        breaker._open_until = breaker._clock()  # the cooldown is over
        await client.get("small")
        assert not breaker.is_open
    finally:
        await client.aclose()
        server.close()


@pytest.mark.asyncio
async def test_a_connection_that_has_served_thousands_of_commands_still_serves(quick_breaker):
    # What arrives is counted by a wrapper on the socket's reader: one, not another around it for each command.
    server = await asyncio.start_server(_trickle_big, "127.0.0.1", 0)
    client = redis_client(f"redis://127.0.0.1:{server.sockets[0].getsockname()[1]}/0", name="long-lived")
    try:
        for _ in range(1500):
            await client.get("small")
        assert len(client.connection_pool._available_connections) == 1
    finally:
        await client.aclose()
        server.close()


async def _begins_to_greet(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        while await reader.read(65536):
            writer.write(b"%1\r\n$5\r\npro")  # the start of a reply to HELLO
    except (ConnectionError, asyncio.CancelledError):
        pass
    finally:
        writer.close()


@pytest.mark.asyncio
async def test_a_greeting_still_arriving_at_its_timeout_does_not_open_the_breaker(quick_breaker):
    server = await asyncio.start_server(_begins_to_greet, "127.0.0.1", 0)
    client = redis_client(f"redis://127.0.0.1:{server.sockets[0].getsockname()[1]}/0", name="slow-greeting")
    try:
        for _ in range(settings.redis_breaker_failures + 1):
            with pytest.raises(RedisTimeoutError):
                await client.get("k")
        assert not client.connection_pool.breaker.is_open
    finally:
        await client.aclose()
        server.close()


async def _stops_reading(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    """Answers the handshake, then hangs without reading: a large command cannot even be sent."""
    try:
        while data := await reader.read(65536):
            if b"SET\r\n" in data:
                await asyncio.sleep(3600)
            writer.write(_simple_answers(data))
    except (ConnectionError, asyncio.CancelledError):
        pass
    finally:
        writer.close()


@pytest.mark.asyncio
async def test_a_redis_that_takes_no_more_of_a_large_command_opens_the_breaker(quick_breaker):
    # A cached answer of some megabytes: the wait is in the send, and no reply is ever read.
    server = await asyncio.start_server(_stops_reading, "127.0.0.1", 0)
    client = redis_client(f"redis://127.0.0.1:{server.sockets[0].getsockname()[1]}/0", name="stops-reading")
    try:
        tries = 0
        while not client.connection_pool.breaker.is_open and tries < 40:  # on a busy machine some find the loop late
            with pytest.raises(RedisTimeoutError, match="writing"):
                await client.set("k", "x" * 20_000_000)
            tries += 1
        assert client.connection_pool.breaker.is_open and tries >= settings.redis_breaker_failures
    finally:
        await client.aclose()
        server.close()


async def _silent_after_the_handshake(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        while data := await reader.read(65536):
            if b"GET" not in data:
                writer.write(_simple_answers(data))
    except (ConnectionError, asyncio.CancelledError):
        pass
    finally:
        writer.close()


@pytest.mark.asyncio
async def test_a_redis_that_answers_only_the_handshake_still_opens_the_breaker(quick_breaker):
    # The handshake's replies are not the command's: a Redis that hangs right after a connect does not answer.
    server = await asyncio.start_server(_silent_after_the_handshake, "127.0.0.1", 0)
    client = redis_client(f"redis://127.0.0.1:{server.sockets[0].getsockname()[1]}/0", name="after-handshake")
    try:
        for _ in range(settings.redis_breaker_failures):
            with pytest.raises(RedisTimeoutError):
                await client.get("k")
        assert client.connection_pool.breaker.is_open
    finally:
        await client.aclose()
        server.close()


@pytest.mark.asyncio
async def test_a_wait_the_caller_set_itself_is_not_cut_at_the_socket_timeout(quick_breaker):
    # As a subscription's: redis-py answers None when it ends, and keeps the connection.
    server = await asyncio.start_server(_silent_after_the_handshake, "127.0.0.1", 0)
    client = redis_client(f"redis://127.0.0.1:{server.sockets[0].getsockname()[1]}/0", name="own-wait")
    connection = client.connection_pool.make_connection()
    try:
        await connection.connect()
        await connection.send_command("GET", "k")
        assert await connection.read_response(timeout=0.5) is None
        assert connection.is_connected
    finally:
        await connection.disconnect()
        await client.aclose()
        server.close()


async def _greets_then_errors(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    try:
        while data := await reader.read(65536):
            writer.write(b"-NOSCRIPT No matching script\r\n" if b"GET" in data else _simple_answers(data))
    except (ConnectionError, asyncio.CancelledError):
        pass
    finally:
        writer.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("answers", [_greets_then_errors, _always_errors])  # the command refused; the handshake refused
async def test_after_the_cooldown_an_error_reply_closes_the_breaker(quick_breaker, answers):
    # A restarted Redis answers the first script call NOSCRIPT, and the client then loads the script. Were that
    # answer not counted, the load would be refused: the test slot would still be taken.
    server = await asyncio.start_server(answers, "127.0.0.1", 0)
    client = redis_client(f"redis://127.0.0.1:{server.sockets[0].getsockname()[1]}/0", name="error-after-cooldown")
    breaker = client.connection_pool.breaker
    try:
        for _ in range(settings.redis_breaker_failures):
            breaker.record_failure(TimeoutError("no answer"))
        breaker._open_until = breaker._clock()  # the cooldown is over
        with pytest.raises(ResponseError):
            await client.get("k")
        assert not breaker.is_open
        with pytest.raises(ResponseError):  # Redis is asked again at once
            await client.get("k")
    finally:
        await client.aclose()
        server.close()
