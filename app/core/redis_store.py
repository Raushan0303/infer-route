"""The gateway's Redis clients: short timeouts, a pool that waits for a connection, and a small breaker.

A Redis that hangs (it accepts connections and never answers) used to cost
every Redis step redis-py's default 5 s socket timeout, with nothing
remembering the failure: the next step and the next request waited again
(RR-7), and the rate limit and the quota let each one through uncounted.

Here each client gets:
- connect and read timeouts of INFERROUTE_REDIS_CONNECT_TIMEOUT_S and
  INFERROUTE_REDIS_SOCKET_TIMEOUT_S;
- a BlockingConnectionPool, so a caller past its size waits for a free
  connection instead of failing (the burst that let every check through);
- a breaker: after INFERROUTE_REDIS_BREAKER_FAILURES failures in a row (a
  refused connect, a timeout, a dropped connection) it opens, and for
  INFERROUTE_REDIS_BREAKER_COOLDOWN_S every command fails at once with
  RedisUnavailable, which says how long until Redis is tried again (the
  Retry-After a refused request carries). Then one command goes through as a
  test: its answer closes the breaker, its failure opens it again.

The breaker is one per Redis server, not one per client (RedisBreakers): the
gateway's clients (the limits, the exact and semantic caches, the classifier's
cache) share one server unless INFERROUTE_LEDGER_REDIS_URL names another, and
a server that hangs hangs for all of them. With a breaker each, a request met
each client's breaker shut in turn: the first request on a hung Redis waited
five timeouts (the rate limit, the quota, the cache read, the cache write, the
quota's settle), and the next waited again for the cache's breaker to open
(SK-P21-2). Shared, the failures add up wherever they happen: a request waits
at most INFERROUTE_REDIS_BREAKER_FAILURES timeouts, and once the breaker is
open no client of that server waits. Each client keeps its own pool, so cache
traffic still cannot take the connections a cap is checked with (PERF-06).

An error reply from Redis (NOSCRIPT, a script error, a wrong type) is an
answer: Redis is up, so it never counts against the breaker.
"""
import asyncio
import logging
import math
import time
from collections.abc import Callable

import redis.asyncio as aioredis
from redis.asyncio.connection import BlockingConnectionPool, parse_url
from redis.exceptions import ConnectionError as RedisConnectionError
from redis.exceptions import TimeoutError as RedisTimeoutError

from app.core.config import settings
from app.observability.metrics import redis_breaker_open

logger = logging.getLogger("inferroute")

# What says Redis did not answer, as opposed to answering with an error.
_NO_ANSWER = (RedisConnectionError, RedisTimeoutError, OSError, asyncio.TimeoutError)


class RedisUnavailable(RedisConnectionError):
    """The client's breaker is open: Redis is not asked until `retry_after_s` has passed."""

    def __init__(self, client_name: str, retry_after_s: float):
        super().__init__(f"Redis ({client_name}) is not answering; next try in {retry_after_s:.1f}s")
        self.retry_after_s = retry_after_s


def retry_after_s(error: BaseException) -> int:
    """Whole seconds a caller refused for `error` should wait: the breaker's cooldown left, else 1."""
    seconds = getattr(error, "retry_after_s", None)
    return max(1, math.ceil(seconds)) if seconds else 1


class RedisBreaker:
    """Opens after `failures` failures in a row; lets one test command through after `cooldown_s`."""

    def __init__(self, name: str, *, failures: int, cooldown_s: float,
                 clock: Callable[[], float] = time.monotonic):
        self._clients = [name]  # the label of each client that reports here, on inferroute_redis_breaker_open
        self._threshold = failures
        self._cooldown_s = cooldown_s
        self._clock = clock
        self._failures = 0
        self._open_until: float | None = None  # None: closed
        self._test_started_at: float | None = None  # a test command is out (half-open)

    @property
    def name(self) -> str:
        return ", ".join(self._clients)

    def serve(self, client_name: str) -> None:
        """Count `client_name`'s commands here too: it is another client of the same Redis server."""
        if client_name not in self._clients:
            self._clients.append(client_name)
        redis_breaker_open.labels(client=client_name).set(1 if self.is_open else 0)

    def _show(self, is_open: bool) -> None:
        for client in self._clients:
            redis_breaker_open.labels(client=client).set(1 if is_open else 0)

    @property
    def is_open(self) -> bool:
        return self._open_until is not None

    def admit(self) -> None:
        """Raise RedisUnavailable while open; past the cooldown, let one test command through at a time."""
        if self._open_until is None:
            return
        now = self._clock()
        if now < self._open_until:
            raise RedisUnavailable(self.name, self._open_until - now)
        # A test command that never reported (its caller was cancelled) frees the slot after a cooldown.
        if self._test_started_at is not None and now - self._test_started_at < self._cooldown_s:
            raise RedisUnavailable(self.name, self._cooldown_s - (now - self._test_started_at))
        self._test_started_at = now

    def record_success(self) -> None:
        self._failures = 0
        if self._open_until is not None:
            logger.info("Redis (%s) answers again: breaker closed", self.name)
            self._show(False)
        self._open_until = self._test_started_at = None

    def record_failure(self, error: BaseException) -> None:
        self._failures += 1
        half_open = self._open_until is not None
        if not half_open and self._failures < self._threshold:
            return
        if not half_open:
            logger.error("Redis (%s) failed %d times in a row (%s: %s): breaker open, commands fail at once "
                         "for %.1fs", self.name, self._failures, type(error).__name__, error, self._cooldown_s)
            self._show(True)
        self._open_until = self._clock() + self._cooldown_s
        self._test_started_at = None


class _BreakerConnection:
    """Mixed into the connection class the URL picks (TCP, TLS or Unix socket): reports to the pool's breaker.

    One failed command is one failure. A connect runs the handshake (HELLO,
    AUTH, SELECT) through send_packed_command and read_response, so a
    handshake that times out passes through two of these methods with the
    same exception: it is counted where it is first seen, and only there.
    """

    breaker: RedisBreaker

    def _record_failure(self, error: BaseException) -> None:
        if getattr(error, "_breaker_counted", False):
            return
        error._breaker_counted = True  # type: ignore[attr-defined]
        self.breaker.record_failure(error)

    async def connect_check_health(self, *args, **kwargs):
        try:
            return await super().connect_check_health(*args, **kwargs)  # type: ignore[misc]
        except _NO_ANSWER as e:
            self._record_failure(e)
            raise

    async def send_packed_command(self, *args, **kwargs):
        try:
            return await super().send_packed_command(*args, **kwargs)  # type: ignore[misc]
        except _NO_ANSWER as e:
            self._record_failure(e)
            raise

    async def read_response(self, *args, **kwargs):
        try:
            response = await super().read_response(*args, **kwargs)  # type: ignore[misc]
        except _NO_ANSWER as e:
            self._record_failure(e)
            raise
        self.breaker.record_success()  # an error reply raises ResponseError here, also an answer
        return response


def _reporting(connection_class: type) -> type:
    return type(f"Breaker{connection_class.__name__}", (_BreakerConnection, connection_class), {})


class BreakerConnectionPool(BlockingConnectionPool):
    """A pool that waits for a free connection and refuses at once while its breaker is open."""

    def __init__(self, *, breaker: RedisBreaker, connection_class: type = aioredis.Connection, **kwargs):
        super().__init__(connection_class=_reporting(connection_class), **kwargs)
        self.breaker = breaker

    def make_connection(self):
        connection = super().make_connection()
        connection.breaker = self.breaker
        return connection

    async def get_connection(self, *args, **kwargs):
        self.breaker.admit()
        return await super().get_connection(*args, **kwargs)


def _server(url: str) -> tuple:
    """Which Redis server `url` reaches: its Unix socket, or its host and port (the database and user aside)."""
    kwargs = parse_url(url)
    if kwargs.get("path"):
        return ("unix", kwargs["path"])
    return (kwargs.get("host") or "localhost", kwargs.get("port") or 6379)


class RedisBreakers:
    """One breaker for each Redis server, shared by every client built with this registry.

    The gateway makes one at startup (app/main.py) and builds all its clients
    with it. A registry is not global: each one starts with every breaker
    shut, so two apps in one process (or two tests) never see each other's.
    """

    def __init__(self) -> None:
        self._by_server: dict[tuple, RedisBreaker] = {}

    def for_url(self, url: str, *, name: str) -> RedisBreaker:
        """The breaker for the server `url` reaches, with `name` among the clients it reports for."""
        server = _server(url)
        breaker = self._by_server.get(server)
        if breaker is None:
            breaker = self._by_server[server] = RedisBreaker(
                name, failures=settings.redis_breaker_failures, cooldown_s=settings.redis_breaker_cooldown_s)
        breaker.serve(name)
        return breaker


def redis_client(url: str, *, name: str, breakers: RedisBreakers | None = None) -> aioredis.Redis:
    """A client for `url` with the gateway's timeouts, waiting pool and breaker. `name` labels its breaker.

    With `breakers`, the client shares the breaker of every other client of
    the same Redis server built with it; without, it has a breaker of its own.
    """
    if breakers is None:
        breaker = RedisBreaker(name, failures=settings.redis_breaker_failures,
                               cooldown_s=settings.redis_breaker_cooldown_s)
        breaker.serve(name)
    else:
        breaker = breakers.for_url(url, name=name)
    pool = BreakerConnectionPool.from_url(
        url, breaker=breaker, max_connections=settings.redis_max_connections,
        timeout=settings.redis_pool_timeout_s, socket_timeout=settings.redis_socket_timeout_s,
        socket_connect_timeout=settings.redis_connect_timeout_s, decode_responses=True)
    return aioredis.Redis.from_pool(pool)  # the client owns the pool: aclose() closes its connections
