"""The production entrypoint: `python -m app.serve` (the image's CMD).

One uvicorn process with no reloader. Scale by running more containers, not
more workers: Prometheus's registry, the circuit breakers and the in-memory
caches each live in one process, so with several workers every scrape reads
one of them at random (counters jump, rate() breaks) and each worker trips
its own breakers. server.py stays for development only: it reloads on every
file change and waits forever for open requests on shutdown.

On SIGTERM (what `docker stop` and Kubernetes send):

1. /v1/health/live and /v1/health/ready (and /v1/health) answer 503
   "shutting_down" at once, and for INFERROUTE_SHUTDOWN_DRAIN_S requests are
   still served while each kept-alive connection is closed after its next
   reply, so a load balancer still routing here sees the flip and moves away
   without a refused connection;
2. the listener closes, and requests in flight get up to
   INFERROUTE_GRACEFUL_SHUTDOWN_TIMEOUT_S to finish;
3. the gateway ends the calls still running (app/core/open_calls.py): each
   caller gets a reply that says whether it was billed, and so whether to
   send it again. They have ENDING_S for that and for their books; what is
   left then, uvicorn cancels;
4. the lifespan's shutdown runs (closes clients, flushes traces, stops the
   outbox replay).

A second SIGINT goes to step 3 at once, and skips step 4: the usage rows are
on disk, and the next start writes them. A second SIGTERM changes nothing.
The container's stop grace period must be longer than the steps together
(OPERATIONS.md, "Stop grace period"), or SIGKILL cuts the last ones off.

`python -m app.serve --health` is the image's HEALTHCHECK: exit 0 when
/v1/health/live answers 200 on this container's port, 1 otherwise.
"""
from __future__ import annotations

import asyncio
import logging
import os
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Mapping
from typing import TYPE_CHECKING

import uvicorn
from uvicorn.protocols.http.httptools_impl import HttpToolsProtocol

from app.core.config import Settings, settings
from app.core.open_calls import OpenCalls
from app.gateway.reply import TimedReplies

if TYPE_CHECKING:
    from fastapi import FastAPI

logger = logging.getLogger("inferroute")

# From the end of the calls' time until uvicorn cancels what is left: a call ended has its reply to send, its hold to
# settle and its usage row to write, which takes milliseconds while the stores answer.
ENDING_S = 5
# And from the last step until the process is ended whatever still runs: a task that ignores its cancel, or a thread.
LEAVE_WITHIN_S = 10.0

# Liveness, not readiness: a Postgres or Redis outage makes every instance
# unready at once, and an orchestrator that restarts unhealthy containers
# would restart them all, cutting off the requests they were serving.
HEALTH_PATH = "/v1/health/live"
HEALTH_PROBE_TIMEOUT_S = 3.0
# Addresses that mean "every interface": the health probe reaches them on loopback.
_WILDCARD_HOSTS = {"": "127.0.0.1", "0.0.0.0": "127.0.0.1", "::": "::1"}


# What a request may send that is no body: its address and headers, and what may follow a body sent in chunks. As much as
# uvicorn allows with its other parser, h11, and many times what proxies let through (nginx 32 KiB).
MAX_HEAD_BYTES = 64 * 1024
# Each header takes some 100 bytes of memory more than it was sent as. Apache and gunicorn take 100 of them.
MAX_HEADERS = 200
# Requests a client may send on one connection ahead of their replies. Hardly any client sends one.
MAX_REQUESTS_AHEAD = 16


class MoreThanOneWorker(RuntimeError):
    """WEB_CONCURRENCY asks for workers this entrypoint never starts."""


class GatewayConnection(HttpToolsProtocol):
    """uvicorn's own choice of protocol, with what it leaves out. It holds whatever a client sends before the gateway
    has a request to look at, so this needs no key: 50 MB of headers were 0.5 to 2.4 GB of memory, and 37 MB of small
    requests sent ahead on 20 connections 3 GB (SEC-R6-1, the walk).

    And it times a client that leaves its replies unread: how much of them it has not taken yet is seen here alone.
    """

    def connection_made(self, transport: asyncio.Transport) -> None:  # type: ignore[override]
        super().connection_made(transport)
        self.app = self._replies = TimedReplies(self.app, transport)
        self._head_bytes = 0

    def connection_lost(self, exc: Exception | None) -> None:
        super().connection_lost(exc)
        self._replies.end_patience()

    def data_received(self, data: bytes) -> None:
        self._head_bytes += len(data)
        super().data_received(data)
        if self._head_bytes > MAX_HEAD_BYTES and not self.transport.is_closing():
            self.logger.warning("Request headers are too large.")
            self.send_400_response("Request headers are too large.")

    def on_header(self, name: bytes, value: bytes) -> None:
        if len(self.headers) >= MAX_HEADERS:
            raise ValueError("too many headers")  # uvicorn answers 400 and closes the connection
        super().on_header(name, value)

    def on_headers_complete(self) -> None:
        self._head_bytes = 0
        if len(self.pipeline) >= MAX_REQUESTS_AHEAD:
            raise ValueError("too many requests ahead of their replies")  # the same
        super().on_headers_complete()

    def on_body(self, body: bytes) -> None:
        self._head_bytes = 0
        super().on_body(body)

    def send_400_response(self, msg: str) -> None:
        """uvicorn's, where the client reads it as the answer to what was wrong. While an earlier request has no reply yet,
        or half of one, it would be read as that: the connection is only closed then."""
        last = self.cycle
        if last is None or last.response_complete or not (last.response_started or self.pipeline) and last.more_body:
            super().send_400_response(msg)
        else:
            self.transport.close()


class GatewayServer(uvicorn.Server):
    """uvicorn's server, which tells the app the moment shutdown begins, and ends the calls that outlast it."""

    def __init__(self, config: uvicorn.Config, gateway: FastAPI, *, calls_get_s: float,
                 leave_within_s: float | None = None) -> None:
        super().__init__(config)
        self._gateway = gateway
        self._calls_get_s = calls_get_s  # after the drain
        self._leave_within_s = leave_within_s  # None: never (a test's server runs in the test's process)

    async def shutdown(self, sockets: list[socket.socket] | None = None) -> None:
        # Before the drain, which uvicorn runs first thing here (timeout_lame_duck):
        # every health check from now on is a 503 while requests are still served.
        self._gateway.state.shutting_down = True
        calls: OpenCalls = self._gateway.state.open_calls
        ending = asyncio.create_task(self._end_calls(calls))
        await super().shutdown(sockets)
        ending.cancel()
        if self.force_exit:  # uvicorn waited for nothing: the calls' replies and books are still being written
            calls.end()
            try:
                async with asyncio.timeout(ENDING_S):
                    await calls.finished()
            except TimeoutError:
                logger.warning("Calls still open %d s after a second SIGINT ended them, leaving", ENDING_S)
            _write_the_log_out()  # the lifespan's end, which does it in any other stop, is skipped too
        if self._leave_within_s is not None:
            _leave_within(self._leave_within_s)

    async def _end_calls(self, calls: OpenCalls) -> None:
        """Once the calls' time is over, or a second SIGINT came: end those still running."""
        until = time.monotonic() + self.config.timeout_lame_duck + self._calls_get_s
        while time.monotonic() < until and not self.force_exit:  # noqa: ASYNC110 - a signal handler sets it
            await asyncio.sleep(0.05)
        ended = calls.end()
        if ended:
            logger.warning("Ended %d calls still running when the stop's time for them was over (%g s after the "
                           "drain): each caller is told whether it was billed", ended, self._calls_get_s)


def _write_the_log_out() -> None:
    from app.observability.log_writer import writer  # here: --health loads this module, and has no log
    writer.end()


def _leave_within(seconds: float) -> None:
    """End the process in `seconds` if it has not ended by then. asyncio.run waits for every task and thread, and one
    that ignores its cancel would hold the stop until the container's SIGKILL."""
    def leave() -> None:
        logger.error("Something still runs %g s after the last step of the stop: leaving without it", seconds)
        _write_the_log_out()
        os._exit(1)

    timer = threading.Timer(seconds, leave)
    timer.daemon = True
    timer.start()


def refuse_more_than_one_worker(environ: Mapping[str, str]) -> None:
    """uvicorn's CLI reads WEB_CONCURRENCY as a worker count; here it would be ignored in silence."""
    requested = environ.get("WEB_CONCURRENCY", "").strip()
    if requested and requested != "1":
        raise MoreThanOneWorker(
            f"WEB_CONCURRENCY={requested}: the gateway runs one process per container (metrics, breakers and "
            "caches are per process). Unset it, and run more containers to scale")


def production_config(gateway: FastAPI, config: Settings = settings) -> uvicorn.Config:
    """uvicorn's settings for production: no reloader, one worker, bounded shutdown."""
    return uvicorn.Config(
        gateway,
        host=config.gateway_host,
        port=config.gateway_port,
        http=GatewayConnection,
        reload=False,
        workers=1,
        timeout_lame_duck=config.shutdown_drain_s,
        timeout_graceful_shutdown=config.graceful_shutdown_timeout_s + ENDING_S,  # GatewayServer ends them first
        forwarded_allow_ips=config.trusted_proxies or None,  # None: uvicorn's own default
        log_level="info",
        log_config=None,  # uvicorn's would write to stderr itself: main() has set the log up
    )


def health_url(config: Settings = settings) -> str:
    host = _WILDCARD_HOSTS.get(config.gateway_host, config.gateway_host)
    if ":" in host:
        host = f"[{host}]"
    return f"http://{host}:{config.gateway_port}{HEALTH_PATH}"


def probe_health(config: Settings = settings) -> int:
    """0 when this gateway's liveness answers 200, else 1: a 503 while shutting down, no answer, a timeout."""
    # No proxy: an HTTP_PROXY in the container's environment must not carry a loopback probe elsewhere.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(health_url(config), timeout=HEALTH_PROBE_TIMEOUT_S) as reply:
            return 0 if reply.status == 200 else 1
    except urllib.error.HTTPError as error:  # a 503 while shutting down; it holds the reply open
        with error:
            return 1
    except (urllib.error.URLError, OSError):
        return 1


def main(argv: list[str]) -> int:
    if argv == ["--health"]:
        return probe_health()
    if argv:
        print(f"usage: python -m app.serve [--health] (got {' '.join(argv)!r})", file=sys.stderr)
        return 2
    refuse_more_than_one_worker(os.environ)
    # Imported here, not at the top: the health probe runs every few seconds
    # and needs only the settings, not the whole app.
    from app.observability.logs import configure_logging, log_crashes

    # From the first line on, and a crash's too: nothing waits for whoever reads the log (app/observability/log_writer.py).
    configure_logging(settings.log_level, settings.log_format)
    log_crashes()
    from app.auth.setup import check_auth_settings
    from app.main import app as gateway

    # Refuse unsafe settings before binding anything (the lifespan checks again).
    check_auth_settings(settings)
    GatewayServer(production_config(gateway), gateway, calls_get_s=settings.graceful_shutdown_timeout_s,
                  leave_within_s=LEAVE_WITHIN_S).run()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
