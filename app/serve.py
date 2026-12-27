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
   INFERROUTE_GRACEFUL_SHUTDOWN_TIMEOUT_S to finish before they are cancelled;
3. the lifespan's shutdown runs (closes clients, flushes traces, stops the
   outbox replay).

A second SIGINT skips the waiting. The container's stop grace period must be
longer than steps 1 and 2 together, or SIGKILL cuts step 3 off.

`python -m app.serve --health` is the image's HEALTHCHECK: exit 0 when
/v1/health/live answers 200 on this container's port, 1 otherwise.
"""
from __future__ import annotations

import os
import socket
import sys
import urllib.error
import urllib.request
from collections.abc import Mapping
from typing import TYPE_CHECKING

import uvicorn

from app.core.config import Settings, settings

if TYPE_CHECKING:
    from fastapi import FastAPI

# Liveness, not readiness: a Postgres or Redis outage makes every instance
# unready at once, and an orchestrator that restarts unhealthy containers
# would restart them all, cutting off the requests they were serving.
HEALTH_PATH = "/v1/health/live"
HEALTH_PROBE_TIMEOUT_S = 3.0
# Addresses that mean "every interface": the health probe reaches them on loopback.
_WILDCARD_HOSTS = {"": "127.0.0.1", "0.0.0.0": "127.0.0.1", "::": "::1"}


class MoreThanOneWorker(RuntimeError):
    """WEB_CONCURRENCY asks for workers this entrypoint never starts."""


class GatewayServer(uvicorn.Server):
    """uvicorn's server, which tells the app the moment shutdown begins, so health can say so."""

    def __init__(self, config: uvicorn.Config, gateway: FastAPI) -> None:
        super().__init__(config)
        self._gateway = gateway

    async def shutdown(self, sockets: list[socket.socket] | None = None) -> None:
        # Before the drain, which uvicorn runs first thing here (timeout_lame_duck):
        # every health check from now on is a 503 while requests are still served.
        self._gateway.state.shutting_down = True
        await super().shutdown(sockets)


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
        reload=False,
        workers=1,
        timeout_lame_duck=config.shutdown_drain_s,
        timeout_graceful_shutdown=config.graceful_shutdown_timeout_s,
        forwarded_allow_ips=config.trusted_proxies or None,  # None: uvicorn's own default
        log_level="info",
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
    from app.auth.setup import check_auth_settings
    from app.main import app as gateway

    # Refuse unsafe settings before binding anything (the lifespan checks again).
    check_auth_settings(settings)
    GatewayServer(production_config(gateway), gateway).run()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
