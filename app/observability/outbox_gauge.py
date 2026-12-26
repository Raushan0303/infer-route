"""inferroute_usage_outbox_pending_bytes: how much of the bill waits on local disk for Postgres.

The outbox's counters (spooled, replayed, dropped) start again at zero with
each process, while the file outlives restarts, so "spooled - replayed" says
nothing after a deploy (OP-03, OBS-08). This gauge is measured on the disk at
each scrape instead: it is right after a restart, and it only reads file
sizes (a few stat calls), so a scrape stays cheap however long Postgres was
away.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator

from prometheus_client.core import GaugeMetricFamily
from prometheus_client.registry import REGISTRY, Collector, CollectorRegistry

from app.gateway.usage_outbox import UsageOutbox

PENDING_BYTES = "inferroute_usage_outbox_pending_bytes"
_HELP = ("Bytes of usage rows waiting in the local outbox for Postgres (above 0 for long: Postgres is refusing "
         "rows, or the replay is stuck); measured on disk at each scrape")


class OutboxGauge(Collector):
    """Reports the outbox `outbox()` returns now (tests swap the gateway's for one of their own)."""

    def __init__(self, outbox: Callable[[], UsageOutbox]):
        self._outbox = outbox

    def describe(self) -> Iterator[GaugeMetricFamily]:
        # Its name, so registering it does not measure the disk (REGISTRY would collect() to find out).
        yield GaugeMetricFamily(PENDING_BYTES, _HELP)

    def collect(self) -> Iterator[GaugeMetricFamily]:
        yield GaugeMetricFamily(PENDING_BYTES, _HELP, value=self._outbox().pending_bytes())


def register_outbox_gauge(outbox: Callable[[], UsageOutbox], registry: CollectorRegistry = REGISTRY) -> OutboxGauge:
    gauge = OutboxGauge(outbox)
    registry.register(gauge)
    return gauge
