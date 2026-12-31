"""How much of the bill waits on local disk for Postgres, and since when.

- inferroute_usage_outbox_pending_bytes: the size of the rows that wait.
- inferroute_usage_outbox_oldest_row_age_seconds: how long the oldest of
  them has waited. Every usage row goes through the outbox
  (app/gateway/routes.py UsageWriter), so a busy gateway nearly always has
  some bytes there; what tells a stuck outbox from a busy one is this age.
- inferroute_usage_outbox_free_bytes: what its volume has left. The row that
  finds neither room there nor a Postgres that takes it is lost, and on one
  host the two share a disk (RUN-R5). 0 when the volume cannot be asked: it
  takes no row either, and a series that is missing pages nobody.
- inferroute_usage_outbox_writable: 1 while a row can be kept there and every one left there can be read.
  0 when the folder or the outbox cannot be written, or the disk refused the last row and still does: the start
  refuses such a folder, and this is for one that changes later, which showed only once a row was lost
  (RUN5-1a). Also 0 when a file that an earlier process left cannot be read: its rows are in no other
  series, but for their size, and are not billed.
- inferroute_usage_outbox_min_free_bytes: the setting, below which rows that
  wait make the instance not ready. The alert reads it, so a small volume needs
  its number changed in one place.

The outbox's counters (spooled, replayed, dropped) start again at zero with
each process, while the files outlive restarts, so "spooled - replayed" says
nothing after a deploy (OP-03, OBS-08). These are measured on the disk at
each scrape instead: they are right after a restart, and while the writer
itself is stuck (a gauge the writer set would keep its last value). A scrape
reads file sizes and one line of each file, so it stays cheap however long
Postgres was away.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
from datetime import datetime, timezone

from prometheus_client.core import GaugeMetricFamily
from prometheus_client.registry import REGISTRY, Collector, CollectorRegistry

from app.core.config import settings
from app.gateway.usage_outbox import UsageOutbox, free_bytes

PENDING_BYTES = "inferroute_usage_outbox_pending_bytes"
OLDEST_ROW_AGE = "inferroute_usage_outbox_oldest_row_age_seconds"
FREE_BYTES = "inferroute_usage_outbox_free_bytes"
MIN_FREE_BYTES = "inferroute_usage_outbox_min_free_bytes"
WRITABLE = "inferroute_usage_outbox_writable"
_PENDING_HELP = "Bytes of usage rows waiting in the local outbox for Postgres; measured on disk at each scrape"
_AGE_HELP = ("Age of the oldest usage row waiting in the local outbox, 0 when none waits (minutes: Postgres is refusing "
             "rows, or the writer is stuck); measured on disk at each scrape")
_FREE_HELP = "Bytes left on the volume of the local outbox, 0 when it cannot be asked; measured at each scrape"
_MIN_FREE_HELP = "Bytes the outbox's volume must have left (INFERROUTE_USAGE_OUTBOX_MIN_FREE_BYTES)"

_WRITABLE_HELP = ("1 while the local outbox can keep a usage row and read those left in it, 0 when its folder or a file in it "
                  "cannot be written or read; asked at each scrape")


class OutboxGauge(Collector):
    """Reports the outbox `outbox()` returns now (tests swap the gateway's for one of their own)."""

    def __init__(self, outbox: Callable[[], UsageOutbox]):
        self._outbox = outbox

    def describe(self) -> Iterator[GaugeMetricFamily]:
        # Their names, so registering it does not measure the disk (REGISTRY would collect() to find out).
        yield GaugeMetricFamily(PENDING_BYTES, _PENDING_HELP)
        yield GaugeMetricFamily(OLDEST_ROW_AGE, _AGE_HELP)
        yield GaugeMetricFamily(FREE_BYTES, _FREE_HELP)
        yield GaugeMetricFamily(MIN_FREE_BYTES, _MIN_FREE_HELP)
        yield GaugeMetricFamily(WRITABLE, _WRITABLE_HELP)

    def collect(self) -> Iterator[GaugeMetricFamily]:
        outbox = self._outbox()
        # One bad volume must not fail the whole scrape: a folder this process may not enter, or a disk with errors.
        try:
            pending, oldest = outbox.pending_bytes(), outbox.oldest_row_at()
        except OSError:
            pending, oldest = 0, None  # inferroute_usage_outbox_writable says that nobody can look
        yield GaugeMetricFamily(PENDING_BYTES, _PENDING_HELP, value=pending)
        age = (datetime.now(timezone.utc) - oldest).total_seconds() if oldest else 0.0
        yield GaugeMetricFamily(OLDEST_ROW_AGE, _AGE_HELP, value=max(0.0, age))
        try:
            free = free_bytes(outbox.path)
        except OSError:
            free = 0
        yield GaugeMetricFamily(FREE_BYTES, _FREE_HELP, value=free)
        yield GaugeMetricFamily(MIN_FREE_BYTES, _MIN_FREE_HELP, value=settings.usage_outbox_min_free_bytes)
        yield GaugeMetricFamily(WRITABLE, _WRITABLE_HELP, value=int(outbox.writable()))


def register_outbox_gauge(outbox: Callable[[], UsageOutbox], registry: CollectorRegistry = REGISTRY) -> OutboxGauge:
    gauge = OutboxGauge(outbox)
    registry.register(gauge)
    return gauge
