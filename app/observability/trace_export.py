"""Which spans leave for the trace store, and how many did not get there (RUN-O6).

- KeepSampledOrFailed: with INFERROUTE_TRACE_SAMPLE_RATIO below 1, a request
  that starts its own trace is exported for that share of the traces, and
  always when any span of it failed. A sampler could not do the second half:
  it decides when a span starts, before anything has failed. So every span is
  recorded, those of a request outside the share wait until its last span
  (the request's own) ends, and then go out together or are forgotten.
- A trace the caller started is the caller's to sample, whatever the ratio:
  its flag is the parent's, and OpenTelemetry's default sampler records
  nothing under an unsampled one (TracingContext.start_span passes it on).
- CountedBatches: spans the collector did not take, and those the queue had
  no room for while it hung, were lines in the library's log and nothing else.
"""
import os
import threading
from collections.abc import Callable, Sequence

from opentelemetry.context import Context
from opentelemetry.sdk.environment_variables import OTEL_BSP_MAX_QUEUE_SIZE
from opentelemetry.sdk.trace import ReadableSpan, Span, SpanProcessor
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.trace import StatusCode

from app.observability.metrics import trace_spans_exported_total
from app.observability.trace_context import in_sampled_share

_DEFAULT_QUEUE_SIZE = 2048  # the SDK's own default


def _failed(span: ReadableSpan) -> bool:
    return span.status.status_code is StatusCode.ERROR


class KeepSampledOrFailed(SpanProcessor):
    """Passes on to `exporting` the spans of the requests in the ratio's share, and of those with a failed span."""

    def __init__(self, exporting: SpanProcessor, ratio: float):
        self._exporting = exporting
        self._ratio = ratio
        # Requests under way that are outside the share: trace id -> their spans that have ended.
        self._waiting: dict[int, list[ReadableSpan]] = {}

    def on_start(self, span: Span, parent_context: Context | None = None) -> None:
        self._exporting.on_start(span, parent_context)
        # Under a caller's span this one exists because the caller sampled its trace: it goes out.
        if span.parent is None and not in_sampled_share(span.context.trace_id, self._ratio):
            self._waiting[span.context.trace_id] = []

    def on_end(self, span: ReadableSpan) -> None:
        waiting = self._waiting.get(span.context.trace_id)
        if waiting is None:  # in the share, a caller's own trace, or a request that has already ended
            self._exporting.on_end(span)
            return
        waiting.append(span)
        if span.parent is None:  # the request's own span, the last of them to end
            del self._waiting[span.context.trace_id]
            if any(_failed(one) for one in waiting):
                for one in waiting:
                    self._exporting.on_end(one)

    def shutdown(self) -> None:
        self._exporting.shutdown()

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        return self._exporting.force_flush(timeout_millis)


class CountedExporter(SpanExporter):
    """`exporter`, with each span counted as exported or failed (inferroute_trace_spans_exported_total).

    `taken` is told of each batch's size before it is sent.
    """

    def __init__(self, exporter: SpanExporter, taken: Callable[[int], None] = lambda spans: None):
        self._exporter = exporter
        self._taken = taken

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        self._taken(len(spans))
        result = SpanExportResult.FAILURE
        try:
            result = self._exporter.export(spans)
        finally:  # an exporter that raises lost them too
            outcome = "exported" if result is SpanExportResult.SUCCESS else "failed"
            trace_spans_exported_total.labels(outcome=outcome).inc(len(spans))
        return result

    def shutdown(self) -> None:
        self._exporter.shutdown()

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        return self._exporter.force_flush(timeout_millis)


class CountedBatches(SpanProcessor):
    """Sends spans to `exporter` in batches, in the background, and counts what became of each.

    BatchSpanProcessor throws the oldest span away when its queue is full and
    tells only its log. So the places in the queue are counted here, and a span
    there is no place for is never put in it. A batch frees its places a moment
    after it has left the queue, so the count is never below what waits, and
    the queue itself never overflows.
    """

    def __init__(self, exporter: SpanExporter):
        size = int(os.environ.get(OTEL_BSP_MAX_QUEUE_SIZE) or _DEFAULT_QUEUE_SIZE)
        self._places = size
        self._lock = threading.Lock()  # spans end on the event loop, batches leave on the SDK's thread
        self._batches = BatchSpanProcessor(CountedExporter(exporter, taken=self._free), max_queue_size=size)

    def _free(self, spans: int) -> None:
        with self._lock:
            self._places += spans

    def _took_a_place(self) -> bool:
        with self._lock:
            if self._places == 0:
                return False
            self._places -= 1
            return True

    def on_end(self, span: ReadableSpan) -> None:
        if not span.context.trace_flags.sampled:
            return  # BatchSpanProcessor would not queue it either
        if self._took_a_place():
            self._batches.on_end(span)
        else:
            trace_spans_exported_total.labels(outcome="dropped").inc()

    def shutdown(self) -> None:
        self._batches.shutdown()

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        return self._batches.force_flush(timeout_millis)
