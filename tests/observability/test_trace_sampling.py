"""Which traces leave the gateway: the caller's sampled flag, the sample ratio, and failures always (RUN-O6)."""
import http.server
import threading

import pytest
from opentelemetry import context as otel_context
from opentelemetry import trace as otel_trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter, SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import Status, StatusCode
from prometheus_client import REGISTRY
from pydantic import ValidationError

from app.adapters.errors import ProviderError
from app.core.config import RETIRED_SETTINGS, Settings, settings
from app.observability import tracing
from app.observability.metrics import http_request_duration, provider_attempt_duration, request_duration
from app.observability.trace_context import TraceContext, in_sampled_share
from app.observability.trace_export import CountedBatches, CountedExporter, KeepSampledOrFailed
from app.observability.tracing import TracingContext
from app.observability.tracing_backend import NoopBackend
from tests.gateway.app_harness import reply

CALLERS_TRACE, CALLERS_SPAN = "4bf92f3577b34da6a3ce929d0e0e4736", "00f067aa0ba902b7"


# -- the caller's flag -----------------------------------------------------------


class RecordingBackend(NoopBackend):
    """Counts the requests the LLM backend (Langfuse's place) is told of."""

    def __init__(self):
        self.started = 0

    def start_span(self, *args, **kwargs):
        self.started += 1
        return super().start_span(*args, **kwargs)


@pytest.fixture
def exported(harness):
    backend = RecordingBackend()
    harness.set_state(tracing_ctx=TracingContext(backend=backend))
    exporter = InMemorySpanExporter()
    otel_trace.get_tracer_provider().add_span_processor(SimpleSpanProcessor(exporter))
    yield exporter, backend
    exporter.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", [reply(), ProviderError.unavailable("anthropic", "down", status=500)],
                         ids=["served", "failed"])
async def test_a_trace_its_caller_does_not_sample_is_not_recorded_and_the_provider_is_told_so(harness, exported, answer):
    exporter, backend = exported
    harness.open_mode()
    provider = harness.sonnet(answer)
    sent = f"00-{CALLERS_TRACE}-{CALLERS_SPAN}-00"
    r = await harness.chat(max_tokens=50, headers={"traceparent": sent})
    assert r.headers["x-trace-id"] == CALLERS_TRACE, "the request still says its trace"
    assert exporter.get_finished_spans() == () and backend.started == 0
    [headers] = provider.headers
    version, trace_id, span_id, flags = headers["traceparent"].split("-")
    assert (trace_id, flags) == (CALLERS_TRACE, "00") and span_id == r.headers["x-span-id"] != CALLERS_SPAN


@pytest.mark.asyncio
async def test_a_trace_its_caller_samples_is_recorded_as_a_child_of_the_caller_s_span(harness, exported):
    exporter, backend = exported
    harness.open_mode()
    harness.sonnet(reply())
    await harness.chat(max_tokens=50, headers={"traceparent": f"00-{CALLERS_TRACE}-{CALLERS_SPAN}-01"})
    attempt, request = exporter.get_finished_spans()
    assert f"{request.parent.span_id:016x}" == CALLERS_SPAN
    assert attempt.parent.span_id == request.context.span_id and backend.started == 1


# -- the ratio -------------------------------------------------------------------


OUTSIDE_THE_SHARE, INSIDE_IT = int("f" * 32, 16), int("f" * 16 + "0" * 15 + "1", 16)  # for any ratio between


class _FixedTraceId:
    def __init__(self, trace_id: int):
        self._trace_id = trace_id
        self._next_span = 0

    def generate_trace_id(self) -> int:
        return self._trace_id

    def generate_span_id(self) -> int:
        self._next_span += 1
        return self._next_span

    def is_trace_id_random(self) -> bool:
        return True


def _request(trace_id: int, *, ratio: float, attempt: StatusCode = StatusCode.UNSET,
             request: StatusCode = StatusCode.OK, parent: otel_context.Context | None = None) -> list[str]:
    """The names of the spans exported for one request with one provider attempt."""
    exporter = InMemorySpanExporter()
    keep = KeepSampledOrFailed(SimpleSpanProcessor(exporter), ratio)
    provider = TracerProvider(id_generator=_FixedTraceId(trace_id))
    provider.add_span_processor(keep)
    tracer = provider.get_tracer("test")
    server = tracer.start_span("request", context=parent or otel_context.Context())
    client = tracer.start_span("attempt", context=otel_trace.set_span_in_context(server))
    client.set_status(Status(attempt))
    client.end()
    server.set_status(Status(request))
    server.end()
    assert keep._waiting == {}, "nothing is kept of a request that has ended"
    return [span.name for span in exporter.get_finished_spans()]


def test_the_share_of_the_ratio_is_exported_and_the_rest_is_not():
    assert _request(INSIDE_IT, ratio=0.1) == ["attempt", "request"]
    assert _request(OUTSIDE_THE_SHARE, ratio=0.1) == []
    assert _request(OUTSIDE_THE_SHARE, ratio=1) == ["attempt", "request"]
    assert _request(INSIDE_IT, ratio=0) == []


def test_a_failed_request_is_exported_whole_whatever_the_ratio():
    assert _request(OUTSIDE_THE_SHARE, ratio=0, request=StatusCode.ERROR) == ["attempt", "request"]


def test_a_failed_attempt_that_failover_hid_keeps_the_trace_too():
    assert _request(OUTSIDE_THE_SHARE, ratio=0, attempt=StatusCode.ERROR) == ["attempt", "request"]


def test_the_ratio_does_not_drop_a_trace_the_caller_samples():
    callers = otel_trace.set_span_in_context(otel_trace.NonRecordingSpan(otel_trace.SpanContext(
        OUTSIDE_THE_SHARE, 7, is_remote=True, trace_flags=otel_trace.TraceFlags(1))))
    assert _request(OUTSIDE_THE_SHARE, ratio=0, parent=callers) == ["attempt", "request"]


def test_the_flag_sent_upstream_agrees_with_what_is_exported(monkeypatch):
    monkeypatch.setattr(settings, "trace_sample_ratio", 0.25)
    flags = {True: 0, False: 0}
    for _ in range(400):
        new = TraceContext.from_headers(None)
        sampled = in_sampled_share(int(new.trace_id, 16), 0.25)
        assert new.flags == ("01" if sampled else "00") == new.traceparent()[-2:]
        flags[sampled] += 1
    assert min(flags.values()) > 40  # 100 of 400 expected: both happen
    monkeypatch.setattr(settings, "trace_sample_ratio", 0.0)
    kept = TraceContext.from_headers(f"00-{CALLERS_TRACE}-{CALLERS_SPAN}-01")
    assert kept.flags == "01", "the caller's own flag, not the ratio's"


# -- the export ------------------------------------------------------------------


def _spans(outcome: str) -> float:
    return REGISTRY.get_sample_value("inferroute_trace_spans_exported_total", {"outcome": outcome})


class _Exporter(SpanExporter):
    def __init__(self, result):
        self._result = result

    def export(self, spans):
        if isinstance(self._result, Exception):
            raise self._result
        return self._result


@pytest.mark.parametrize("result, counted", [(SpanExportResult.SUCCESS, "exported"),
                                             (SpanExportResult.FAILURE, "failed"), (OSError("refused"), "failed")])
def test_every_span_of_a_batch_is_counted_by_how_the_batch_went(result, counted):
    before = {outcome: _spans(outcome) for outcome in ("exported", "failed")}
    exporter = CountedExporter(_Exporter(result))
    try:
        assert exporter.export([object(), object()]) is result
    except OSError:
        assert isinstance(result, OSError)
    moved = {outcome: _spans(outcome) - before[outcome] for outcome in before}
    assert moved == {"exported": 0, "failed": 0, counted: 2}


class _HeldExporter(_Exporter):
    """Takes a batch and answers nothing until `release`: a collector that hangs."""

    def __init__(self):
        super().__init__(SpanExportResult.FAILURE)
        self.took, self.release = threading.Event(), threading.Event()

    def export(self, spans):
        self.took.set()
        assert self.release.wait(30)
        return super().export(spans)


def test_the_spans_a_hanging_collector_leaves_no_room_for_are_counted(monkeypatch):
    """Most of what an outage loses: 3440 of 6000 spans were in no metric, only in the library's log."""
    monkeypatch.setenv("OTEL_BSP_MAX_QUEUE_SIZE", "600")
    monkeypatch.setenv("OTEL_BSP_SCHEDULE_DELAY", "600000")  # a batch leaves when it is full, never by the clock
    exporter = _HeldExporter()
    provider = TracerProvider()
    provider.add_span_processor(CountedBatches(exporter))
    tracer = provider.get_tracer("test")
    before = {outcome: _spans(outcome) for outcome in ("exported", "failed", "dropped")}
    try:
        for _ in range(512):  # one batch: the exporter takes it, and hangs
            tracer.start_span("s").end()
        assert exporter.took.wait(30)
        for _ in range(1000):
            tracer.start_span("s").end()
        assert _spans("dropped") - before["dropped"] == 400
    finally:
        exporter.release.set()
        provider.shutdown()
    assert {outcome: _spans(outcome) - before[outcome] for outcome in before} == {
        "exported": 0, "failed": 1112, "dropped": 400}


def test_room_a_batch_made_is_used_again():
    provider = TracerProvider()
    provider.add_span_processor(CountedBatches(_Exporter(SpanExportResult.SUCCESS)))
    before = {outcome: _spans(outcome) for outcome in ("exported", "dropped")}
    for _ in range(3):
        for _ in range(2048):
            provider.get_tracer("test").start_span("s").end()
        assert provider.force_flush()
    provider.shutdown()
    assert {outcome: _spans(outcome) - before[outcome] for outcome in before} == {"exported": 6144, "dropped": 0}


@pytest.fixture
def collector():
    """An OTLP collector on loopback: the bodies it was sent."""
    bodies: list[bytes] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            bodies.append(self.rfile.read(int(self.headers["content-length"])))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}/v1/traces", bodies
    server.shutdown()
    server.server_close()


def test_the_gateway_s_own_tracer_exports_through_both(monkeypatch, collector):
    endpoint, bodies = collector
    made = []
    monkeypatch.setattr(settings, "otlp_exporter_endpoint", endpoint)
    monkeypatch.setattr(settings, "trace_sample_ratio", 0.0)
    monkeypatch.setattr(tracing.trace, "set_tracer_provider", made.append)
    ctx = TracingContext(backend=NoopBackend())
    [provider] = made
    ctx._tracer = provider.get_tracer("infer-route")
    before = _spans("exported")
    ctx.end_span(ctx.start_span("GET /served", trace_id="a" * 32))
    failed = ctx.start_span("GET /failed", trace_id="b" * 32)
    ctx.set_llm_attributes(failed, status_code=502, error_type="upstream_error")
    ctx.end_span(failed)
    provider.shutdown()  # flushes
    sent = b"".join(bodies)
    assert b"GET /failed" in sent and b"GET /served" not in sent
    assert _spans("exported") == before + 1


# -- settings --------------------------------------------------------------------


@pytest.mark.parametrize("ratio", [-0.1, 1.1])
def test_a_ratio_outside_0_to_1_stops_the_start(ratio):
    with pytest.raises(ValidationError):
        Settings(_env_file=None, trace_sample_ratio=ratio)


def test_choosing_langsmith_stops_the_start_and_says_why(monkeypatch):
    """RUN-O5: it logged "initialized" and sent nothing, so whoever chose it had no traces and did not know."""
    with pytest.raises(ValidationError, match="never sent anything to LangSmith.*remove INFERROUTE_TRACING_SERVICE"):
        Settings(_env_file=None, tracing_service="langsmith")
    # Each half of what it advises starts: the setting gone, and tracing off besides.
    monkeypatch.delenv("INFERROUTE_TRACING_ENABLED", raising=False)  # `make test-ci` switches tracing off
    assert Settings(_env_file=None).tracing_enabled and not Settings(_env_file=None, tracing_enabled=False).tracing_enabled
    # A key left over in an env file is no reason not to start: it is named in a warning.
    assert Settings(_env_file=None, langsmith_api_key="x").tracing_service == "langfuse"
    assert {"langsmith_api_key", "langsmith_project", "langsmith_endpoint"} <= set(RETIRED_SETTINGS)


@pytest.mark.parametrize("histogram", [http_request_duration, provider_attempt_duration, request_duration],
                         ids=lambda histogram: histogram._name)
def test_a_call_as_long_as_the_gateway_allows_falls_in_a_finite_bucket(histogram):
    """RUN-O8: the last one was 120 s, so a p95 of any slower calls read as 120."""
    edges = set(histogram._upper_bounds)
    defaults = {name: Settings.model_fields[name].default
                for name in ("request_deadline_s", "stream_max_s", "request_deadline_max_s")}
    assert {300.0, 600.0, 1800.0} | set(defaults.values()) <= edges
