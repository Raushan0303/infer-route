"""The LLM span of a chat call carries its tokens and its cost, on the span and on the OpenTelemetry export."""
import pytest
from opentelemetry import trace as otel_trace
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind

from app.gateway.models import InferRouteUsage
from app.observability.logs import EVENT_FIELDS
from app.observability.tracing import TracingContext
from app.observability.tracing_backend import NoopBackend
from tests.gateway.app_harness import FakeAdapter, reply

USAGE = InferRouteUsage(input_tokens=1000, output_tokens=100, cache_read_tokens=400, cache_write_tokens=100)


@pytest.fixture
def ended_spans(harness):
    tracing = TracingContext(backend=NoopBackend())
    ended = []
    real_end = tracing.end_span
    tracing.end_span = lambda span: (ended.append(span), real_end(span))
    harness.set_state(tracing_ctx=tracing)
    harness.open_mode()
    return ended


@pytest.fixture
def exported():
    TracingContext(backend=NoopBackend())  # the SDK's provider is the global one from here on
    exporter = InMemorySpanExporter()
    otel_trace.get_tracer_provider().add_span_processor(SimpleSpanProcessor(exporter))
    yield exporter
    exporter.shutdown()  # the processor stays registered but keeps nothing more


@pytest.mark.asyncio
async def test_the_span_carries_the_call_s_tokens_and_cost(harness, ended_spans):
    harness.sonnet(reply(usage=USAGE))
    r = await harness.chat()
    span = ended_spans[0]
    assert (span.input_tokens, span.output_tokens, span.cache_read_tokens, span.cache_write_tokens) == \
        (1000, 100, 400, 100)
    assert span.cost == pytest.approx(r.json()["cost_usd"]) and span.cost_status == "priced"


@pytest.mark.asyncio
async def test_the_span_of_an_auto_call_says_how_hard_its_prompt_was_judged(harness, ended_spans):
    harness.sonnet(reply())
    r = await harness.chat(model="auto")
    await harness.chat()  # a named model: nobody judged the prompt
    assert [span.complexity for span in ended_spans] == [r.json()["x_routing"]["complexity"], ""]
    assert ended_spans[0].complexity


@pytest.mark.asyncio
async def test_an_unpriced_model_s_span_has_an_unknown_cost_not_zero(harness, ended_spans):
    harness.providers(local=("house-model", (), FakeAdapter(reply(model="house-model", provider="local"))))
    r = await harness.chat(model="house-model")
    assert r.json()["cost_usd"] is None
    assert (ended_spans[0].cost, ended_spans[0].cost_status) == (None, "unknown")


@pytest.mark.asyncio
async def test_the_exported_span_has_the_cost_and_cache_tokens(harness, ended_spans, exported):
    harness.sonnet(reply(usage=USAGE))
    r = await harness.chat()
    # One server span per request, the gateway's, in the trace X-Trace-Id names (FastAPI's
    # own spans would be a second server span, in a trace of their own). Changed on
    # purpose: each provider attempt is now a CLIENT span under it (OBS-03).
    [span] = [s for s in exported.get_finished_spans() if s.kind == SpanKind.SERVER]
    assert f"{span.context.trace_id:032x}" == r.headers["x-trace-id"]
    assert f"{span.context.span_id:016x}" == r.headers["x-span-id"]
    attributes = span.attributes
    # Renamed on purpose (OBS-11): the GenAI conventions' names, and inferroute.* for the cost.
    assert attributes["inferroute.cost_usd"] == pytest.approx(r.json()["cost_usd"])
    assert (attributes["gen_ai.usage.input_tokens"], attributes["gen_ai.usage.cache_read.input_tokens"],
            attributes["gen_ai.usage.cache_creation.input_tokens"]) == (1000, 400, 100)
    assert attributes["inferroute.cost_status"] == "priced"


@pytest.mark.asyncio
@pytest.mark.parametrize("length", [256, 257, 60_000])
async def test_a_path_goes_to_the_span_and_the_log_with_its_beginning_alone(harness, ended_spans, exported, caplog, length):
    """One of 60 KB was a log line of 120 KB and more in each span, 2,048 of which wait while the trace store is away."""
    path = "/v1/routing/configs/".ljust(length, "a")
    shown = path if length == 256 else path[:256] + "..."
    with caplog.at_level("INFO", logger="inferroute"):
        await harness.request("GET", path)
    [line] = [record for record in caplog.records if getattr(record, EVENT_FIELDS, {}).get("event") == "access"]
    assert getattr(line, EVENT_FIELDS)["path"] == shown and shown in line.getMessage() and len(line.getMessage()) < 320
    [span] = [span for span in exported.get_finished_spans() if "url.path" in span.attributes]
    assert span.attributes["url.path"] == shown and span.name == f"GET {shown}"
