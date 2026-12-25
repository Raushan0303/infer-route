import uuid
import logging
import re
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from opentelemetry import context as otel_context, trace, propagate
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.sdk.trace.id_generator import IdGenerator, RandomIdGenerator
from opentelemetry.sdk.resources import Resource
from opentelemetry.trace import SpanKind, Status, StatusCode
from opentelemetry.trace.propagation.tracecontext import TraceContextTextMapPropagator

from app.core.config import settings
from app.observability.trace_context import parse_traceparent
from app.observability.tracing_backend import (
    TracingBackend,
    LLMTraceSpan,
    backend_key,
    create_tracing_backend,
)

logger = logging.getLogger("inferroute")


class _ExportDisabled(Exception):
    """Raised to skip OTLP exporter setup when no endpoint is configured."""


# The trace id the root span being started must take: the one the gateway
# already gave its request (X-Trace-Id, usage_log.trace_id), so the trace a
# caller looks up in Jaeger is the one exported.
_root_trace_id: ContextVar[int | None] = ContextVar("inferroute_root_trace_id", default=None)
_TRACE_ID = re.compile(r"[0-9a-f]{32}")


class _GatewayTraceIds(IdGenerator):
    """OpenTelemetry's random ids, except that a root span takes the request's own trace id.

    The SDK draws a root span's trace id from the provider's id generator and
    nowhere else, so this is the one place a chosen id can go in.
    """

    def __init__(self):
        self._random = RandomIdGenerator()

    def generate_span_id(self) -> int:
        return self._random.generate_span_id()

    def generate_trace_id(self) -> int:
        chosen = _root_trace_id.get()
        return chosen if chosen is not None else self._random.generate_trace_id()


class TracingContext:
    """Manages trace spans with W3C traceparent propagation, OTLP export to Jaeger,
    and pluggable LLM-specific backend (Langfuse/LangSmith)."""

    def __init__(self, backend: TracingBackend = None):
        self._active_spans: dict[str, LLMTraceSpan] = {}
        self._otel_spans: dict[str, Any] = {}

        # Set up OpenTelemetry tracer with OTLP exporter for Jaeger
        # Must be done BEFORE Langfuse initializes (it sets its own provider)
        resource = Resource.create({
            "service.name": "infer-route",
            "service.version": "0.1.0",
        })
        provider = TracerProvider(resource=resource, id_generator=_GatewayTraceIds())

        # Add OTLP HTTP exporter → Jaeger
        try:
            if not settings.otlp_exporter_endpoint:
                # Explicitly off (the test suite sets this): no background
                # exporter posting spans to a collector that is not there.
                raise _ExportDisabled
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
            otlp_exporter = OTLPSpanExporter(
                endpoint=settings.otlp_exporter_endpoint,
            )
            provider.add_span_processor(BatchSpanProcessor(otlp_exporter))
            logger.info("OTLP exporter configured: %s", settings.otlp_exporter_endpoint)
        except _ExportDisabled:
            logger.info("OTLP export disabled (otlp_exporter_endpoint is empty)")
        except ImportError:
            logger.warning("opentelemetry-exporter-otlp-proto-http not installed — Jaeger export disabled")
        except Exception as e:
            logger.warning("Failed to configure OTLP exporter: %s", e)

        try:
            trace.set_tracer_provider(provider)
        except Exception:
            # Provider already set (e.g. by Langfuse) — use existing
            logger.debug("TracerProvider already set, using existing one")

        self._tracer = trace.get_tracer("infer-route")
        self._propagator = TraceContextTextMapPropagator()

        # Now initialize the LLM backend (Langfuse/LangSmith)
        self._backend = backend or create_tracing_backend()

    @staticmethod
    def extract_traceparent(headers: dict) -> dict | None:
        """The W3C traceparent in `headers`, or None when it is missing or invalid.

        Invalid means a new trace (app/observability/trace_context.py): an id
        that does not parse is never passed on.
        """
        parsed = parse_traceparent(headers.get("traceparent") or headers.get("Traceparent"))
        if parsed is None:
            return None
        return {
            "version": parsed.version,
            "trace_id": parsed.trace_id,
            "parent_id": parsed.parent_id,
            "trace_flags": parsed.flags,
        }

    @staticmethod
    def inject_traceparent(headers: dict, trace_id: str, span_id: str):
        """Inject W3C traceparent into outgoing HTTP headers."""
        headers["traceparent"] = f"00-{trace_id}-{span_id}-01"

    def start_span(
        self,
        name: str,
        trace_id: str = None,
        parent_id: str = "",
        attributes: dict = None,
    ) -> LLMTraceSpan:
        # Create the LLM backend span (Langfuse/LangSmith)
        span = self._backend.start_span(
            name=name,
            trace_id=trace_id,
            parent_id=parent_id,
            attributes=attributes,
        )

        # Create a real OpenTelemetry span for Jaeger export
        # Build context from incoming traceparent if available
        otel_span = None
        try:
            if trace_id:
                # W3C spec: parent span ID of all zeros is invalid
                # If parent_id is all zeros or empty, treat as root span with the given trace_id
                valid_parent = parent_id and parent_id != "0" * 16 and all(c in "0123456789abcdef" for c in parent_id)
                if valid_parent:
                    carrier = {"traceparent": f"00-{trace_id}-{parent_id}-01"}
                    ctx = self._propagator.extract(carrier)
                    otel_span = self._tracer.start_span(name, context=ctx, kind=SpanKind.SERVER)
                else:
                    otel_span = self._start_root_span(name, trace_id)
            else:
                otel_span = self._tracer.start_span(name, kind=SpanKind.SERVER)

            if attributes:
                for key, value in attributes.items():
                    otel_span.set_attribute(key, value)

            # The span id is the OpenTelemetry span's: the one exported, and the
            # parent named in the traceparent of every upstream call. The
            # backend keeps finding its own record by the id it gave it.
            otel_ctx = otel_span.get_span_context()
            span.backend_id = backend_key(span)
            span.span_id = f"{otel_ctx.span_id:016x}"
            if trace_id and f"{otel_ctx.trace_id:032x}" != trace_id:
                # Only when another library's tracer provider is the global
                # one, so _GatewayTraceIds did not choose the id.
                logger.debug("OTel span is in trace %032x, not the request's %s", otel_ctx.trace_id, trace_id)
        except Exception as e:
            logger.debug("OTel span creation failed (non-fatal): %s", e)

        self._otel_spans[span.span_id] = otel_span
        self._active_spans[span.span_id] = span
        logger.debug(
            "Span started: trace=%s span=%s name=%s",
            span.trace_id, span.span_id, name,
        )
        return span

    def _start_root_span(self, name: str, trace_id: str):
        """A span with no parent, in the request's own trace (not one OpenTelemetry makes up).

        The empty context keeps it a root even inside another library's
        current span, which would otherwise become its parent and lend it a
        trace id of its own.
        """
        chosen = int(trace_id, 16) if _TRACE_ID.fullmatch(trace_id) else 0
        token = _root_trace_id.set(chosen or None)  # all zeros is no trace id: OpenTelemetry picks one
        try:
            return self._tracer.start_span(name, context=otel_context.Context(), kind=SpanKind.SERVER)
        finally:
            _root_trace_id.reset(token)

    def end_span(self, span: LLMTraceSpan):
        self._backend.end_span(span)

        # End the OTel span for Jaeger
        otel_span = self._otel_spans.pop(span.span_id, None)
        if otel_span:
            try:
                otel_span.set_attribute("latency_ms", span.latency_ms)
                otel_span.set_attribute("provider", span.provider or "")
                otel_span.set_attribute("model", span.model or "")
                otel_span.set_attribute("input_tokens", span.input_tokens)
                otel_span.set_attribute("output_tokens", span.output_tokens)
                otel_span.set_attribute("cache_read_tokens", span.cache_read_tokens)
                otel_span.set_attribute("cache_write_tokens", span.cache_write_tokens)
                if span.cost is not None:  # an unknown cost is left off, never reported as 0
                    otel_span.set_attribute("cost_usd", span.cost)
                otel_span.set_attribute("cost_status", span.cost_status or "")
                otel_span.set_attribute("cache_hit", span.cache_hit)
                otel_span.set_attribute("routing_decision", span.routing_decision or "")
                otel_span.set_attribute("complexity", span.complexity or "")
                otel_span.set_status(Status(StatusCode.OK))
                otel_span.end()
            except Exception as e:
                logger.debug("OTel span end failed (non-fatal): %s", e)

        self._active_spans.pop(span.span_id, None)
        logger.debug(
            "Span ended: trace=%s name=%s duration=%.1fms",
            span.trace_id, span.name, span.latency_ms,
        )

    def add_event(self, span: LLMTraceSpan, name: str, attributes: dict = None):
        self._backend.add_event(span, name, attributes)
        otel_span = self._otel_spans.get(span.span_id)
        if otel_span:
            try:
                otel_span.add_event(name, attributes or {})
            except Exception:
                pass

    def set_llm_attributes(self, span: LLMTraceSpan, **kwargs):
        self._backend.set_llm_attributes(span, **kwargs)
        otel_span = self._otel_spans.get(span.span_id)
        if otel_span:
            try:
                for key, value in kwargs.items():
                    if value is not None:
                        otel_span.set_attribute(f"llm.{key}", str(value))
            except Exception:
                pass

    def get_backend(self) -> TracingBackend:
        return self._backend

    def flush(self):
        self._backend.flush()

    def clear(self):
        self._active_spans.clear()
        self._otel_spans.clear()
