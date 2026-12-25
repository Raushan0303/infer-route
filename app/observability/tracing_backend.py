import logging
import time
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from opentelemetry import trace, propagate
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
from opentelemetry.trace import SpanKind, Status, StatusCode

from app.observability.access_log import PROVIDER_CAUSES

logger = logging.getLogger("inferroute")


@dataclass
class LLMTraceSpan:
    """Represents a single LLM trace span with all relevant metadata."""
    trace_id: str
    span_id: str
    parent_id: str = ""
    name: str = ""
    start_time: float = 0.0
    end_time: float = 0.0
    attributes: dict = field(default_factory=dict)
    events: list[dict] = field(default_factory=list)

    # LLM-specific fields
    prompt: str = ""
    completion: str = ""
    model: str = ""
    provider: str = ""
    input_tokens: int = 0  # inclusive of cache reads and writes, like prompt_tokens
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost: float | None = None  # USD; None while unknown (or when the price is unknown)
    cost_status: str = ""  # priced | unknown | not_billed, as in x_routing.cost_status
    routing_decision: str = ""
    complexity: str = ""
    cache_hit: bool = False
    tenant_id: str = ""
    latency_ms: float = 0.0
    request_model: str = ""  # the model asked of the provider (gen_ai.request.model); `model` is the one that answered
    finish_reason: str = ""
    status_code: int | None = None  # the HTTP status the caller got
    # Set when the request did not succeed (the gateway's error code, or the status);
    # is_failure() says whether that makes the span an ERROR (OBS-03).
    error_type: str = ""
    # Why it failed, from error_cause()'s fixed list (app/observability/access_log.py):
    # set when the caller got a 4xx or 5xx, so a provider's failure is findable whatever its status.
    error_cause: str = ""
    # The id the LLM backend filed this span under. TracingContext replaces
    # span_id with the OpenTelemetry span's id (the one traceparent carries),
    # so a backend looks its own record up by this key (backend_key()).
    backend_id: str = ""


def backend_key(span: LLMTraceSpan) -> str:
    return span.backend_id or span.span_id


def is_failure(span: LLMTraceSpan) -> bool:
    """Whether the gateway failed this request, so that a trace tool counts it as an error.

    This is OpenTelemetry's rule for a SERVER span: any 4xx keeps its
    error.type but leaves the status unset, and a 5xx, or a provider failure
    under a stream's 200, is a failure. Most 4xx are the caller's own (a bad
    body, a spent budget, a quota), and counting them would drown the provider
    failures error rates exist to show. The one that is not, the 429 when
    every provider is rate-limited, still shows: on the attempts' CLIENT spans
    (ERROR), in inferroute.error.cause, and as a Langfuse ERROR
    (_langfuse_level).
    """
    if not span.error_type:
        return False
    return span.status_code is None or not 400 <= span.status_code < 500


def _usage_details(span: LLMTraceSpan) -> dict[str, int] | None:
    """The span's tokens as Langfuse usage types.

    Langfuse prices each usage type on its own and adds them up, so they must
    not overlap: "input" is the uncached part here, as in Langfuse's own SDK
    integrations, which subtract cache reads and writes from it. The span's
    input_tokens stays inclusive, like prompt_tokens.
    """
    if not (span.input_tokens or span.output_tokens):
        return None
    uncached = max(0, span.input_tokens - span.cache_read_tokens - span.cache_write_tokens)
    details = {"input": uncached, "output": span.output_tokens}
    if span.cache_read_tokens:
        details["input_cache_read"] = span.cache_read_tokens
    if span.cache_write_tokens:
        details["input_cache_creation"] = span.cache_write_tokens
    details["total"] = span.input_tokens + span.output_tokens
    return details


def _langfuse_level(span: LLMTraceSpan) -> str | None:
    """ERROR for the gateway's or a provider's failure, WARNING for a caller's 4xx.

    Langfuse records no attempt observations, so unlike a trace tool it has no
    CLIENT span to show a provider outage the caller got as a 4xx (every
    provider rate-limited is a 429): the request's own level must.
    """
    if is_failure(span) or span.error_cause in PROVIDER_CAUSES:
        return "ERROR"
    return "WARNING" if span.error_type else None


class TracingBackend(ABC):
    """Abstract tracing backend — pluggable for Langfuse, LangSmith, or others."""

    @abstractmethod
    def start_span(self, name: str, trace_id: str = None, parent_id: str = "",
                   attributes: dict = None, observation_type: str = "span") -> LLMTraceSpan:
        """observation_type: Langfuse's ("span", or "generation" for a model call); other backends ignore it."""
        ...

    @abstractmethod
    def end_span(self, span: LLMTraceSpan):
        ...

    @abstractmethod
    def add_event(self, span: LLMTraceSpan, name: str, attributes: dict = None):
        ...

    @abstractmethod
    def set_llm_attributes(self, span: LLMTraceSpan, **kwargs):
        ...

    @abstractmethod
    def flush(self):
        ...


class LangfuseBackend(TracingBackend):
    """Langfuse tracing backend — self-hosted or cloud. Uses Langfuse v4 API."""

    def __init__(self, public_key: str, secret_key: str, host: str):
        from langfuse import Langfuse

        self._langfuse = Langfuse(
            public_key=public_key,
            secret_key=secret_key,
            host=host,
        )
        self._observations: dict[str, Any] = {}
        logger.info("Langfuse tracing backend initialized: host=%s", host)

    def start_span(self, name: str, trace_id: str = None, parent_id: str = "",
                   attributes: dict = None, observation_type: str = "span") -> LLMTraceSpan:
        span_id = uuid.uuid4().hex[:16]

        # Validate trace_id — W3C requires 32-char lowercase hex
        # Langfuse will crash on non-hex trace IDs
        valid_trace_id = None
        if trace_id:
            try:
                int(trace_id, 16)
                if len(trace_id) == 32:
                    valid_trace_id = trace_id
                else:
                    valid_trace_id = trace_id.zfill(32).lower()[-32:]
            except ValueError:
                valid_trace_id = uuid.uuid4().hex
                logger.warning("Invalid trace_id '%s' — generated new one", trace_id)

        trace_context = None
        if valid_trace_id:
            trace_context = {"trace_id": valid_trace_id}
            if parent_id:
                trace_context["parent_span_id"] = parent_id

        # Only "generation" (and "embedding") observations keep a model, usage
        # and cost: on a "span", Langfuse's update() drops all three (OBS-06).
        lf_obs = self._langfuse.start_observation(
            name=name,
            as_type="generation" if observation_type == "generation" else "span",
            trace_context=trace_context,
        )

        span = LLMTraceSpan(
            trace_id=lf_obs.trace_id,
            span_id=span_id,
            parent_id=parent_id,
            name=name,
            start_time=time.time(),
            attributes=attributes or {},
        )
        self._observations[span_id] = lf_obs
        return span

    def end_span(self, span: LLMTraceSpan):
        span.end_time = time.time()
        span.latency_ms = (span.end_time - span.start_time) * 1000

        lf_obs = self._observations.get(backend_key(span))
        if lf_obs:
            lf_obs.update(
                input=span.prompt[:2000] if span.prompt else None,
                output=span.completion[:2000] if span.completion else None,
                model=span.model or None,
                metadata={
                    "provider": span.provider,
                    "input_tokens": span.input_tokens,
                    "output_tokens": span.output_tokens,
                    "cache_read_tokens": span.cache_read_tokens,
                    "cache_write_tokens": span.cache_write_tokens,
                    "cost": span.cost,
                    "cost_status": span.cost_status,
                    "routing_decision": span.routing_decision,
                    "complexity": span.complexity,
                    "cache_hit": span.cache_hit,
                    "tenant_id": span.tenant_id,
                    "latency_ms": span.latency_ms,
                    **span.attributes,
                },
                usage_details=_usage_details(span),
                # The gateway's own price, so Langfuse does not infer another one.
                cost_details={"total": span.cost} if span.cost is not None else None,
                # The gateway's or a provider's failure is an ERROR observation, which Langfuse
                # filters on; a caller's 4xx is a WARNING, still findable by its status message.
                level=_langfuse_level(span),
                status_message=span.error_type or None,
            )
            lf_obs.end()
            del self._observations[backend_key(span)]

    def add_event(self, span: LLMTraceSpan, name: str, attributes: dict = None):
        lf_obs = self._observations.get(backend_key(span))
        if lf_obs:
            lf_obs.create_event(name=name, metadata=attributes or {})

    def set_llm_attributes(self, span: LLMTraceSpan, **kwargs):
        for key, value in kwargs.items():
            if hasattr(span, key):
                setattr(span, key, value)
            else:
                span.attributes[key] = value

    def flush(self):
        self._langfuse.flush()


class LangSmithBackend(TracingBackend):
    """LangSmith tracing backend — hosted by LangChain."""

    def __init__(self, api_key: str, project: str, endpoint: str):
        import os
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_API_KEY"] = api_key
        os.environ["LANGCHAIN_PROJECT"] = project
        os.environ["LANGCHAIN_ENDPOINT"] = endpoint
        logger.info("LangSmith tracing backend initialized: project=%s", project)
        self._spans: dict[str, LLMTraceSpan] = {}

    def start_span(self, name: str, trace_id: str = None, parent_id: str = "",
                   attributes: dict = None, observation_type: str = "span") -> LLMTraceSpan:
        span_id = uuid.uuid4().hex[:16]
        trace_id = trace_id or uuid.uuid4().hex

        span = LLMTraceSpan(
            trace_id=trace_id,
            span_id=span_id,
            parent_id=parent_id,
            name=name,
            start_time=time.time(),
            attributes=attributes or {},
        )
        self._spans[span_id] = span
        return span

    def end_span(self, span: LLMTraceSpan):
        span.end_time = time.time()
        span.latency_ms = (span.end_time - span.start_time) * 1000
        logger.debug(
            "LangSmith span ended: trace=%s name=%s duration=%.1fms provider=%s",
            span.trace_id, span.name, span.latency_ms, span.provider,
        )
        self._spans.pop(backend_key(span), None)

    def add_event(self, span: LLMTraceSpan, name: str, attributes: dict = None):
        span.events.append({
            "name": name,
            "attributes": attributes or {},
            "timestamp": time.time(),
        })

    def set_llm_attributes(self, span: LLMTraceSpan, **kwargs):
        for key, value in kwargs.items():
            if hasattr(span, key):
                setattr(span, key, value)
            else:
                span.attributes[key] = value

    def flush(self):
        pass


class NoopBackend(TracingBackend):
    """No-op backend when tracing is disabled."""

    def start_span(self, name: str, trace_id: str = None, parent_id: str = "",
                   attributes: dict = None, observation_type: str = "span") -> LLMTraceSpan:
        return LLMTraceSpan(
            trace_id=trace_id or uuid.uuid4().hex,
            span_id=uuid.uuid4().hex[:16],
            parent_id=parent_id,
            name=name,
            start_time=time.time(),
            attributes=attributes or {},
        )

    def end_span(self, span: LLMTraceSpan):
        span.end_time = time.time()
        span.latency_ms = (span.end_time - span.start_time) * 1000

    def add_event(self, span: LLMTraceSpan, name: str, attributes: dict = None):
        pass

    def set_llm_attributes(self, span: LLMTraceSpan, **kwargs):
        for key, value in kwargs.items():
            if hasattr(span, key):
                setattr(span, key, value)

    def flush(self):
        pass


def create_tracing_backend(service: str = None, **kwargs) -> TracingBackend:
    """Factory to create the configured tracing backend."""
    from app.core.config import settings

    service = service or settings.tracing_service

    if not settings.tracing_enabled:
        logger.info("Tracing disabled, using NoopBackend")
        return NoopBackend()

    if service == "langfuse":
        if not settings.langfuse_public_key or not settings.langfuse_secret_key:
            logger.warning("Langfuse keys not configured, falling back to NoopBackend")
            return NoopBackend()
        return LangfuseBackend(
            public_key=settings.langfuse_public_key,
            secret_key=settings.langfuse_secret_key,
            host=settings.langfuse_host,
        )

    elif service == "langsmith":
        if not settings.langsmith_api_key:
            logger.warning("LangSmith API key not configured, falling back to NoopBackend")
            return NoopBackend()
        return LangSmithBackend(
            api_key=settings.langsmith_api_key,
            project=settings.langsmith_project,
            endpoint=settings.langsmith_endpoint,
        )

    else:
        logger.warning("Unknown tracing service '%s', using NoopBackend", service)
        return NoopBackend()
