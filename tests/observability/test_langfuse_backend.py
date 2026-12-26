"""What the Langfuse backend sends when an LLM span ends: the gateway's own cost, and token types that do not overlap.

The backend is built without its client (object.__new__), and a fake
observation records the update, so nothing is sent anywhere. The last tests
use the real Langfuse client, with an in-memory exporter, to see what it keeps.
"""
import json
import uuid

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app.observability.tracing_backend import LangfuseBackend, LLMTraceSpan


class FakeObservation:
    def __init__(self):
        self.update_fields: dict | None = None
        self.ended = False

    def update(self, **fields):
        self.update_fields = fields

    def end(self):
        self.ended = True


def end(span: LLMTraceSpan) -> FakeObservation:
    backend = object.__new__(LangfuseBackend)
    observation = FakeObservation()
    backend._observations = {span.span_id: observation}
    backend.end_span(span)
    assert observation.ended and span.span_id not in backend._observations
    return observation


def test_a_priced_span_sends_the_gateway_s_cost_and_tokens_counted_once():
    span = LLMTraceSpan(trace_id="t" * 32, span_id="s" * 16, input_tokens=1000, output_tokens=100,
                        cache_read_tokens=600, cache_write_tokens=100, cost=0.0123, cost_status="priced")
    sent = end(span).update_fields
    assert sent["usage_details"] == {"input": 300, "input_cache_read": 600, "input_cache_creation": 100,
                                     "output": 100, "total": 1100}
    assert sent["cost_details"] == {"total": 0.0123}
    assert (sent["metadata"]["input_tokens"], sent["metadata"]["cost_status"]) == (1000, "priced")


def test_an_unknown_cost_is_left_unknown_never_zero():
    span = LLMTraceSpan(trace_id="t" * 32, span_id="u" * 16, input_tokens=50, output_tokens=5,
                        cost=None, cost_status="unknown")
    sent = end(span).update_fields
    assert sent["cost_details"] is None
    assert (sent["metadata"]["cost"], sent["metadata"]["cost_status"]) == (None, "unknown")
    assert sent["usage_details"] == {"input": 50, "output": 5, "total": 55}


def test_a_span_without_tokens_sends_no_usage():
    assert end(LLMTraceSpan(trace_id="t" * 32, span_id="n" * 16)).update_fields["usage_details"] is None


class FakeLangfuseClient:
    def __init__(self):
        self.observations: list[FakeObservation] = []

    def start_observation(self, name, as_type, trace_context=None):
        observation = FakeObservation()
        observation.trace_id = (trace_context or {}).get("trace_id", "f" * 32)
        self.observations.append(observation)
        return observation


def test_the_langfuse_record_gets_the_cost_when_the_tracing_context_ends_the_span():
    # TracingContext renames the span after the OpenTelemetry span; the
    # backend must still find the record it filed under its own id.
    from app.observability.tracing import TracingContext

    backend = object.__new__(LangfuseBackend)
    backend._langfuse, backend._observations = FakeLangfuseClient(), {}
    tracing = TracingContext(backend=backend)
    span = tracing.start_span(name="chat", trace_id="4bf92f3577b34da6a3ce929d0e0e4736", parent_id="")
    tracing.set_llm_attributes(span, input_tokens=10, output_tokens=2, cost=0.5, cost_status="priced")
    tracing.end_span(span)
    [observation] = backend._langfuse.observations
    assert observation.ended
    assert observation.update_fields["cost_details"] == {"total": 0.5}
    assert backend._observations == {}


# -- the real SDK, offline (OBS-06) ------------------------------------------
# FakeObservation above takes any field, so it cannot see what Langfuse keeps.
# These tests give the real client an in-memory exporter and a loopback host:
# nothing leaves the process, and the exported span shows what Langfuse stores.


@pytest.fixture
def real_langfuse():
    from langfuse import Langfuse

    exporter = InMemorySpanExporter()
    client = Langfuse(public_key=f"pk-lf-test-{uuid.uuid4().hex}", secret_key="sk-lf-test", host="http://127.0.0.1:1",
                      tracer_provider=TracerProvider(), span_exporter=exporter)
    backend = object.__new__(LangfuseBackend)
    backend._langfuse, backend._observations = client, {}
    yield backend, exporter
    client.shutdown()


def _recorded(backend, exporter, observation_type: str, **fields) -> dict:
    from app.observability.tracing import TracingContext

    tracing = TracingContext(backend=backend)
    span = tracing.start_span(name="POST /v1/chat/completions", trace_id="4bf92f3577b34da6a3ce929d0e0e4736",
                              observation_type=observation_type)
    tracing.set_llm_attributes(span, **fields)
    tracing.end_span(span)
    backend.flush()
    [recorded] = [s for s in exporter.get_finished_spans() if s.name == "POST /v1/chat/completions"]
    return dict(recorded.attributes)


def test_a_chat_call_is_a_langfuse_generation_with_its_model_usage_and_cost(real_langfuse):
    backend, exporter = real_langfuse
    attributes = _recorded(backend, exporter, "generation", model="claude-sonnet-5-5", provider="anthropic",
                           input_tokens=1000, output_tokens=100, cache_read_tokens=600, cost=0.0123,
                           cost_status="priced")
    assert attributes["langfuse.observation.type"] == "generation"
    assert attributes["langfuse.observation.model.name"] == "claude-sonnet-5-5"
    assert json.loads(attributes["langfuse.observation.cost_details"]) == {"total": 0.0123}
    assert json.loads(attributes["langfuse.observation.usage_details"]) == \
        {"input": 400, "input_cache_read": 600, "output": 100, "total": 1100}


def test_a_failed_call_is_an_error_observation(real_langfuse):
    backend, exporter = real_langfuse
    attributes = _recorded(backend, exporter, "generation", provider="anthropic", status_code=502,
                           error_type="upstream_error")
    assert attributes["langfuse.observation.level"] == "ERROR"
    assert attributes["langfuse.observation.status_message"] == "upstream_error"


def test_a_caller_s_own_4xx_is_a_warning_observation_not_an_error(real_langfuse):
    backend, exporter = real_langfuse
    attributes = _recorded(backend, exporter, "generation", status_code=402, error_type="budget_exceeded")
    assert attributes["langfuse.observation.level"] == "WARNING"
    assert attributes["langfuse.observation.status_message"] == "budget_exceeded"


def test_a_provider_failure_under_a_stream_s_200_is_an_error_observation(real_langfuse):
    backend, exporter = real_langfuse
    attributes = _recorded(backend, exporter, "generation", status_code=200, error_type="upstream_error")
    assert attributes["langfuse.observation.level"] == "ERROR"


def test_every_provider_rate_limited_is_an_error_observation_though_its_status_is_a_429(real_langfuse):
    # Langfuse records no attempts, so the request's level is the only place this outage shows.
    backend, exporter = real_langfuse
    attributes = _recorded(backend, exporter, "generation", provider="anthropic", status_code=429,
                           error_type="rate_limit_exceeded", error_cause="provider_rate_limited")
    assert attributes["langfuse.observation.level"] == "ERROR"
    assert attributes["langfuse.observation.status_message"] == "rate_limit_exceeded"


def test_a_tenant_s_spent_quota_stays_a_warning_observation_though_its_status_is_a_429(real_langfuse):
    # The caller's own 429 that reaches tracing. The gateway's limiter refuses outside
    # tracing_middleware, so its 429 has no observation at all (R2-N2).
    backend, exporter = real_langfuse
    attributes = _recorded(backend, exporter, "generation", status_code=429, error_type="quota_exceeded",
                           error_cause="quota")
    assert attributes["langfuse.observation.level"] == "WARNING"


def test_a_request_that_is_not_a_model_call_stays_a_span(real_langfuse):
    backend, exporter = real_langfuse
    attributes = _recorded(backend, exporter, "span", status_code=200)
    assert attributes["langfuse.observation.type"] == "span"
