"""What the Langfuse backend sends when an LLM span ends: the gateway's own cost, and token types that do not overlap.

The backend is built without its client (object.__new__), and a fake
observation records the update, so nothing is sent anywhere.
"""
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
