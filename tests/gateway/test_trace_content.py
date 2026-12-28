"""Prompt and answer text reach the trace store only for a tenant that opted in (OBS-01, SEC-G6).

A trace store has its own access rules and retention, and every tenant's
traces land in the same one, so message text stays off the span (and off
Langfuse) unless the deployer named the tenant in INFERROUTE_TRACE_CONTENT_TENANTS.
"""
import pytest
from opentelemetry import trace as otel_trace
from opentelemetry.trace import SpanKind
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from app.core.config import settings
from app.observability.tracing import TracingContext
from app.observability.tracing_backend import NoopBackend
from tests.gateway.app_harness import reply

SECRET_PROMPT = "Follow up with jane@example.com on +1-555-0100"
SECRET_ANSWER = "Dear Jane, about the 5,000 quote"


@pytest.fixture
def ended_spans(harness):
    tracing = TracingContext(backend=NoopBackend())
    ended = []
    real_end = tracing.end_span
    tracing.end_span = lambda span: (ended.append(span), real_end(span))
    harness.set_state(tracing_ctx=tracing)
    return ended


@pytest.fixture
def exported():
    TracingContext(backend=NoopBackend())  # the SDK's provider is the global one from here on
    exporter = InMemorySpanExporter()
    otel_trace.get_tracer_provider().add_span_processor(SimpleSpanProcessor(exporter))
    yield exporter
    exporter.shutdown()


async def _chat_with_secrets(harness, key=None):
    harness.sonnet(reply(content=SECRET_ANSWER))
    r = await harness.chat(key, messages=[{"role": "user", "content": SECRET_PROMPT}])
    assert r.status_code == 200
    return r


def _span_text(span) -> str:
    return " ".join(f"{k}={v}" for k, v in span.attributes.items())


def _request_span(exported):
    """The request's span; the provider attempt's child span must carry no text either."""
    spans = exported.get_finished_spans()
    [request_span] = [span for span in spans if span.kind == SpanKind.SERVER]
    [attempt_span] = [span for span in spans if span.kind == SpanKind.CLIENT]
    assert "jane@example.com" not in _span_text(attempt_span) and "5,000 quote" not in _span_text(attempt_span)
    return request_span


@pytest.mark.asyncio
async def test_no_prompt_or_answer_text_on_an_exported_span_by_default(harness, ended_spans, exported):
    harness.open_mode()
    await _chat_with_secrets(harness)
    span = _request_span(exported)
    text = _span_text(span)
    assert "jane@example.com" not in text and "5,000 quote" not in text
    assert "llm.prompt" not in span.attributes and "llm.completion" not in span.attributes
    # The backend (Langfuse's input and output) gets no text either.
    assert ended_spans[0].prompt == "" and ended_spans[0].completion == ""
    # The rest of the span is still there.
    assert span.attributes["gen_ai.provider.name"] == "anthropic"
    assert span.attributes["gen_ai.usage.output_tokens"] >= 0


@pytest.mark.asyncio
async def test_a_streamed_reply_s_span_has_no_text_by_default(harness, ended_spans, exported):
    harness.open_mode()
    harness.sonnet(reply(content=SECRET_ANSWER))
    r = await harness.chat(stream=True, messages=[{"role": "user", "content": SECRET_PROMPT}])
    assert r.status_code == 200 and "5,000 quote" in r.text
    span = _request_span(exported)
    assert "jane@example.com" not in _span_text(span) and "5,000 quote" not in _span_text(span)


@pytest.mark.asyncio
async def test_a_tenant_that_opted_in_gets_its_text_on_the_span(harness, ended_spans, exported, monkeypatch):
    harness.keys_mode()
    monkeypatch.setattr(settings, "trace_content_tenants", "beta, acme")
    await _chat_with_secrets(harness, await harness.issue("acme"))
    span = _request_span(exported)
    assert SECRET_PROMPT in span.attributes["llm.prompt"]
    assert span.attributes["llm.completion"] == SECRET_ANSWER
    assert ended_spans[0].completion == SECRET_ANSWER


@pytest.mark.asyncio
async def test_a_trace_keeps_2000_characters_of_each_text(harness, ended_spans, monkeypatch):
    harness.open_mode()
    monkeypatch.setattr(settings, "trace_content_tenants", "*")
    harness.sonnet(reply(content="b" * 3000))
    await harness.chat(messages=[{"role": "user", "content": "a" * 3000}])
    assert (ended_spans[0].prompt, ended_spans[0].completion) == ("a" * 2000, "b" * 2000)


@pytest.mark.asyncio
async def test_another_tenant_s_opt_in_does_not_cover_this_one(harness, ended_spans, exported, monkeypatch):
    harness.keys_mode()
    monkeypatch.setattr(settings, "trace_content_tenants", "beta")
    await _chat_with_secrets(harness, await harness.issue("acme"))
    span = _request_span(exported)
    assert "jane@example.com" not in _span_text(span)


@pytest.mark.asyncio
async def test_a_star_opts_every_caller_in_open_mode_too(harness, ended_spans, exported, monkeypatch):
    harness.open_mode()
    monkeypatch.setattr(settings, "trace_content_tenants", "*")
    await _chat_with_secrets(harness)
    span = _request_span(exported)
    assert SECRET_PROMPT in span.attributes["llm.prompt"]


@pytest.mark.asyncio
async def test_the_span_url_has_no_query_string(harness, ended_spans, exported):
    harness.open_mode()
    harness.sonnet(reply())
    r = await harness.request("POST", "/v1/chat/completions?note=jane@example.com",
                              json={"model": "claude-sonnet-5-5", "messages": [{"role": "user", "content": "hi"}]})
    assert r.status_code == 200
    span = _request_span(exported)
    assert "jane@example.com" not in _span_text(span)
    # Renamed on purpose (OBS-11): the stable HTTP names, url.path and url.scheme, replace http.url.
    assert (span.attributes["url.scheme"], span.attributes["url.path"]) == ("http", "/v1/chat/completions")
