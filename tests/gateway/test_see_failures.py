"""A failed call is as visible as a good one: in the logs, the spans and the metrics (package 10, SEE-FAILURES).

Each test drives the real app through the harness, with fake providers,
and reads what an operator would read: the JSON lines on stdout, the spans
an OTLP exporter would receive, and the Prometheus samples.
"""
import json
import logging

import pytest
from opentelemetry import trace as otel_trace
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import SpanKind, StatusCode
from prometheus_client import REGISTRY

from app.adapters.errors import ProviderError
from app.adapters.stream_events import StreamStart, TextDelta
from app.auth.keys import Limits
from app.core.config import settings
from app.gateway.middleware import METRICS_PATH, PUBLIC_PATHS
from app.gateway.models import InferRouteUsage
from app.gateway.readiness import Readiness, ReadyCheck
from app.gateway.tenancy import tenant_id_for_name
from app.main import bodies_in_flight
from app.observability.access_log import PROBES_AND_SCRAPES, _AccessLine, _Response
from app.observability.logs import configure_logging
from app.observability.tracing import TracingContext
from app.observability.tracing_backend import NoopBackend, _langfuse_level
from app.routing.pricing import CallCost
from tests.gateway.app_harness import SONNET, FakeAdapter, reply
from tests.gateway.test_reply_held import report_of_300_kb

CHAT_ROUTE = "/v1/chat/completions"
SECRET_PROMPT = "Call jane@example.com about the 5,000 quote"


@pytest.fixture
def log_lines(capsys):
    """The JSON lines the gateway writes to stdout, as the production logging setup writes them."""
    configure_logging("INFO", "json")  # tests/conftest.py puts the old setup back afterwards
    capsys.readouterr()

    def read() -> list[dict]:
        return [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]

    return read


@pytest.fixture
def exported(harness):
    tracing = TracingContext(backend=NoopBackend())  # the SDK's provider is the global one from here on
    exporter = InMemorySpanExporter()
    otel_trace.get_tracer_provider().add_span_processor(SimpleSpanProcessor(exporter))
    harness.set_state(tracing_ctx=tracing)
    yield exporter
    exporter.shutdown()


def _access(lines: list[dict]) -> dict:
    [access] = [line for line in lines if line.get("event") == "access"]
    return access


def _attempts(lines: list[dict]) -> list[dict]:
    return [line for line in lines if line.get("event") == "provider_attempt"]


def _sample(name: str, **labels) -> float:
    return REGISTRY.get_sample_value(name, labels) or 0.0


class Counts:
    """How far some Prometheus samples moved while the block ran."""

    def __init__(self, *samples: tuple[str, dict]):
        self._samples = samples
        self._start = [_sample(name, **labels) for name, labels in samples]

    def moved(self) -> list[float]:
        return [_sample(name, **labels) - start for (name, labels), start in zip(self._samples, self._start,
                                                                                    strict=True)]


def _responses(status: int, cause: str, provider: str = "none", route: str = CHAT_ROUTE):
    return ("inferroute_http_responses_total",
            {"route": route, "status_code": str(status), "cause": cause, "provider": provider})


def _attempt_count(outcome: str, provider: str = "anthropic", family: str = "claude-sonnet-5-5"):
    return ("inferroute_provider_attempts_total", {"provider": provider, "model_family": family, "outcome": outcome})


def down() -> ProviderError:
    # A plain server error: a 503 or 529 is an overload, which is its own 503
    # provider_overloaded since package 16 (test below).
    return ProviderError.unavailable("anthropic", "internal error", status=500)


def overloaded() -> ProviderError:
    return ProviderError.unavailable("anthropic", "overloaded", status=503)


# -- logs (OBS-02, OP-09) ----------------------------------------------------


@pytest.mark.asyncio
async def test_a_served_request_writes_one_json_access_line_with_its_ids_provider_and_cost(harness, log_lines):
    harness.keys_mode()
    key = await harness.issue("acme")
    harness.sonnet(reply())
    r = await harness.chat(key, max_tokens=50, messages=[{"role": "user", "content": SECRET_PROMPT}])
    assert r.status_code == 200
    lines = log_lines()
    access = _access(lines)
    [row] = harness.usage_rows
    assert (access["level"], access["logger"]) == ("INFO", "inferroute.access")
    assert access["request_id"] == r.headers["x-request-id"] == row["request_id"]
    assert access["trace_id"] == r.headers["x-trace-id"]
    assert (access["tenant_id"], access["key_id"]) == (row["tenant_id"], row["key_id"])
    assert (access["method"], access["route"], access["status"], access["cause"]) == ("POST", CHAT_ROUTE, 200, "none")
    assert (access["provider"], access["model"]) == ("anthropic", "claude-sonnet-5-5")
    assert access["cost_usd"] == pytest.approx(r.json()["cost_usd"]) and access["cost_status"] == "priced"
    assert access["duration_ms"] >= 0 and "time" in access
    # No prompt or answer text on any line (package 9's rule).
    assert not any("jane@example.com" in json.dumps(line) for line in lines)


@pytest.mark.asyncio
@pytest.mark.parametrize("path", sorted(PROBES_AND_SCRAPES))
async def test_a_probe_or_a_scrape_that_is_answered_leaves_a_count_and_neither_a_line_nor_a_span(
        harness, log_lines, exported, path):
    """RUN-N3: an idle instance wrote some 30,000 lines and spans a day, all of them "all is well"."""
    harness.open_mode()
    harness.sonnet()
    count, labels = _responses(200, "none", route=path)
    before = _sample(count, **labels)
    assert (await harness.request("GET", path)).status_code == 200
    assert _sample(count, **labels) == before + 1
    assert [line for line in log_lines() if line.get("event") == "access"] == []
    assert exported.get_finished_spans() == ()


@pytest.mark.asyncio
async def test_a_failed_probe_and_a_refused_scrape_keep_their_line(harness, log_lines):
    async def down():
        raise ConnectionError("refused")

    harness.set_state(readiness=Readiness([ReadyCheck("redis", down)], timeout_s=1))
    assert (await harness.request("GET", "/v1/health/ready")).status_code == 503
    access = _access(log_lines())
    assert (access["level"], access["route"], access["status"]) == ("WARNING", "/v1/health/ready", 503)
    harness.keys_mode()
    assert (await harness.request("GET", "/metrics")).status_code == 401
    assert _access(log_lines())["cause"] == "authentication"


def test_the_quiet_paths_are_the_probes_and_the_scrape():
    assert PROBES_AND_SCRAPES == PUBLIC_PATHS | {METRICS_PATH}


@pytest.mark.asyncio
async def test_an_auto_request_routed_by_the_production_strategy_logs_no_prompt_text(harness, capsys):
    from app.routing.complexity_classifier import ComplexityClassifier
    from app.routing.provider_registry import ProviderRegistry
    from app.routing.routing_service import RoutingService
    from app.routing.strategies import IntelligenceAware
    from app.resilience.circuit_breaker import CircuitBreaker

    configure_logging("DEBUG", "json")  # every level: no line may carry tenant content
    capsys.readouterr()
    harness.keys_mode()
    key = await harness.issue("acme")
    registry = ProviderRegistry(strategy=IntelligenceAware(classifier=ComplexityClassifier()))  # as app/main.py
    registry.register("anthropic", FakeAdapter(reply()), base_url="", default_model=SONNET[0],
                      model_patterns=SONNET[1])
    service = RoutingService(registry)
    service.register_circuit_breaker("anthropic", CircuitBreaker("anthropic", failure_threshold=5,
                                                                 cooldown_seconds=30))
    harness.set_state(registry=registry, routing_service=service)
    r = await harness.chat(key, model="auto", max_tokens=50, messages=[{"role": "user", "content": SECRET_PROMPT}])
    assert r.status_code == 200
    lines = [json.loads(text) for text in capsys.readouterr().out.splitlines() if text.startswith("{")]
    assert any(line.get("event") == "access" for line in lines)
    assert not [line for line in lines if "jane@example.com" in json.dumps(line)]


@pytest.mark.asyncio
async def test_a_refusal_before_any_route_still_gets_its_access_line(harness, log_lines):
    harness.keys_mode()
    r = await harness.chat(max_tokens=50)  # no key
    assert r.status_code == 401
    access = _access(log_lines())
    assert access["request_id"] == r.headers["x-request-id"]
    assert (access["status"], access["cause"], access["route"]) == (401, "authentication", CHAT_ROUTE)
    assert access["error_code"] == r.json()["error"]["code"]


@pytest.mark.asyncio
async def test_a_failed_provider_attempt_is_a_warning_with_the_provider_and_the_request_id(harness, log_lines):
    harness.open_mode()
    harness.sonnet(down())
    r = await harness.chat(max_tokens=50)
    assert r.status_code == 502
    lines = log_lines()
    [attempt] = _attempts(lines)
    assert attempt["level"] == "WARNING" and attempt["request_id"] == r.headers["x-request-id"]
    assert (attempt["provider"], attempt["model"], attempt["outcome"], attempt["status"]) == \
        ("anthropic", "claude-sonnet-5-5", "provider_error", 500)
    access = _access(lines)
    assert (access["level"], access["status"], access["cause"], access["provider"], access["error_code"]) == \
        ("WARNING", 502, "provider_error", "anthropic", "upstream_error")


@pytest.mark.asyncio
async def test_each_attempt_of_a_failover_has_its_own_line(harness, log_lines):
    harness.open_mode()
    harness.providers(anthropic=(*SONNET, FakeAdapter(down())),
                      openai=("gpt-4o-mini", ("gpt-*",), FakeAdapter(reply(model="gpt-4o-mini", provider="openai"))))
    for _ in range(2):  # round robin: one of the two requests tries anthropic first
        r = await harness.chat(model="auto", max_tokens=50)
        assert r.status_code == 200
        lines = log_lines()
        if _attempts(lines):
            break
    [failed] = _attempts(lines)
    assert (failed["provider"], failed["outcome"], failed["request_id"]) == \
        ("anthropic", "provider_error", r.headers["x-request-id"])
    assert (_access(lines)["status"], _access(lines)["provider"]) == (200, "openai")


@pytest.mark.asyncio
async def test_a_billed_reply_the_caller_could_not_use_puts_its_charge_on_the_access_line(harness, log_lines):
    harness.keys_mode()
    harness.sonnet(ProviderError.unusable_reply("anthropic", "broke the schema", code="schema_validation_failed",
                                                billed=reply()))
    r = await harness.chat(await harness.issue("acme"), max_tokens=50)
    assert r.status_code == 502
    [row] = harness.usage_rows
    access = _access(log_lines())
    assert row["routing_decision"] == "attempt:unusable" and row["cost_usd"] > 0
    assert (access["cost_usd"], access["cost_status"]) == (pytest.approx(row["cost_usd"]), "priced")


@pytest.mark.asyncio
async def test_an_unanswered_attempt_says_its_cost_is_unknown_on_the_access_line(harness, log_lines):
    harness.keys_mode()
    harness.sonnet(ProviderError.no_answer("anthropic", "timed out waiting for the provider",
                                           model="claude-sonnet-5-5"))
    r = await harness.chat(await harness.issue("acme"), max_tokens=50)
    assert r.status_code == 504
    [row] = harness.usage_rows
    access = _access(log_lines())
    assert (row["cost_usd"], row["cost_status"]) == (None, "unknown")
    assert (access["cost_usd"], access["cost_status"]) == (None, "unknown")


PRICED, UNKNOWN = CallCost(usd=0.004, status="priced"), CallCost(usd=None, status="unknown")


@pytest.mark.parametrize(("first", "second", "total"), [(PRICED, CallCost(usd=0.002, status="priced"), (0.006, "priced")),
                                                        (PRICED, UNKNOWN, (None, "unknown")),
                                                        (UNKNOWN, PRICED, (None, "unknown"))])
def test_several_billed_attempts_add_up_and_one_unknown_makes_the_total_unknown(first, second, total):
    from app.gateway.routes import _note_attempt_cost
    from app.observability.access_log import noted
    from app.observability.logs import bind_request_state, unbind_request_state

    token = bind_request_state({})
    try:
        _note_attempt_cost(first)
        _note_attempt_cost(second)
        so_far = noted()
    finally:
        unbind_request_state(token)
    assert (so_far["cost_usd"], so_far["cost_status"]) == total  # 0.004 + 0.002 is exact once rounded to 8 places


@pytest.mark.asyncio
async def test_a_gateway_failure_s_error_line_carries_the_request_id_the_caller_got(harness, log_lines):
    class BrokenRAG:
        async def query_with_usage(self, tenant_id, namespace, query, top_k=None):
            raise ConnectionRefusedError(61, "redis-rag.internal:6379 refused")

    harness.open_mode()
    harness.sonnet(reply())
    harness.set_state(rag_service=BrokenRAG())
    r = await harness.chat(max_tokens=50, namespace="docs")
    assert r.status_code == 500
    lines = log_lines()
    [error] = [line for line in lines if line["level"] == "ERROR"]
    # README: the X-Request-Id "finds the detail in the logs".
    assert error["request_id"] == r.headers["x-request-id"] and "redis-rag" in error["message"]
    assert "traceback" in error
    assert (_access(lines)["cause"], _access(lines)["error_code"]) == ("internal", "internal_error")


@pytest.mark.asyncio
async def test_a_stream_that_finishes_gets_its_access_line_and_is_counted(harness, log_lines):
    """It got neither: the line's cause was worked out from a None status, a TypeError the middleware swallowed."""
    harness.open_mode()
    harness.sonnet()
    r = await harness.chat(max_tokens=50, stream=True)
    assert r.status_code == 200 and "[DONE]" in r.text
    access = _access(log_lines())
    assert (access["level"], access["status"], access["stream_outcome"], access["cause"], access["error_code"]) == \
        ("INFO", 200, "finished", "none", None)
    assert access["provider"] == "anthropic" and access["cost_status"] == "priced"


@pytest.mark.asyncio
async def test_a_stream_that_breaks_off_says_so_on_its_access_line(harness, log_lines):
    harness.open_mode()
    harness.sonnet([StreamStart("chatcmpl-1", "claude-sonnet-5-5", usage=InferRouteUsage(input_tokens=5,
                                                                                         output_tokens=0)),
                    TextDelta("half"), down()])
    r = await harness.chat(max_tokens=50, stream=True)
    # Changed on purpose (package 6): a stream cut off part-way says it may be billed.
    assert r.status_code == 200 and "stream_cut_off_maybe_billed" in r.text
    access = _access(log_lines())
    assert (access["status"], access["stream_outcome"], access["error_code"], access["cause"], access["billed"]) == \
        (200, "upstream_error", "stream_cut_off_maybe_billed", "provider_error", "maybe")
    assert access["level"] == "WARNING"


def test_the_text_format_carries_the_same_ids(capsys):
    from app.observability.logs import bind_request_state, unbind_request_state

    configure_logging("INFO", "text")
    token = bind_request_state({"request_id": "req_abc"})
    try:
        logging.getLogger("inferroute").info("hello")
    finally:
        unbind_request_state(token)
    out = capsys.readouterr().out
    assert "INFO inferroute hello" in out and "request_id=req_abc" in out


def test_a_line_written_outside_a_request_has_no_request_ids(capsys):
    configure_logging("INFO", "json")
    logging.getLogger("inferroute").warning("startup %s", "done")
    [line] = [json.loads(text) for text in capsys.readouterr().out.splitlines()]
    assert (line["level"], line["message"]) == ("WARNING", "startup done") and "request_id" not in line


def test_a_line_holding_a_lone_surrogate_is_still_written(capsys):
    configure_logging("INFO", "json")
    logging.getLogger("inferroute").warning("tool output %s", "file-\udcff.txt")
    [line] = [json.loads(text) for text in capsys.readouterr().out.splitlines()]
    assert line["message"] == "tool output file-\udcff.txt"


def test_configuring_twice_leaves_one_handler_and_the_gateway_s_info_lines_on(capsys):
    configure_logging("INFO", "json")
    configure_logging("INFO", "json")
    logging.getLogger("inferroute.something").info("one line")
    assert len(capsys.readouterr().out.splitlines()) == 1
    assert logging.getLogger("uvicorn.access").disabled  # the gateway writes its own access line


def test_an_unknown_log_format_is_refused():
    with pytest.raises(ValueError):
        configure_logging("INFO", "xml")


@pytest.mark.asyncio
async def test_a_usage_replay_started_by_a_request_does_not_log_under_that_request(monkeypatch, capsys):
    from app.gateway import usage_writer
    from app.observability.logs import bind_request_state, unbind_request_state

    configure_logging("INFO", "json")

    class AcceptingDB:
        async def get_pool(self):
            class Pool:
                def acquire(self):
                    from contextlib import asynccontextmanager

                    @asynccontextmanager
                    async def conn():
                        class Conn:
                            async def execute(self, sql, *args):
                                return None

                            async def executemany(self, sql, many):
                                return None
                        yield Conn()
                    return conn()
            return Pool()

    usage_writer._outbox.append({"row": {"tenant_id": "t", "provider": "p", "model": "m", "input_tokens": 1,
                                   "output_tokens": 1, "request_id": "req_old",
                                   "row_id": "0b5f7c1e-7d0a-4e7e-8a43-6c1d2f3a4b5c"},
                           "created_at": "2026-12-24T09:30:00+00:00"})
    monkeypatch.setattr(usage_writer, "db", AcceptingDB())
    usage_writer._spooled.add("0b5f7c1e-7d0a-4e7e-8a43-6c1d2f3a4b5c")  # kept through an outage
    token = bind_request_state({"request_id": "req_now"})
    try:
        usage_writer.start_usage_replay()
    finally:
        unbind_request_state(token)
    await usage_writer._writer._task  # the writer runs off the request path (it was routes._replay_task)
    lines = [json.loads(text) for text in capsys.readouterr().out.splitlines() if text.startswith("{")]
    [wrote] = [line for line in lines if "usage rows kept" in line["message"]]
    assert "request_id" not in wrote


@pytest.mark.asyncio
async def test_a_late_migration_started_from_a_request_does_not_log_under_that_request(monkeypatch, capsys):
    # get_pool() starts it from a request's path, and it can retry for minutes after that request is over.
    from app.core.database import db
    from app.observability.logs import bind_request_state, unbind_request_state

    configure_logging("INFO", "json")
    capsys.readouterr()
    monkeypatch.setattr(db, "_background", None)

    async def late_migration():
        logging.getLogger("inferroute").warning("Late migration still failing; retrying")

    token = bind_request_state({"request_id": "req_of_acme", "tenant_id": "acme"})
    try:
        db._run_in_background(late_migration())
    finally:
        unbind_request_state(token)
    await db.wait_for_background()
    lines = [json.loads(text) for text in capsys.readouterr().out.splitlines() if text.startswith("{")]
    [wrote] = [line for line in lines if "Late migration" in line["message"]]
    assert "request_id" not in wrote and "tenant_id" not in wrote


# -- spans (OBS-03, OBS-11) --------------------------------------------------


def _spans(exported):
    spans = exported.get_finished_spans()
    [request_span] = [span for span in spans if span.kind == SpanKind.SERVER]
    attempts = [span for span in spans if span.kind == SpanKind.CLIENT]
    for attempt in attempts:
        assert attempt.parent is not None and attempt.parent.span_id == request_span.context.span_id
        assert attempt.context.trace_id == request_span.context.trace_id
    return request_span, attempts


@pytest.mark.asyncio
async def test_a_502_is_an_error_span_naming_the_provider_with_a_failed_child_attempt(harness, exported):
    harness.open_mode()
    harness.sonnet(down())
    r = await harness.chat(max_tokens=50)
    assert r.status_code == 502
    request_span, [attempt] = _spans(exported)
    assert request_span.status.status_code == StatusCode.ERROR
    attributes = request_span.attributes
    assert (attributes["error.type"], attributes["http.response.status_code"]) == ("upstream_error", 502)
    assert (attributes["gen_ai.provider.name"], attributes["gen_ai.request.model"]) == \
        ("anthropic", "claude-sonnet-5-5")
    assert attributes["inferroute.request_id"] == r.headers["x-request-id"]
    assert attempt.name == "chat claude-sonnet-5-5" and attempt.status.status_code == StatusCode.ERROR
    assert (attempt.attributes["error.type"], attempt.attributes["http.response.status_code"]) == \
        ("provider_error", 500)
    assert attempt.attributes["gen_ai.operation.name"] == "chat"


@pytest.mark.asyncio
@pytest.mark.parametrize("held_by, status, error, cause", [
    ("nobody", 200, None, None), ("its tenant", 429, "tenant_concurrency_limit", "rate_limited"), ("others", 503, "gateway_overloaded", "unavailable")])
async def test_a_reply_refused_in_its_place_has_the_refusal_on_its_span(held_by, status, error, cause, harness, exported, monkeypatch):
    """The route had its 200 ready, and the span said so of a caller who got a 429."""
    report_of_300_kb(monkeypatch)
    harness.keys_mode()
    key, tenant = await harness.issue("acme"), tenant_id_for_name("acme")
    unread = {"nobody": 0, "its tenant": settings.max_body_bytes_in_flight_per_tenant, "others": 0}[held_by]
    of_others = settings.max_body_bytes_in_flight if held_by == "others" else 0
    bodies_in_flight.add_unread(tenant, unread)
    bodies_in_flight.add("others", announced=0, arrived=of_others)
    try:
        r = await harness.request("GET", "/v1/usage", key=key)
    finally:
        bodies_in_flight.add_unread(tenant, -unread)
        bodies_in_flight.add("others", announced=0, arrived=-of_others)
    request_span, _ = _spans(exported)
    said = [request_span.attributes.get(name) for name in ("http.response.status_code", "error.type", "inferroute.error.cause")]
    assert r.status_code == status and said == [status, error, cause]
    assert (request_span.status.status_code == StatusCode.ERROR) == (status == 503)


@pytest.mark.asyncio
async def test_a_failover_shows_both_attempts(harness, exported):
    harness.open_mode()
    harness.providers(anthropic=(*SONNET, FakeAdapter(down())),
                      openai=("gpt-4o-mini", ("gpt-*",), FakeAdapter(reply(model="gpt-4o-mini", provider="openai"))))
    for _ in range(2):  # round robin: one of the two requests tries anthropic first
        exported.clear()
        r = await harness.chat(model="auto", max_tokens=50)
        assert r.status_code == 200
        request_span, attempts = _spans(exported)
        if len(attempts) == 2:
            break
    assert [a.attributes["gen_ai.provider.name"] for a in attempts] == ["anthropic", "openai"]
    assert [a.status.status_code for a in attempts] == [StatusCode.ERROR, StatusCode.UNSET]
    assert attempts[1].attributes["gen_ai.response.model"] == "gpt-4o-mini"
    assert attempts[1].attributes["gen_ai.usage.input_tokens"] == 1000
    assert request_span.status.status_code == StatusCode.OK


@pytest.mark.asyncio
async def test_a_good_call_s_span_uses_the_genai_names_once(harness, exported):
    harness.open_mode()
    harness.sonnet(reply())
    r = await harness.chat(max_tokens=50)
    request_span, [attempt] = _spans(exported)
    attributes = request_span.attributes
    assert attributes["gen_ai.operation.name"] == "chat"
    assert (attributes["gen_ai.response.model"], attributes["gen_ai.response.finish_reasons"]) == \
        ("claude-sonnet-5-5", ("stop",))
    assert (attributes["gen_ai.usage.input_tokens"], attributes["gen_ai.usage.output_tokens"]) == (1000, 200)
    assert attributes["inferroute.cost_usd"] == pytest.approx(r.json()["cost_usd"])
    assert (attributes["http.request.method"], attributes["http.route"], attributes["http.response.status_code"]) \
        == ("POST", CHAT_ROUTE, 200)
    # Each fact once: no llm.* copies, no bare names.
    assert not [name for name in attributes if name.startswith("llm.") or "." not in name]
    assert request_span.status.status_code == StatusCode.OK and attempt.status.status_code == StatusCode.UNSET


@pytest.mark.asyncio
async def test_a_stream_that_breaks_off_is_an_error_span(harness, exported):
    harness.open_mode()
    harness.sonnet([StreamStart("chatcmpl-1", "claude-sonnet-5-5"), TextDelta("half"), down()])
    r = await harness.chat(max_tokens=50, stream=True)
    assert r.status_code == 200 and "stream_cut_off_maybe_billed" in r.text  # changed on purpose (package 6)
    request_span, [attempt] = _spans(exported)
    assert request_span.status.status_code == StatusCode.ERROR
    assert request_span.attributes["error.type"] == "stream_cut_off_maybe_billed"
    assert attempt.status.status_code == StatusCode.UNSET  # the stream started: that attempt succeeded


@pytest.mark.asyncio
async def test_a_stream_that_breaks_off_names_the_access_line_s_cause_on_its_span(harness, exported, log_lines):
    # Under its 200 the span had error.type and no cause, so a trace tool grouping failures by
    # inferroute.error.cause missed the one failure class that only shows under a 200 (R2-N3).
    backend = EndRecordingBackend()
    harness.set_state(tracing_ctx=TracingContext(backend=backend))
    harness.open_mode()
    harness.sonnet([StreamStart("chatcmpl-1", "claude-sonnet-5-5"), TextDelta("half"),
                    ProviderError.from_status("anthropic", status=429, message="rate limited")])
    r = await harness.chat(max_tokens=50, stream=True)
    assert r.status_code == 200 and "stream_cut_off_maybe_billed" in r.text  # changed on purpose (package 6)
    request_span, _ = _spans(exported)
    [ended] = backend.ended
    cause = _access(log_lines())["cause"]
    assert cause == "provider_error"
    assert request_span.attributes["inferroute.error.cause"] == ended.error_cause == cause


@pytest.mark.asyncio
async def test_a_crash_inside_the_gateway_is_an_error_span(harness, exported):
    class BrokenRAG:
        async def query_with_usage(self, tenant_id, namespace, query, top_k=None):
            raise ConnectionError("down")

    harness.open_mode()
    harness.sonnet(reply())
    harness.set_state(rag_service=BrokenRAG())
    r = await harness.chat(max_tokens=50, namespace="docs")
    assert r.status_code == 500
    request_span, _ = _spans(exported)
    assert request_span.status.status_code == StatusCode.ERROR
    assert request_span.attributes["error.type"] == "internal_error"


async def _crash():
    raise RuntimeError("a bug inside a handler")


@pytest.mark.asyncio
async def test_an_unhandled_crash_is_an_error_span_and_a_500_access_line(harness, exported, log_lines, monkeypatch):
    import httpx
    from app.main import app

    harness.open_mode()
    monkeypatch.setattr(app.router, "routes", [*app.router.routes])  # the extra route goes with the test
    app.add_api_route("/v1/test-crash", _crash, methods=["GET"])
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
                                 base_url="http://test") as client:
        r = await client.get("/v1/test-crash")
    assert r.status_code == 500
    [request_span] = exported.get_finished_spans()
    assert request_span.status.status_code == StatusCode.ERROR
    assert (request_span.attributes["error.type"], request_span.attributes["http.response.status_code"]) == \
        ("internal_error", 500)
    assert request_span.attributes["inferroute.error.cause"] == "internal"
    lines = log_lines()
    access = _access(lines)
    assert (access["status"], access["cause"], access["request_id"]) == (500, "internal", r.headers["x-request-id"])
    assert any(line["level"] == "ERROR" and line.get("request_id") == r.headers["x-request-id"] for line in lines)


async def _bad_body(harness):
    harness.open_mode()
    harness.sonnet(reply())
    return await harness.chat(max_tokens=-5)


async def _spent_budget(harness):
    harness.keys_mode()
    harness.budgets()
    await harness.keys.set_tenant_limits("acme", Limits(daily_usd=0.000001))
    harness.sonnet(reply())
    return await harness.chat(await harness.issue("acme"), max_tokens=50)


async def _quota(harness):
    harness.keys_mode()
    harness.quotas()
    await harness.keys.set_tenant_limits("acme", Limits(daily_tokens=10))
    harness.sonnet(reply())
    return await harness.chat(await harness.issue("acme"), max_tokens=50)


@pytest.mark.asyncio
@pytest.mark.parametrize(("refuse", "status", "code"), [(_bad_body, 400, "invalid_value"),
                                                        (_spent_budget, 402, None),
                                                        (_quota, 400, "request_exceeds_quota")])
async def test_a_caller_s_own_4xx_names_its_code_but_is_not_an_error_span(harness, exported, refuse, status, code):
    # OpenTelemetry's HTTP conventions leave a SERVER span's status unset for a 4xx:
    # a caller's mistake or a tenant's limit must not count in the gateway's error rate.
    r = await refuse(harness)
    assert r.status_code == status
    code = code or r.json()["error"]["code"]
    assert r.json()["error"]["code"] == code
    request_span, attempts = _spans(exported)
    assert attempts == [] and request_span.attributes["error.type"] == code
    assert request_span.attributes["http.response.status_code"] == status
    assert request_span.status.status_code == StatusCode.UNSET


class EndRecordingBackend(NoopBackend):
    """Keeps each span as the backend is handed it at its end, as Langfuse's backend reads it."""

    def __init__(self):
        self.ended: list = []

    def end_span(self, span):
        self.ended.append(span)
        super().end_span(span)


@pytest.mark.asyncio
async def test_every_provider_rate_limited_is_a_429_whose_span_names_the_provider_s_failure(harness, exported):
    # The 429 is the provider account's limit, not the caller's mistake. The SERVER span keeps
    # OpenTelemetry's 4xx rule (status unset), so it must say why: inferroute.error.cause, the
    # attempt's ERROR CLIENT span, and an ERROR level for Langfuse, which sees no attempts.
    backend = EndRecordingBackend()
    harness.set_state(tracing_ctx=TracingContext(backend=backend))
    harness.open_mode()
    harness.sonnet(ProviderError.from_status("anthropic", status=429, message="rate limited"))
    r = await harness.chat(max_tokens=50)
    assert (r.status_code, r.json()["error"]["code"]) == (429, "rate_limit_exceeded")
    request_span, [attempt] = _spans(exported)
    assert request_span.status.status_code == StatusCode.UNSET
    assert (request_span.attributes["error.type"], request_span.attributes["inferroute.error.cause"]) == \
        ("rate_limit_exceeded", "provider_rate_limited")
    assert attempt.status.status_code == StatusCode.ERROR
    [ended] = backend.ended
    assert ended.error_cause == "provider_rate_limited" and _langfuse_level(ended) == "ERROR"


def test_a_noted_cause_never_makes_a_failure_of_an_answer():
    def cause(status: int) -> str:
        return _AccessLine({"path": "/", "type": "http"}, {}, _Response(status=status), 0.1,
                           {"cause": "told_to_wait"}).fields()["cause"]

    assert (cause(200), cause(429)) == ("none", "told_to_wait")


@pytest.mark.asyncio
async def test_a_call_into_the_wait_only_its_tenant_was_told_says_so_on_its_span(harness, exported):
    harness.open_mode()
    harness.sonnet(ProviderError.from_status("anthropic", status=429, message="rate limited", retry_after_s=30))
    causes = []
    for _ in range(2):
        assert (await harness.chat(max_tokens=50)).status_code == 429
        request_span, _ = _spans(exported)
        causes.append(request_span.attributes["inferroute.error.cause"])
        exported.clear()
    assert causes == ["provider_rate_limited", "told_to_wait"]


@pytest.mark.asyncio
async def test_every_provider_rate_limited_is_a_warning_access_line_as_it_is_an_error_in_langfuse(harness,
                                                                                                log_lines):
    # The access line said INFO for this 429 while Langfuse said ERROR: a log alert on WARNING
    # missed a provider rate-limit outage (R2-N1). It is the provider's failure, not the caller's.
    harness.open_mode()
    harness.sonnet(ProviderError.from_status("anthropic", status=429, message="rate limited"))
    r = await harness.chat(max_tokens=50)
    assert r.status_code == 429
    access = _access(log_lines())
    assert (access["level"], access["cause"]) == ("WARNING", "provider_rate_limited")


@pytest.mark.asyncio
async def test_a_caller_s_own_4xx_names_a_cause_that_is_not_a_provider_s(harness, exported):
    backend = EndRecordingBackend()
    harness.set_state(tracing_ctx=TracingContext(backend=backend))
    r = await _bad_body(harness)
    assert r.status_code == 400
    request_span, _ = _spans(exported)
    assert request_span.attributes["inferroute.error.cause"] == "invalid_request"
    [ended] = backend.ended
    assert _langfuse_level(ended) == "WARNING"


@pytest.mark.asyncio
async def test_a_traceparent_sent_by_the_caller_is_the_trace_of_the_request_and_its_attempts(harness, exported,
                                                                                             log_lines):
    harness.open_mode()
    harness.sonnet(reply())
    trace_id = "4bf92f3577b34da6a3ce929d0e0e4736"
    r = await harness.chat(max_tokens=50, headers={"traceparent": f"00-{trace_id}-00f067aa0ba902b7-01"})
    request_span, [attempt] = _spans(exported)
    assert f"{request_span.context.trace_id:032x}" == trace_id == r.headers["x-trace-id"]
    assert _access(log_lines())["trace_id"] == trace_id


class TypeRecordingBackend(NoopBackend):
    def __init__(self):
        self.types: dict[str, str] = {}

    def start_span(self, name, trace_id=None, parent_id="", attributes=None, observation_type="span"):
        self.types[name] = observation_type
        return super().start_span(name, trace_id=trace_id, parent_id=parent_id, attributes=attributes)


@pytest.mark.asyncio
async def test_a_chat_call_asks_the_backend_for_a_generation_and_other_routes_for_a_span(harness):
    backend = TypeRecordingBackend()
    harness.set_state(tracing_ctx=TracingContext(backend=backend))
    harness.open_mode()
    harness.sonnet(reply())
    await harness.chat(max_tokens=50)
    await harness.request("GET", "/v1/models")
    assert backend.types == {"POST /v1/chat/completions": "generation", "GET /v1/models": "span"}


# -- metrics (OBS-05) --------------------------------------------------------


@pytest.mark.asyncio
async def test_a_provider_failure_is_counted_under_its_provider_and_cause(harness):
    harness.open_mode()
    harness.sonnet(down())
    counts = Counts(_responses(502, "provider_error", "anthropic"), _attempt_count("provider_error"),
                    ("inferroute_http_request_duration_seconds_count", {"route": CHAT_ROUTE,
                                                                        "cause": "provider_error"}),
                    ("inferroute_provider_attempt_duration_seconds_count", {"provider": "anthropic",
                                                                            "outcome": "provider_error"}))
    r = await harness.chat(max_tokens=50)
    assert r.status_code == 502
    assert counts.moved() == [1, 1, 1, 1]


def _request_totals() -> dict[tuple[str, str], float]:
    totals: dict[tuple[str, str], float] = {}
    for metric in REGISTRY.collect():
        for sample in metric.samples if metric.name == "inferroute_request" else ():
            if sample.name.endswith("_total"):
                key = (sample.labels["provider"], sample.labels["status"])
                totals[key] = totals.get(key, 0.0) + sample.value
    return totals


@pytest.mark.asyncio
async def test_the_request_counter_names_the_provider_that_failed_not_unknown(harness):
    harness.open_mode()
    harness.sonnet(down())
    before = _request_totals()
    r = await harness.chat(max_tokens=50)
    assert r.status_code == 502
    moved = {key for key, value in _request_totals().items() if value != before.get(key, 0.0)}
    assert moved == {("anthropic", "error")}


@pytest.mark.asyncio
async def test_a_tenant_s_spent_budget_is_not_counted_as_a_provider_failure(harness):
    harness.keys_mode()
    harness.budgets()
    await harness.keys.set_tenant_limits("acme", Limits(daily_usd=0.000001))
    harness.sonnet(reply())
    counts = Counts(_responses(402, "budget"), _responses(502, "provider_error", "anthropic"))
    r = await harness.chat(await harness.issue("acme"), max_tokens=50)
    assert r.status_code == 402
    assert counts.moved() == [1, 0]


@pytest.mark.asyncio
async def test_quota_refusals_are_counted(harness):
    harness.keys_mode()
    harness.quotas()
    await harness.keys.set_tenant_limits("acme", Limits(daily_tokens=1000))
    harness.sonnet(reply())  # uses 1,200 tokens: the day's quota is gone after one call
    key = await harness.issue("acme")
    first = await harness.chat(key, max_tokens=100)
    tenant_id = harness.usage_rows[0]["tenant_id"]
    counts = Counts(("inferroute_quota_exceeded_total", {"tenant_id": tenant_id}), _responses(429, "quota"),
                    _responses(400, "quota"))
    second = await harness.chat(key, max_tokens=100)
    too_large = await harness.chat(key, max_tokens=5000)  # more than the whole day: a 400
    assert (first.status_code, second.status_code, too_large.status_code) == (200, 429, 400)
    assert (second.json()["error"]["code"], too_large.json()["error"]["code"]) == \
        ("quota_exceeded", "request_exceeds_quota")
    assert counts.moved() == [2, 1, 1]


@pytest.mark.asyncio
async def test_a_caller_s_bad_body_and_the_gateway_s_own_rate_limit_have_causes_of_their_own(harness):
    harness.keys_mode()
    harness.rate_limits()
    await harness.keys.set_tenant_limits("acme", Limits(requests_per_minute=1))
    harness.sonnet(reply())
    key = await harness.issue("acme")
    counts = Counts(_responses(400, "invalid_request"), _responses(429, "rate_limited"))
    first = await harness.request("POST", CHAT_ROUTE, key=key, content=b"{not json",
                                  headers={"content-type": "application/json"})
    second = await harness.chat(key, max_tokens=50)
    assert (first.status_code, second.status_code) == (400, 429)
    assert counts.moved() == [1, 1]


@pytest.mark.asyncio
async def test_paths_a_caller_makes_up_add_no_series(harness):
    harness.open_mode()
    before = len(list(REGISTRY.collect()))
    series = {metric.name: len(metric.samples) for metric in REGISTRY.collect()
              if metric.name == "inferroute_http_responses"}
    for i in range(30):
        r = await harness.request("GET", f"/v1/made-up-{i}")
        assert r.status_code == 404
    after = {metric.name: len(metric.samples) for metric in REGISTRY.collect()
             if metric.name == "inferroute_http_responses"}
    # One unmatched series, however many paths.
    assert after["inferroute_http_responses"] - series.get("inferroute_http_responses", 0) <= 1
    assert _sample("inferroute_http_responses_total", route="unmatched", status_code="404",
                   cause="invalid_request", provider="none") >= 30
    assert len(list(REGISTRY.collect())) == before


# -- request ids (OBS-12, the gateway's side) --------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["no_key", "unknown_path", "too_large", "provider_down"])
async def test_every_response_carries_x_request_id_errors_included(harness, case, log_lines):
    harness.keys_mode()
    harness.sonnet(down())
    key = await harness.issue("acme")
    if case == "no_key":
        r = await harness.chat(max_tokens=50)
    elif case == "unknown_path":
        r = await harness.request("GET", "/v1/nothing-here", key=key)
    elif case == "too_large":
        r = await harness.request("POST", "/v1/feedback", key=key, content=b"x" * (2 * 1024 * 1024),
                                  headers={"content-type": "application/json"})
    else:
        r = await harness.chat(key, max_tokens=50)
    assert r.status_code >= 400
    assert r.headers["x-request-id"].startswith("req_")
    assert _access(log_lines())["request_id"] == r.headers["x-request-id"]


@pytest.mark.asyncio
async def test_an_overloaded_provider_is_counted_as_a_provider_failure_of_its_own_cause(harness, log_lines):
    harness.open_mode()
    harness.sonnet(overloaded())
    counts = Counts(_responses(503, "provider_overloaded", "anthropic"))
    r = await harness.chat(max_tokens=50)
    assert (r.status_code, r.json()["error"]["code"]) == (503, "provider_overloaded")
    assert counts.moved() == [1]
    access = _access(log_lines())
    assert (access["level"], access["cause"], access["provider"]) == ("WARNING", "provider_overloaded", "anthropic")
