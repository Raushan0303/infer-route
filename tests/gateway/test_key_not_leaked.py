"""The raw API key must never leave the auth layer (IMPROVEMENTS.md §1.1).

Drives the REAL app (real middleware order, real route) through
httpx.ASGITransport with in-memory fakes, then looks for the raw key in
everything the gateway exports: Prometheus output, trace span attributes,
headers sent upstream, and the usage-log row. No Redis or Postgres needed.
"""
import uuid
from contextlib import contextmanager
from types import SimpleNamespace

import httpx
import pytest
from prometheus_client import generate_latest

from app.gateway import routes
from app.gateway.models import InferRouteResponse, InferRouteUsage
from app.gateway.tenancy import ANONYMOUS, TENANT_PREFIX, tenant_id_for_key
from app.main import app


class FakeSpan:
    def __init__(self, attributes):
        self.attributes = dict(attributes)
        self.trace_id = "0" * 32
        self.span_id = "0" * 16
        self.provider = self.request_model = ""


class FakeTracing:
    """Records every attribute set on every span (the interface of app/observability/tracing.py TracingContext)."""

    def __init__(self):
        self.seen = []

    def start_span(self, name, trace_id=None, parent_id="", attributes=None, observation_type="span"):
        self.seen.append(dict(attributes or {}))
        return FakeSpan(attributes or {})

    @contextmanager
    def active(self, span):
        yield

    def set_llm_attributes(self, span, attributes=None, **kwargs):
        self.seen.append(dict(attributes or {}))
        self.seen.append(dict(kwargs))

    def end_span(self, span):
        pass


class FakeRouting:
    """Captures the headers the gateway would send to the provider."""

    def __init__(self):
        self.extra_headers = []

    async def route(self, request, extra_headers=None, preferred_provider=None, inputs=None):
        self.extra_headers.append(dict(extra_headers or {}))
        return InferRouteResponse(
            id="x", content="ok", model="fake-model",
            usage=InferRouteUsage(input_tokens=3, output_tokens=2),
            provider="fake", latency_ms=1.0,
        )


class RejectingLimiter:
    async def check(self, tenant_id, cost=None):
        return SimpleNamespace(allowed=False, retry_after=1, remaining=0)


@pytest.fixture
def fakes(monkeypatch):
    tracing, routing, usage_rows = FakeTracing(), FakeRouting(), []

    async def fake_log_usage(tenant_id, *args, **kwargs):
        usage_rows.append(tenant_id)

    monkeypatch.setattr(routes, "_log_usage", fake_log_usage)
    saved = {k: getattr(app.state, k, None) for k in
             ("tracing_ctx", "routing_service", "rate_limiter", "cache_pipeline",
              "registry", "ab_router", "quota_enforcer", "shadow_traffic")}
    for k in saved:
        setattr(app.state, k, None)
    app.state.tracing_ctx = tracing
    app.state.routing_service = routing
    yield SimpleNamespace(tracing=tracing, routing=routing, usage_rows=usage_rows)
    for k, v in saved.items():
        setattr(app.state, k, v)


async def _chat(api_key: str) -> httpx.Response:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        return await c.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={"model": "auto", "messages": [{"role": "user", "content": "hi"}]},
        )


@pytest.mark.asyncio
async def test_raw_key_never_exported(fakes):
    api_key = f"sk-live-{uuid.uuid4().hex}"
    r = await _chat(api_key)
    assert r.status_code == 200, r.text

    # Prometheus
    assert api_key not in generate_latest().decode()
    # Traces
    assert fakes.tracing.seen, "tracing fake was never called"
    assert api_key not in repr(fakes.tracing.seen)
    # Upstream headers
    assert fakes.routing.extra_headers
    assert api_key not in repr(fakes.routing.extra_headers)
    assert fakes.routing.extra_headers[0]["x-tenant-id"] == tenant_id_for_key(api_key)
    # Usage log
    assert fakes.usage_rows == [tenant_id_for_key(api_key)]


@pytest.mark.asyncio
async def test_rate_limit_metric_uses_opaque_id(fakes):
    app.state.rate_limiter = RejectingLimiter()
    api_key = f"sk-live-{uuid.uuid4().hex}"
    r = await _chat(api_key)
    assert r.status_code == 429
    metrics = generate_latest().decode()
    assert api_key not in metrics
    assert tenant_id_for_key(api_key) in metrics


def test_tenant_id_is_stable_and_distinct():
    a1, a2 = tenant_id_for_key("key-a"), tenant_id_for_key("key-a")
    b = tenant_id_for_key("key-b")
    assert a1 == a2
    assert a1 != b
    assert a1.startswith(TENANT_PREFIX) and "key-a" not in a1
    assert tenant_id_for_key("") == ANONYMOUS


def test_tenant_id_depends_on_secret():
    # Without the server secret, a leaked tenant ID can't be checked against guessed keys.
    assert tenant_id_for_key("key-a", secret="s1") != tenant_id_for_key("key-a", secret="s2")
