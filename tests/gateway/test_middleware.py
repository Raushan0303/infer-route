"""What each request meets before its route: who is refused, with what answer, and what every response carries."""
import json
import logging
from contextlib import nullcontext
from types import SimpleNamespace

import httpx
import pytest

from app.auth.authenticator import Authenticator
from app.auth.keys import Limits
from app.auth.store import KeyStoreError
from app.core.config import settings
from app.gateway.middleware import (
    AuthMiddleware,
    BodySizeLimitMiddleware,
    RequestIdMiddleware,
    TraceContextMiddleware,
    TracingMiddleware,
    UntrustedProxyNotice,
)
from app.main import app
from app.ratelimit.token_bucket import RateLimitResult
from tests.gateway.app_harness import reply

LAYERS = pytest.mark.parametrize("layer", [RequestIdMiddleware, BodySizeLimitMiddleware, TraceContextMiddleware])


async def _through(layer, inner, *, body: bytes = b"", declared: bool = False, **options) -> list[dict]:
    """The messages `layer` around `inner` sends for one POST whose body is `body`."""
    sent: list[dict] = []

    async def receive():
        return {"type": "http.request", "body": body, "more_body": False}

    async def send(message):
        sent.append(message)

    headers = [(b"content-length", str(len(body)).encode())] if declared else []
    scope = {"type": "http", "method": "POST", "path": "/v1/chat/completions", "root_path": "", "headers": headers}
    await layer(inner, **options)(scope, receive, send)
    return sent


@pytest.mark.asyncio
@pytest.mark.parametrize("layer", [*LAYERS.args[1], AuthMiddleware, TracingMiddleware])
async def test_a_connection_that_is_not_http_goes_through(layer):
    """The server's start and stop are such a connection: held back here, the gateway never opens its stores."""
    seen = []

    async def inner(scope, receive, send):
        seen.append(scope["type"])

    await layer(inner)({"type": "lifespan"}, None, None)
    assert seen == ["lifespan"]


@pytest.mark.asyncio
@LAYERS
async def test_a_failure_after_the_reply_began_ends_the_connection_and_starts_no_second_reply(layer):
    sent = []

    async def inner(scope, receive, send):
        await receive()
        await send({"type": "http.response.start", "status": 200, "headers": []})
        raise RuntimeError("the route broke off")

    async def send(message):
        sent.append(message)

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    scope = {"type": "http", "method": "GET", "path": "/", "root_path": "", "headers": []}
    with pytest.raises(RuntimeError, match="broke off"):
        await layer(inner)(scope, receive, send)
    assert [message.get("status") for message in sent] == [200]


# -- a body over a limit ---------------------------------------------------------------------------------


class _Spans:
    """A tracing context that writes down what becomes of the one span."""

    def __init__(self):
        self.said: list = []

    def start_span(self, **fields):
        return SimpleNamespace(span_id="5" * 16, provider=None, request_model=None)

    def end_span(self, span):
        self.said.append("ended")

    def set_llm_attributes(self, span, **fields):
        self.said.append(fields.get("status_code"))

    def active(self, span):
        return nullcontext()


@pytest.mark.asyncio
async def test_a_span_ends_as_the_reply_begins_and_a_later_failure_is_no_second_status():
    spans, seen_at_the_body = _Spans(), []

    async def inner(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        seen_at_the_body.extend(spans.said)
        raise RuntimeError("the body broke off")

    async def send(message):
        pass

    scope = {"type": "http", "method": "GET", "scheme": "http", "path": "/v1/models", "root_path": "", "headers": [],
             "query_string": b"", "server": ("gateway", 80), "app": SimpleNamespace(state=SimpleNamespace(tracing_ctx=spans)),
             "state": {"trace": SimpleNamespace(trace_id="7" * 32, parent_id=None, span_id=None)}}
    with pytest.raises(RuntimeError):
        await TracingMiddleware(inner)(scope, None, send)
    assert seen_at_the_body == [200, "ended"]  # not when the last byte has gone: only a stream's cost is worth that wait
    assert spans.said == [200, "ended"]


async def _reads_its_body(scope, receive, send):
    """A route behind a middleware that reads the body in a task group, which wraps what the read raises."""
    try:
        await receive()
    except Exception as error:
        raise ExceptionGroup("unhandled errors in a TaskGroup", [error]) from None
    await send({"type": "http.response.start", "status": 200, "headers": []})


@pytest.mark.asyncio
@pytest.mark.parametrize("declared", [True, False], ids=["declared", "chunked"])
@pytest.mark.parametrize("size, status", [(10, 200), (11, 413)])
async def test_a_body_of_exactly_the_limit_is_taken_and_one_byte_more_is_a_413(size, status, declared):
    sent = await _through(BodySizeLimitMiddleware, _reads_its_body, body=b"[" + b" " * (size - 1), declared=declared,
                          limit_for=lambda path: 10)
    assert sent[0]["status"] == status
    if status == 413:
        assert json.loads(sent[1]["body"])["error"]["code"] == "request_too_large"


@pytest.mark.asyncio
async def test_a_failure_that_is_not_the_bodys_is_left_to_the_layer_outside():
    async def inner(scope, receive, send):
        await receive()
        raise RuntimeError("a bug")

    with pytest.raises(RuntimeError, match="a bug"):
        await _through(BodySizeLimitMiddleware, inner, body=b"[]")


@pytest.mark.asyncio
async def test_a_body_refused_once_the_reply_has_begun_starts_no_second_reply():
    async def inner(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await _reads_its_body(scope, receive, send)

    with pytest.raises(ExceptionGroup):
        await _through(BodySizeLimitMiddleware, inner, body=b"[" * 11, limit_for=lambda path: 10)


# -- rate limits -----------------------------------------------------------------------------------------


class Limiter:
    """A rate limiter with a scripted answer for the tenant's bucket and for the key's own."""

    def __init__(self, tenant: RateLimitResult, key: RateLimitResult):
        self.tenant, self.key = tenant, key

    async def check(self, bucket, **options):
        return self.key if ":key:" in bucket else self.tenant


def _allowed(remaining: int, **fields) -> RateLimitResult:
    return RateLimitResult(allowed=True, remaining=remaining, retry_after=0, **fields)


@pytest.mark.asyncio
@pytest.mark.parametrize("tenant, key, header", [
    (_allowed(7), _allowed(3), "3"),
    (_allowed(2), _allowed(9), "2"),
    # One of the two could not be asked: the tighter limit is not known, and the other's figure is not it.
    (_allowed(0, failed_open=True), _allowed(9), None),
    (_allowed(5, counted_locally=True), _allowed(9), None),
    (_allowed(5), _allowed(9, counted_locally=True), None),
])
async def test_the_header_says_what_is_left_of_the_tightest_limit_when_it_is_known(harness, tenant, key, header):
    harness.sonnet(reply())
    harness.keys_mode()
    api_key = await harness.issue(limits=Limits(requests_per_minute=5))
    harness.set_state(rate_limiter=Limiter(tenant, key))
    r = await harness.chat(api_key)
    assert (r.status_code, r.headers.get("x-ratelimit-remaining")) == (200, header)


# -- the key registry away -------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_with_the_key_store_down_a_known_key_may_call_models_and_change_nothing(harness, monkeypatch):
    harness.sonnet(reply())
    harness.set_state(auth=Authenticator(mode="keys", registry=harness.keys, cache_ttl_s=0.0, stale_s=600))
    key = await harness.issue()
    assert (await harness.chat(key)).status_code == 200

    async def down(key_hash):
        raise KeyStoreError("connection refused")

    monkeypatch.setattr(harness.keys, "lookup", down)
    assert (await harness.chat(key)).status_code == 200
    assert (await harness.request("GET", "/v1/models", key=key)).status_code == 200
    for method, path in (("POST", "/v1/rag/upsert"), ("POST", "/v1/feedback"), ("GET", "/v1/routing/configs")):
        r = await harness.request(method, path, key=key)
        assert (r.status_code, r.json()["error"]["code"]) == (503, "key_registry_unavailable"), path


# -- the notice about a proxy the gateway does not trust ---------------------------------------------------


@pytest.mark.asyncio
async def test_a_plain_caller_is_not_taken_for_a_proxy_and_ten_proxies_are_named_at_most(harness, monkeypatch, caplog):
    from app.gateway import middleware
    monkeypatch.setattr(middleware, "_untrusted_proxies", UntrustedProxyNotice())
    caplog.set_level(logging.WARNING, logger="inferroute")
    harness.open_mode()

    async def get(peer: str, **headers) -> int:
        transport = httpx.ASGITransport(app=app, client=(peer, 1234))
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1") as http:
            await http.get("/v1/models", headers=headers)
        return sum("INFERROUTE_TRUSTED_PROXIES" in record.getMessage() for record in caplog.records)

    assert await get("203.0.113.1") == 0
    for n in range(1, 13):
        lines = await get(f"203.0.113.{n}", **{"X-Forwarded-For": "192.0.2.1"})
    assert lines == 10


# -- a prompt's limits per endpoint -----------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_list_of_documents_may_hold_more_values_than_a_chat(harness, monkeypatch):
    monkeypatch.setattr(settings, "max_json_values", 20)
    monkeypatch.setattr(settings, "max_json_values_embeddings", 60)
    harness.sonnet(reply())
    harness.open_mode()
    for path, most in (("/v1/chat/completions", 20), ("/v1/embeddings", 60), ("/v1/rag/upsert", 60)):
        for values, refused in ((most - 5, False), (most + 5, True)):
            r = await harness.request("POST", path, key="dev", base_url="http://localhost",
                                      json={"unknown": [1] * values})
            too_many = "keys and values" in r.text
            assert (r.status_code, too_many) == (400, refused), (path, values, r.text)
