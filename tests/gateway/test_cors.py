"""CORS: origins come from a setting, and a wildcard never comes with credentials."""
import pytest
from fastapi.middleware.cors import CORSMiddleware
from starlette.middleware.base import BaseHTTPMiddleware

from app.gateway.billing_signal import BilledHeaderMiddleware
from app.gateway.middleware import AuthMiddleware, RequestIdMiddleware, cors_options
from app.main import app
from app.observability.access_log import AccessLogMiddleware


def test_no_origins_by_default():
    options = cors_options("")
    assert options["allow_origins"] == [] and options["allow_credentials"] is False


def test_a_wildcard_never_allows_credentials():
    assert cors_options("*")["allow_credentials"] is False
    assert cors_options("https://app.example, *")["allow_credentials"] is False


def test_listed_origins_may_send_credentials_and_read_our_headers():
    options = cors_options(" https://app.example ,https://studio.example,, ")
    assert options["allow_origins"] == ["https://app.example", "https://studio.example"]
    assert options["allow_credentials"] is True
    assert {"X-Request-Id", "Retry-After", "X-RateLimit-Remaining", "X-InferRoute-Billed"} <= set(
        options["expose_headers"])


def test_cors_wraps_auth_and_the_request_id_wraps_everything():
    # user_middleware lists the outermost first. CORS outside auth lets a
    # browser read a 401 or 429; the request id outside all of it marks every response.
    # Changed on purpose (package 10): the access log wraps even the request id, to see every response.
    # Changed on purpose (package 6): X-InferRoute-Billed is written outside the request id, so a crash's 500 has it.
    stack = [m.cls for m in app.user_middleware]
    assert stack[0] is AccessLogMiddleware and stack[1] is BilledHeaderMiddleware
    assert stack[2] is RequestIdMiddleware and stack[3] is CORSMiddleware
    assert stack.index(CORSMiddleware) < stack.index(AuthMiddleware)


def test_no_layer_hands_a_stream_over_between_two_tasks():
    """Three layers of BaseHTTPMiddleware were a third of what a streamed chunk cost (PERF-R3-STREAMS)."""
    assert not [m.cls for m in app.user_middleware if issubclass(m.cls, BaseHTTPMiddleware)]


@pytest.mark.asyncio
async def test_the_default_app_answers_no_foreign_origin(harness):
    harness.open_mode()
    r = await harness.request("OPTIONS", "/v1/chat/completions", headers={
        "Origin": "https://evil.example", "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "authorization,content-type"})
    assert "access-control-allow-origin" not in r.headers
