"""Each endpoint takes a body up to its limit; a larger one is a 413 before it is held in memory."""
import pytest

from app.core.config import settings
from app.gateway.middleware import body_limit_for
from tests.gateway.app_harness import reply


@pytest.fixture
def small_limits(monkeypatch):
    monkeypatch.setattr(settings, "max_body_bytes_chat", 4096)
    monkeypatch.setattr(settings, "max_body_bytes_embeddings", 2048)
    monkeypatch.setattr(settings, "max_body_bytes_default", 1024)


def test_chat_takes_the_most_then_embeddings_then_everything_else():
    assert body_limit_for("/v1/chat/completions") == 32 * 1024 * 1024
    assert body_limit_for("/v1/embeddings") == body_limit_for("/v1/rag/upsert") == 8 * 1024 * 1024
    assert body_limit_for("/v1/admin/keys") == 1024 * 1024


@pytest.mark.asyncio
async def test_a_chat_body_over_its_limit_is_refused_and_never_reaches_a_provider(harness, small_limits):
    adapter = harness.sonnet(reply())
    harness.keys_mode()
    key = await harness.issue("acme")
    r = await harness.chat(key, max_tokens=10, messages=[{"role": "user", "content": "a" * 5000}])
    assert r.status_code == 413
    assert r.json()["error"]["code"] == "request_too_large"
    assert r.headers.get("x-request-id")
    assert adapter.requests == []


@pytest.mark.asyncio
async def test_a_body_within_its_limit_is_served(harness, small_limits):
    harness.sonnet(reply())
    harness.keys_mode()
    key = await harness.issue("acme")
    r = await harness.chat(key, max_tokens=10, messages=[{"role": "user", "content": "a" * 3000}])
    assert r.status_code == 200


@pytest.mark.asyncio
async def test_behind_a_root_path_each_endpoint_keeps_its_own_limit(harness, small_limits):
    # uvicorn --root-path /api hands the app "/api/v1/chat/completions": the limit is the chat one, not the default.
    harness.sonnet(reply())
    harness.keys_mode()
    key = await harness.issue("acme")
    body = {"model": "claude-sonnet-5-5", "max_tokens": 10, "messages": [{"role": "user", "content": "a" * 3000}]}
    r = await harness.request("POST", "/v1/chat/completions", key=key, json=body, root_path="/api")
    assert r.status_code == 200, r.text[:300]


@pytest.mark.asyncio
async def test_a_body_sent_without_a_length_is_counted_as_it_arrives(harness, small_limits):
    adapter = harness.sonnet(reply())
    harness.keys_mode()
    key = await harness.issue("acme")
    chunk = b'{"model": "claude-sonnet-5-5", "messages": [{"role": "user", "content": "' + b"a" * 1000

    async def chunked():  # httpx sends an async iterator with Transfer-Encoding: chunked
        yield chunk
        for _ in range(5):
            yield b"a" * 1000
        yield b'"}]}'

    r = await harness.request("POST", "/v1/chat/completions", key=key, content=chunked(),
                              headers={"Content-Type": "application/json"})
    assert r.status_code == 413
    assert adapter.requests == []


@pytest.mark.asyncio
async def test_other_endpoints_have_the_smaller_default_limit(harness, small_limits):
    harness.keys_mode()
    r = await harness.request("POST", "/v1/admin/keys", key="admin-token-" + "0123456789abcdef" * 2,
                              json={"tenant": "acme", "name": "x" * 2000})
    assert r.status_code == 413
