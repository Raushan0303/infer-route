"""Anthropic adapter: model resolution, sampling params, free health check."""
import json

import httpx
import pytest

from app.adapters.anthropic import AnthropicAdapter, accepts_sampling
from app.gateway.models import InferRouteMessage, InferRouteRequest


def _adapter(handler, **kw):
    a = AnthropicAdapter(base_url="https://api.anthropic.test/v1", api_key="k", **kw)
    a._client = httpx.AsyncClient(base_url="https://api.anthropic.test/v1",
                                  transport=httpx.MockTransport(handler))
    return a


def _reply(model="claude-sonnet-5-5"):
    return httpx.Response(200, json={
        "id": "msg_1", "model": model,
        "content": [{"type": "thinking", "thinking": ""}, {"type": "text", "text": "Answer: 4"}],
        "usage": {"input_tokens": 10, "output_tokens": 30},
    })


def _req(model, temperature=0.0):
    return InferRouteRequest(model=model, temperature=temperature,
                             messages=[InferRouteMessage(role="user", content="2+2?")])


@pytest.mark.parametrize("requested,expected", [
    ("auto", "claude-sonnet-5-5"),          # gateway alias -> configured model
    ("gpt-4o", "claude-sonnet-5-5"),        # another provider's name -> configured model
    ("claude-haiku-5-5", "claude-haiku-5-5"),  # explicit Claude name passes through
])
def test_resolve_model(requested, expected):
    assert AnthropicAdapter("u", "k", model="claude-sonnet-5-5").resolve_model(requested) == expected


def test_mapping_wins():
    a = AnthropicAdapter("u", "k", model="claude-sonnet-5-5", model_mapping={"auto": "claude-opus-5-5"})
    assert a.resolve_model("auto") == "claude-opus-5-5"


@pytest.mark.parametrize("model,ok", [
    ("claude-sonnet-5-5", False), ("claude-haiku-5-5", False), ("claude-opus-5-5", False),
    ("claude-opus-4-7", False), ("claude-sonnet-4-6", True), ("claude-haiku-4-5", True),
    ("claude-3-5-haiku-20241022", True),
])
def test_accepts_sampling(model, ok):
    assert accepts_sampling(model) is ok


@pytest.mark.asyncio
async def test_complete_sends_resolved_model_without_temperature():
    seen = {}

    def handler(request):
        seen.update(json.loads(request.content))
        return _reply()

    a = _adapter(handler, provider_id="anthropic", model="claude-sonnet-5-5")
    resp = await a.complete(_req("auto", temperature=0.0))
    assert seen["model"] == "claude-sonnet-5-5"
    assert "temperature" not in seen           # 5.5 models reject non-default sampling
    assert resp.content == "Answer: 4"         # text blocks only, thinking skipped
    assert resp.provider == "anthropic" and resp.model == "claude-sonnet-5-5"


@pytest.mark.asyncio
async def test_provider_id_is_reported():
    a = _adapter(lambda r: _reply("claude-haiku-5-5"), provider_id="anthropic-cheap",
                 model="claude-haiku-5-5")
    resp = await a.complete(_req("auto"))
    assert resp.provider == "anthropic-cheap"


@pytest.mark.asyncio
async def test_health_check_uses_free_models_endpoint():
    calls = []

    def handler(request):
        calls.append((request.method, request.url.path))
        return httpx.Response(200, json={"data": []})

    assert await _adapter(handler).health_check() is True
    assert calls == [("GET", "/v1/models")]   # never a billed POST /messages
