"""How long a call waits for a free connection when its provider's pool is full (QUAL-SURVIVORS).

A full pool must fail the call in seconds, so that failover tries another
provider while the caller still waits. The wait was a number no test read: 500
seconds in place of 5 passed the whole suite. The timeout is read here from
the request each adapter's client makes, where the pool applies it.
"""
import pytest

from app.adapters.anthropic import AnthropicAdapter
from app.adapters.openai import OpenAIAdapter
from app.adapters.vllm import VLLMAdapter
from app.gateway.models import InferRouteRequest
from tests.adapters.anthropic_fake import FakeAnthropic
from tests.adapters.test_openai_adapter import Upstream, _adapter

POOL_WAIT_S = 5


def _request(model: str) -> InferRouteRequest:
    return InferRouteRequest.model_validate({"model": model, "messages": [{"role": "user", "content": "hi"}]})


@pytest.mark.asyncio
@pytest.mark.parametrize("adapter", [OpenAIAdapter, VLLMAdapter])
async def test_an_openai_compatible_call_waits_seconds_for_a_connection(adapter):
    upstream = Upstream()
    await _adapter(upstream, cls=adapter).complete(_request("gpt-4o"))
    assert upstream.requests[-1].extensions["timeout"]["pool"] == POOL_WAIT_S


@pytest.mark.asyncio
async def test_a_claude_call_waits_seconds_for_a_connection():
    fake = FakeAnthropic()
    adapter = AnthropicAdapter("https://api.anthropic.test/v1", "sk-ant-test", http_client=fake.http_client())
    await adapter.complete(_request("claude-sonnet-5-5"))
    assert fake.requests[-1].extensions["timeout"]["pool"] == POOL_WAIT_S
