"""A provider connection pool with no free connection is the gateway's load, never the provider's failure (PERF-01).

httpx raises PoolTimeout when no connection came free within the pool wait:
nothing was sent. Both adapters used to report it as a 504 "timed out
waiting for the provider", which charged the breaker, so about 100 long
streams filling a pool opened the provider's breaker for every tenant.
"""
import httpx
import httpx2
import pytest

from app.adapters.anthropic import AnthropicAdapter
from app.adapters.errors import FailureKind, ProviderError
from app.adapters.openai import OpenAIAdapter
from app.gateway.models import InferRouteRequest

REQUEST = InferRouteRequest(model="claude-sonnet-5-5", messages=[{"role": "user", "content": "hi"}])


def _no_free_connection(request):
    raise httpx.PoolTimeout("no connection free in the pool")


def _no_free_connection2(request):
    raise httpx2.PoolTimeout("no connection free in the pool")


async def _failure(adapter, stream: bool) -> ProviderError:
    with pytest.raises(ProviderError) as failed:
        if stream:
            async for _ in adapter.stream(REQUEST):
                pass
        else:
            await adapter.complete(REQUEST)
    return failed.value


def _assert_held_back(error: ProviderError) -> None:
    assert error.kind == FailureKind.HELD_BACK
    assert (error.status, error.code, error.retry_after_s) == (503, "gateway_overloaded", 1)
    assert not error.unanswered  # nothing was sent: nothing to pay for


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_openai_full_pool_is_held_back(stream):
    adapter = OpenAIAdapter(base_url="http://t/v1", api_key="", model_mapping={"auto": "gpt-4o-mini"},
                            transport=httpx.MockTransport(_no_free_connection))
    _assert_held_back(await _failure(adapter, stream))


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_anthropic_full_pool_is_held_back(stream):
    adapter = AnthropicAdapter(base_url="http://t/v1", api_key="k",
                               http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(_no_free_connection2)))
    _assert_held_back(await _failure(adapter, stream))
