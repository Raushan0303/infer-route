"""Calls that fill a provider's pool say nothing about the provider (WIRE-R4, PERF-02b).

The health probe waited for a connection behind the calls, so a full pool
took a healthy provider out of routing, and the pool held 100 calls while
the gateway let in 512.
"""
import asyncio

import httpx
import httpx2
import pytest
from fastapi.testclient import TestClient

from app.adapters.base import UNSURE
from app.adapters.anthropic import AnthropicAdapter
from app.adapters.openai import OpenAIAdapter
from app.adapters.pool import DEFAULT_MAX_CONNECTIONS, max_connections_for, parse_max_connections
from app.adapters.vllm import VLLMAdapter
from app.core.config import Settings, settings
from app.gateway.models import InferRouteRequest
from tests.adapters.loopback_server import Held, answer, loopback

REQUEST = InferRouteRequest(model="claude-sonnet-5-5", messages=[{"role": "user", "content": "hi"}])
ADAPTERS = {"openai": OpenAIAdapter, "vllm": VLLMAdapter, "anthropic": AnthropicAdapter}


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ADAPTERS)
async def test_a_probe_gets_its_answer_while_calls_hold_every_connection(kind):
    waiting = asyncio.Semaphore(0)

    def models_answer_and_calls_hang(served: int, body: dict | None):
        if body is None:  # GET /models
            return answer({"data": [], "has_more": False})
        waiting.release()
        return Held(3600)

    async with loopback(models_answer_and_calls_hang) as server:
        adapter = ADAPTERS[kind](server.url, "k", max_connections=2)
        calls = [asyncio.create_task(adapter.complete(REQUEST)) for _ in range(2)]
        for _ in calls:
            await waiting.acquire()
        up = await adapter.health_check()
        for call in calls:
            call.cancel()
        await asyncio.gather(*calls, return_exceptions=True)
        await adapter.close()
    assert up is True


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ADAPTERS)
async def test_a_probe_behind_two_slow_ones_gives_up_after_a_second_and_blames_nobody(kind):
    """A server that is slow to list its models is not asked by more and more probes at once."""
    asked = asyncio.Semaphore(0)

    def never_lists(served: int, body: dict | None):
        asked.release()
        return Held(3600)

    async with loopback(never_lists) as server:
        adapter = ADAPTERS[kind](server.url, "k")
        slow = [asyncio.create_task(adapter.health_check()) for _ in range(2)]
        for _ in slow:
            await asked.acquire()
        third = asyncio.create_task(adapter.health_check())
        # Longer than its wait for a connection, and shorter than the checker gives a probe (5 s).
        await asyncio.wait([third], timeout=1.8)
        assert third.done() and third.result() is None
        assert len(server.received) == 2
        for probe in slow:
            probe.cancel()
        await asyncio.gather(*slow, return_exceptions=True)
        await adapter.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure,verdict", [("PoolTimeout", None), ("ConnectError", False), ("ReadTimeout", False)])
async def test_a_probe_that_never_went_out_has_no_result(failure, verdict):
    def fail(library):
        def handler(request):
            raise getattr(library, failure)("no")
        return handler

    openai = OpenAIAdapter("http://t/v1", "", transport=httpx.MockTransport(fail(httpx)))
    claude = AnthropicAdapter("http://t/v1", "k", http_client=httpx2.AsyncClient(
        transport=httpx2.MockTransport(fail(httpx2))))
    assert (await openai.health_check(), await claude.health_check()) == (verdict, verdict)


@pytest.mark.asyncio
@pytest.mark.parametrize("status,hosted,self_hosted", [
    (200, True, True),
    (429, True, True),  # it answered, about its rate: it is up, as its breaker takes a 429 to a call
    (529, None, False), (503, None, False),  # overloaded: its calls say, not the probe. vLLM's: a proxy with no server
    # Only the list may be wrong: the provider is a last resort, not gone (routable()).
    (500, UNSURE, UNSURE), (404, UNSURE, UNSURE), (401, UNSURE, UNSURE),
])
async def test_what_the_models_lists_status_says_of_the_provider(status, hosted, self_hosted):
    """A 429 or a 529 on the models list took Claude away from every tenant (ROUTE-N1)."""
    def models(library):
        return library.MockTransport(lambda request: library.Response(status, json={"data": [], "has_more": False}))

    openai = OpenAIAdapter("http://t/v1", "", transport=models(httpx))
    vllm = VLLMAdapter("http://t/v1", transport=models(httpx))
    claude = AnthropicAdapter("http://t/v1", "k", http_client=httpx2.AsyncClient(transport=models(httpx2)))
    assert (await openai.health_check(), await claude.health_check()) == (hosted, hosted)
    assert await vllm.health_check() is self_hosted


@pytest.mark.asyncio
async def test_closing_an_adapter_closes_its_probe_client_too():
    openai, claude = OpenAIAdapter("http://t/v1", ""), AnthropicAdapter("http://t/v1", "k")
    await openai.close()
    await claude.close()
    assert openai._probe_client.is_closed and claude._probe_client.is_closed()


def test_a_providers_pool_has_room_for_every_call_the_gateway_lets_in():
    assert Settings.model_fields["upstream_max_connections"].default == ""
    assert max_connections_for("openai", "", 512) == 512
    assert max_connections_for("openai", "anthropic=800, openai = 64", 512) == 64
    assert max_connections_for("anthropic", "anthropic=800,openai=64", 512) == 800
    assert max_connections_for("openai", "openai=1", 512) == 1  # the smallest there is
    # An adapter made without a size has the room a gateway with shipped settings needs.
    assert DEFAULT_MAX_CONNECTIONS == Settings.model_fields["gateway_max_in_flight"].default


@pytest.mark.parametrize("connections, warned", [(511, True), (512, False), (513, False)])
def test_only_a_pool_smaller_than_what_the_gateway_lets_in_is_warned_about(caplog, connections, warned):
    max_connections_for("openai", f"openai={connections}", 512)
    assert [record.getMessage() for record in caplog.records] == [
        f"openai has {connections} connections, fewer than the 512 calls the gateway lets in at once: calls past "
        "them get a 503 gateway_overloaded"] * warned


@pytest.mark.parametrize("setting", ["openai", "openai=", "=5", "openai=0", "openai=-1", "openai=1.5", "openai=\u0663"])
def test_a_malformed_pool_size_is_named_at_startup(setting):
    with pytest.raises(ValueError, match="INFERROUTE_UPSTREAM_MAX_CONNECTIONS"):
        parse_max_connections(setting)


def test_the_pool_sizes_reach_the_registered_adapters(monkeypatch):
    for name, value in {"anthropic_api_key": "sk-ant-test-wiring", "openai_api_key": "sk-test-wiring",
                        "gateway_max_in_flight": 600, "upstream_max_connections": "anthropic=700",
                        "strict_schema_check_limit_s": 7.0,
                        "auth_mode": "open", "gateway_host": "127.0.0.1", "health_check_interval_s": 3600.0}.items():
        monkeypatch.setattr(settings, name, value)
    from app.main import app
    with TestClient(app, base_url="http://127.0.0.1"):
        adapters = {p.provider_id: p.adapter for p in app.state.registry.get_all()}
    assert {name: adapters[name]._client._transport.max_connections for name in ("openai", "vllm")} == {
        "openai": 600, "vllm": 600}
    assert adapters["anthropic"]._client._client._transport._pool._max_connections == 700
    assert adapters["anthropic"]._schemas._limit_s == 7.0
