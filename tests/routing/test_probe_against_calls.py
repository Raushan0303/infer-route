"""The models list fails while chat works: the provider keeps its calls (ROUTE-N1).

Three failed probes took a provider out of routing whatever its calls said,
so a fault of GET /models alone, 20 to 30 s long, gave every tenant's call a
503 no_provider_available. A named Claude model has no other provider.
"""
import httpx
import pytest

from app.adapters.errors import ProviderError
from app.adapters.openai import OpenAIAdapter
from app.gateway.models import InferRouteRequest
from app.resilience.breakers import TENANT_HEADER
from app.resilience.circuit_breaker import CircuitBreaker
from app.resilience.failover import NoProviderAvailable, ProvidersExhausted
from app.routing.health_checker import HealthChecker
from app.routing.provider_registry import ProviderRegistry
from app.routing.routing_service import RoutingService
from app.routing.strategies import IntelligenceAware
from tests.gateway.app_harness import FakeAdapter, reply

CHAT = {"id": "c", "model": "gpt-4o-mini", "usage": {"prompt_tokens": 3, "completion_tokens": 2},
        "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]}
STREAM = (b'data: {"id": "c", "model": "gpt-4o-mini", "choices": [{"index": 0, "delta": {"content": "ok"}, '
          b'"finish_reason": "stop"}]}\n\ndata: [DONE]\n\n')


class Upstream:
    """A provider whose models list answers `models` and whose chat answers `chat`."""

    def __init__(self, models: int = 200, chat: int = 200):
        self.models, self.chat, self.calls = models, chat, 0
        self.adapter = OpenAIAdapter("http://t/v1", "", provider_id="openai", transport=httpx.MockTransport(self))

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            return httpx.Response(self.models, json={"data": []})
        self.calls += 1
        if b'"stream":true' in request.content.replace(b" ", b""):
            return httpx.Response(self.chat, content=STREAM, headers={"content-type": "text/event-stream"})
        return httpx.Response(self.chat, json=CHAT, headers={"retry-after": "30"} if self.chat == 429 else {})


def _service(upstream: Upstream) -> tuple[RoutingService, HealthChecker]:
    registry = ProviderRegistry(strategy_name="round_robin")
    registry.register("openai", upstream.adapter, "http://t", default_model="gpt-4o-mini", model_patterns=("gpt-*",))
    service = RoutingService(registry)
    service.register_circuit_breaker("openai", CircuitBreaker("openai", failure_threshold=5, cooldown_seconds=30))
    return service, HealthChecker(registry)


def _ask(model: str = "gpt-4o-mini") -> InferRouteRequest:
    return InferRouteRequest(model=model, messages=[{"role": "user", "content": "hi"}])


def _status(service: RoutingService) -> str:
    return service._registry.get_all()[0].status


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("models", [429, 500, 404])
async def test_a_failing_models_list_leaves_a_provider_that_answers_calls_in_routing(models, stream):
    upstream = Upstream()
    service, checker = _service(upstream)
    await checker.check_once()
    upstream.models = models
    for _ in range(5):
        if stream:
            opened = await service.open_stream(_ask())
            [_ async for _ in opened]
            await opened.aclose()
        else:
            assert (await service.route(_ask())).content == "ok"
        await checker.check_once()
        assert _status(service) == "HEALTHY"


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["auto", "gpt-4o"])
async def test_with_no_provider_healthy_the_call_goes_out_all_the_same(model):
    """Nobody called for a minute, or it was so from the start: no call served says the probe is wrong."""
    service, checker = _service(Upstream(models=500))
    await checker.check_once()
    assert _status(service) == "UNHEALTHY"
    assert (await service.route(_ask(model))).content == "ok"


@pytest.mark.asyncio
async def test_a_model_the_probe_misses_is_not_vouched_for_by_calls_to_another():
    """The probe asks after the model "auto" is sent to; a named model's calls say nothing about that one."""
    service, checker = _service(Upstream(models=500))
    await checker.check_once()
    await service.route(_ask("gpt-4o"))
    await checker.check_once()
    assert _status(service) == "UNHEALTHY"


@pytest.mark.asyncio
async def test_a_provider_that_is_down_is_refused_by_its_breaker_which_says_when_to_come_back():
    upstream = Upstream(models=500, chat=500)
    service, checker = _service(upstream)
    await checker.check_once()
    for call in range(5):
        with pytest.raises(ProvidersExhausted):
            await service.route(_ask(), {TENANT_HEADER: f"t{call}"})
    with pytest.raises(NoProviderAvailable) as refused:
        await service.route(_ask(), {TENANT_HEADER: "t9"})
    assert upstream.calls == 5 and 28 <= refused.value.retry_after_s <= 30


@pytest.mark.asyncio
async def test_a_provider_that_rate_limits_everything_is_up_and_its_wait_holds_the_calls():
    """Health, the breaker and the wait agree: it is up, nobody is charged a failure, and nothing more goes out."""
    upstream = Upstream(models=429, chat=429)
    service, checker = _service(upstream)
    for call in range(6):
        await checker.check_once()
        with pytest.raises(ProvidersExhausted) as refused:
            await service.route(_ask(), {TENANT_HEADER: f"t{call}"})
        assert refused.value.errors[0].status == 429
    [status] = service.get_provider_status()
    assert (status["status"], status["circuit_breaker"]) == ("HEALTHY", "CLOSED")
    assert upstream.calls == 2  # two tenants were told to wait: the wait is everyone's


@pytest.mark.asyncio
async def test_with_none_healthy_auto_still_starts_at_the_tier_the_prompt_prefers():
    registry = ProviderRegistry(strategy=IntelligenceAware())
    registry.register("premium", FakeAdapter(ProviderError.unavailable("premium", "down")), "", tier="premium",
                      default_model="claude-sonnet-5-5")
    registry.register("cheap", FakeAdapter(reply(provider="cheap")), "", tier="cheap", default_model="gpt-4o-mini")
    for provider_id in ("premium", "cheap"):
        registry.mark_unhealthy(provider_id)
    plan = await RoutingService(registry).plan(_ask("auto"))
    assert [p.provider_id for p in plan.providers] == ["cheap", "premium"]
