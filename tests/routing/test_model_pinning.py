"""A named model is served by that exact model, failing over only among providers that serve it."""
import pytest

from app.adapters.errors import FailureKind, ProviderError
from app.gateway.models import InferRouteMessage, InferRouteRequest, InferRouteResponse, InferRouteUsage
from app.resilience.circuit_breaker import CircuitBreaker
from app.resilience.failover import NoProviderAvailable, ProvidersExhausted
from app.routing.model_pinning import ModelNotServed, UnsupportedInput, parse_model
from app.routing.provider_registry import ProviderRegistry
from app.routing.routing_service import RoutingService


class FakeAdapter:
    def __init__(self, provider_id, *replies):
        self.provider_id = provider_id
        self.replies = list(replies)
        self.requests: list[InferRouteRequest] = []

    async def complete(self, request, extra_headers=None):
        self.requests.append(request)
        reply = self.replies.pop(0) if len(self.replies) > 1 else (self.replies[0] if self.replies else None)
        if isinstance(reply, Exception):
            raise reply
        return InferRouteResponse(content="ok", model=request.model, provider=self.provider_id,
                                  usage=InferRouteUsage(input_tokens=1, output_tokens=1))

    async def close(self):
        pass


def _service(**providers):
    """providers: id -> (default_model, patterns, adapter_replies...)."""
    registry = ProviderRegistry(strategy_name="round_robin")
    adapters = {}
    for pid, (default, patterns, *replies) in providers.items():
        adapters[pid] = FakeAdapter(pid, *replies)
        registry.register(pid, adapters[pid], base_url="", default_model=default, model_patterns=patterns,
                          accepts_images=pid != "groq")
    service = RoutingService(registry)
    for pid in providers:
        service.register_circuit_breaker(pid, CircuitBreaker(pid, failure_threshold=3, cooldown_seconds=30))
    return service, adapters


def _req(model, images=False):
    content = [{"type": "image_url", "image_url": {"url": "https://x.test/a.png"}}] if images else "hi"
    return InferRouteRequest(model=model, messages=[InferRouteMessage(role="user", content=content)])


CATALOG = dict(
    openai=("gpt-4o-mini", ("gpt-*",)),
    groq=("llama-3.3-70b-versatile", ("llama-*", "openai/gpt-oss-*")),
    anthropic=("claude-sonnet-5-5", ("claude-*",)),
)


@pytest.mark.asyncio
async def test_a_model_no_provider_serves_is_model_not_found():
    service, adapters = _service(**CATALOG)
    with pytest.raises(ModelNotServed):
        await service.route(_req("mistral-large"))
    assert all(not a.requests for a in adapters.values())


@pytest.mark.asyncio
async def test_pinned_model_goes_only_to_its_provider_and_never_fails_over_to_another_model():
    down = ProviderError("openai", FailureKind.PROVIDER, 503, "down")
    service, adapters = _service(openai=("gpt-4o-mini", ("gpt-*",), down), **{
        k: v for k, v in CATALOG.items() if k != "openai"})
    with pytest.raises(ProvidersExhausted):
        await service.route(_req("gpt-4o"))
    assert [r.model for r in adapters["openai"].requests] == ["gpt-4o"]
    assert not adapters["groq"].requests and not adapters["anthropic"].requests


@pytest.mark.asyncio
async def test_failover_among_providers_that_serve_the_same_model():
    down = ProviderError("anthropic", FailureKind.PROVIDER, 529, "overloaded")
    service, adapters = _service(
        anthropic=("claude-sonnet-5-5", ("claude-*",), down),
        **{"anthropic-cheap": ("claude-haiku-5-5", ("claude-*",))},
        openai=CATALOG["openai"])
    resp = await service.route(_req("claude-sonnet-5-5"))
    assert resp.provider == "anthropic-cheap" and resp.model == "claude-sonnet-5-5"
    assert not adapters["openai"].requests


@pytest.mark.asyncio
async def test_the_provider_whose_default_is_the_model_goes_first():
    service, adapters = _service(**{"anthropic": ("claude-sonnet-5-5", ("claude-*",)),
                                    "anthropic-cheap": ("claude-haiku-5-5", ("claude-*",))})
    resp = await service.route(_req("claude-haiku-5-5"))
    assert resp.provider == "anthropic-cheap"


@pytest.mark.asyncio
async def test_provider_slash_model_picks_the_provider_and_strips_the_prefix():
    service, adapters = _service(**CATALOG)
    resp = await service.route(_req("anthropic/claude-opus-5-5"))
    assert resp.provider == "anthropic"
    assert adapters["anthropic"].requests[0].model == "claude-opus-5-5"
    resp = await service.route(_req("groq/auto"))
    assert resp.provider == "groq" and adapters["groq"].requests[0].model == "auto"


def test_a_model_id_containing_a_slash_is_not_a_provider_prefix():
    service, _ = _service(**CATALOG)
    providers = service._registry.get_all()
    assert parse_model("openai/gpt-oss-120b", providers).provider_id is None  # Groq serves the full name
    assert parse_model("openai/gpt-4o", providers).provider_id == "openai"


@pytest.mark.asyncio
async def test_a_caller_error_is_not_retried_elsewhere_and_does_not_trip_the_breaker():
    bad = ProviderError("anthropic", FailureKind.CALLER, 400, "messages: bad")
    service, adapters = _service(anthropic=("claude-sonnet-5-5", ("claude-*",), bad),
                                 **{"anthropic-cheap": ("claude-haiku-5-5", ("claude-*",))})
    for _ in range(5):
        with pytest.raises(ProviderError) as e:
            await service.route(_req("claude-sonnet-5-5"))
        assert e.value.status == 400
    assert not adapters["anthropic-cheap"].requests
    assert service._circuit_breakers["anthropic"].state.name == "CLOSED"


@pytest.mark.asyncio
async def test_images_only_go_to_providers_that_read_them():
    service, adapters = _service(groq=CATALOG["groq"])
    with pytest.raises(UnsupportedInput):
        await service.route(_req("llama-3.3-70b-versatile", images=True))
    service, adapters = _service(groq=CATALOG["groq"], openai=CATALOG["openai"])
    resp = await service.route(_req("auto", images=True))
    assert resp.provider == "openai"


@pytest.mark.asyncio
async def test_a_serving_provider_that_is_unhealthy_is_asked_and_refused_only_by_its_breaker():
    service, adapters = _service(**CATALOG)
    service._registry.mark_unhealthy("anthropic", may_serve=True)
    assert (await service.route(_req("claude-sonnet-5-5"))).provider == "anthropic"  # nobody else serves it
    for _ in range(3):
        await service._circuit_breakers["anthropic"].record_failure()
    with pytest.raises(NoProviderAvailable):
        await service.route(_req("claude-sonnet-5-5"))
    assert not adapters["openai"].requests and not adapters["groq"].requests


@pytest.mark.asyncio
async def test_catalog_less_providers_pass_any_name_through():
    service, adapters = _service(p1=("", ()), p2=("", ()))
    resp = await service.route(_req("whatever-model"))
    assert resp.model == "whatever-model"
