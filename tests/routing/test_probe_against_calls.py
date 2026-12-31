"""The models list fails while chat works: the provider keeps its calls (ROUTE-N1).

Three failed probes took a provider out of routing whatever its calls said,
so a fault of GET /models alone, 20 to 30 s long, gave every tenant's call a
503 no_provider_available. A named Claude model has no other provider.
"""
import asyncio

import httpx
import pytest

from app.adapters.base import UNSURE
from app.adapters.errors import ProviderError
from app.adapters.openai import OpenAIAdapter
from app.adapters.stream_events import StreamStart
from app.gateway.models import InferRouteRequest
from app.resilience.breakers import TENANT_HEADER
from app.resilience.circuit_breaker import CircuitBreaker
from app.resilience.failover import NoProviderAvailable, ProvidersExhausted
from app.routing.health_checker import HealthChecker
from app.routing.provider_registry import UNPROVEN_CALLS, ProviderRegistry
from app.routing.routing_service import RoutingService
from app.routing.strategies import IntelligenceAware
from tests.gateway.app_harness import FakeAdapter, reply, stream_events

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
    """Nobody called since the last check, or it was so from the start: no call served says the probe is wrong."""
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
@pytest.mark.parametrize("flat_price, status", [(False, "HEALTHY"), (True, "UNHEALTHY")])
async def test_a_hosted_provider_whose_list_hangs_is_vouched_for_by_calls_to_any_of_its_models(flat_price, status):
    """Every call to another model was answered, and after three rounds they were refused (ROUTE-B3).

    On a server of ours (flat_price) the default model may be what is gone, so there only its own calls count.
    """
    upstream = Upstream()
    service, checker = _service(upstream)
    service._registry.get_all()[0].flat_price = flat_price
    await checker.check_once()
    checker._timeout_s = 0.01

    async def hangs():
        await asyncio.sleep(60)

    upstream.adapter.health_check = hangs
    for _ in range(5):
        if _status(service) == "HEALTHY":
            await service.route(_ask("gpt-4o"))
        await checker.check_once()
    assert _status(service) == status
    if status == "HEALTHY":  # and once nobody calls it, it leaves routing as before
        for _ in range(4):
            await checker.check_once()
        assert _status(service) == "UNHEALTHY"


@pytest.mark.asyncio
async def test_after_an_outage_a_long_test_call_keeps_nobody_waiting():
    """The provider was well again, and all other tenants got a 503 for as long as the one test call took (ROUTE-B2)."""
    upstream = Upstream(chat=500)
    service, _ = _service(upstream)
    now = [0.0]
    breaker = service._circuit_breakers["openai"] = CircuitBreaker("openai", clock=lambda: now[0])
    for call in range(6):
        with pytest.raises((ProvidersExhausted, NoProviderAvailable)):
            await service.route(_ask(), {TENANT_HEADER: f"t{call % 3}"})
    now[0] += breaker.cooldown_s
    upstream.chat, long_answer = 200, asyncio.Event()
    complete = upstream.adapter.complete

    async def slow_for_the_long_one(request, extra_headers=None):
        if request.messages[0].content == "long":
            await long_answer.wait()
        return await complete(request, extra_headers=extra_headers)

    upstream.adapter.complete = slow_for_the_long_one
    long = InferRouteRequest(model="gpt-4o-mini", messages=[{"role": "user", "content": "long"}])
    tests = [asyncio.create_task(service.route(long, {TENANT_HEADER: "t9"})) for _ in range(3)]
    await asyncio.sleep(0.01)
    assert [task.done() for task in tests].count(True) == 1  # t9 has two of the three; the third is refused
    for _ in range(3):
        assert (await service.route(_ask(), {TENANT_HEADER: "t8"})).content == "ok"
    long_answer.set()
    answers = await asyncio.gather(*tests, return_exceptions=True)
    assert [type(answer) for answer in answers].count(NoProviderAvailable) == 1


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
        registry.mark_unhealthy(provider_id, may_serve=True)
    plan = await RoutingService(registry).plan(_ask("auto"))
    assert [p.provider_id for p in plan.providers] == ["cheap", "premium"]


# -- Not answered at all, and what the healthy ones cannot do --------------------


class Probed(FakeAdapter):
    """A fake whose health check gives `verdict`."""

    def __init__(self, *replies, verdict=True):
        super().__init__(*replies)
        self.verdict = verdict

    async def health_check(self):
        return self.verdict


async def _checked(**providers: tuple) -> RoutingService:
    """Each provider as (adapter, model, accepts_images), after one round of probes."""
    registry = ProviderRegistry(strategy=IntelligenceAware())
    service = RoutingService(registry)
    for provider_id, (adapter, model, images) in providers.items():
        registry.register(provider_id, adapter, "", default_model=model, accepts_images=images)
        service.register_circuit_breaker(provider_id, CircuitBreaker(provider_id, failure_threshold=5,
                                                                     cooldown_seconds=30))
    await HealthChecker(registry).check_once()
    return service


IMAGE = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="}}]}]
TOOLS = [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}]


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["auto", "gpt-4o"])
async def test_a_provider_that_does_not_answer_its_probe_gets_no_call(model):
    """Asked all the same, a hung one kept each call until the read timeout, then billed it as maybe run. At a few
    calls a second they took every place the gateway has, and a tenant of a healthy provider got 503s."""
    def nobody_there(request):
        raise httpx.ReadTimeout("no answer")

    upstream = Upstream()
    upstream.adapter = OpenAIAdapter("http://t/v1", "", provider_id="openai", transport=httpx.MockTransport(nobody_there))
    service, checker = _service(upstream)
    await checker.check_once()
    with pytest.raises(NoProviderAvailable, match="answers its health check") as refused:
        await service.route(_ask(model))
    assert refused.value.retry_after_s == 10  # INFERROUTE_HEALTH_CHECK_INTERVAL_S


@pytest.mark.asyncio
async def test_auto_asks_the_one_provider_that_reads_images_though_its_probe_fails_and_another_is_healthy():
    """The healthy ones were taken first, so the caller got a 400 "image input is not supported"."""
    able = Probed(reply(provider="able"), verdict=UNSURE)
    service = await _checked(able=(able, "claude-sonnet-5-5", True), text=(Probed(), "my-local", False))
    request = InferRouteRequest(model="auto", messages=IMAGE)
    assert (await service.route(request)).provider == "able"
    able.verdict = False
    await HealthChecker(service._registry).check_once()
    with pytest.raises(NoProviderAvailable):  # waiting may help: not the caller's 400
        await service.route(request)


@pytest.mark.asyncio
async def test_a_healthy_model_that_may_take_the_tools_is_asked_before_an_unhealthy_one_known_to():
    service = await _checked(known=(Probed(verdict=UNSURE), "claude-sonnet-5-5", True), maybe=(Probed(), "my-local", True))
    request = InferRouteRequest(model="auto", messages=[{"role": "user", "content": "hi"}], tools=TOOLS)

    async def asked() -> list[str]:
        return [p.provider_id for p in (await service.plan(request)).providers]

    assert await asked() == ["maybe"]
    service._registry.mark_unhealthy("maybe", may_serve=True)
    assert await asked() == ["known"]
    service._registry.mark_unhealthy("known")
    assert await asked() == ["maybe"]


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["auto", "claude-sonnet-5-5"])
@pytest.mark.parametrize("status", [401, 404, 500])
async def test_an_unhealthy_providers_failure_never_takes_the_place_of_a_healthy_ones_answer(model, status):
    """Tried after it, its 404 did, on every call: the client was told the model does not exist, not when to come back."""
    limited = Probed(ProviderError.from_status("limited", 429, "busy", retry_after_s=30))
    broken = Probed(ProviderError.from_status("broken", status, "no"), verdict=UNSURE)
    service = await _checked(broken=(broken, "claude-sonnet-5-5", True), limited=(limited, "claude-sonnet-5-5", True))
    for call in range(8):
        with pytest.raises(ProvidersExhausted) as refused:
            await service.route(_ask(model), {TENANT_HEADER: f"t{call}"})
        assert [e.status for e in refused.value.errors] == [429]
    assert not broken.requests


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("model", ["claude-sonnet-5-5", "claude-opus-5"])
async def test_an_unhealthy_provider_gets_a_few_calls_until_one_succeeds(model, stream):
    """Its list answered 500 and its calls hung: they took every place the gateway has, as when it did not answer.
    A success of any model it serves ends that: only the default model's did, so a tenant on another kept 4 places."""
    go_on, all_there = asyncio.Event(), asyncio.Barrier(UNPROVEN_CALLS + 1)

    class Slow(Probed):
        asked = 0

        async def _hang(self) -> None:
            self.asked += 1
            if self.asked > UNPROVEN_CALLS and not go_on.is_set():
                raise AssertionError("one call more than it gets")  # and not a wait that nothing ends
            await all_there.wait()
            await go_on.wait()

        async def complete(self, request, extra_headers=None):
            await self._hang()
            return reply(provider="slow")

        async def stream(self, request, extra_headers=None):
            await self._hang()
            for event in stream_events(reply(provider="slow")):
                yield event

    service = await _checked(slow=(Slow(verdict=UNSURE), "claude-sonnet-5-5", True))
    service._registry.get_all()[0].model_patterns = ("claude-*",)

    async def ask() -> None:
        if not stream:
            await service.route(_ask(model))
            return
        opened = await service.open_stream(_ask(model))
        [_ async for _ in opened]
        await opened.aclose()

    first = [asyncio.create_task(ask()) for _ in range(UNPROVEN_CALLS)]
    await asyncio.wait_for(all_there.wait(), 30)
    with pytest.raises(ProvidersExhausted) as refused:
        await ask()
    [held] = refused.value.held_back
    assert (held.status, held.code, held.retry_after_s) == (503, "no_provider_available", 1)
    go_on.set()
    await asyncio.gather(*first)
    if model != "claude-sonnet-5-5":  # its list fails again, and it is no newer outage: what it served still counts
        await HealthChecker(service._registry).check_once()
        assert _status(service) == "UNHEALTHY"
    all_there = asyncio.Barrier(3 * UNPROVEN_CALLS)  # one succeeded, so only the list fails: all are let in together
    await asyncio.wait_for(asyncio.gather(*(ask() for _ in range(3 * UNPROVEN_CALLS))), 30)


def test_only_an_unhealthy_provider_is_held_to_a_few_calls_and_only_a_success_since_then_ends_it():
    registry = ProviderRegistry(strategy_name="round_robin")
    registry.register("p", FakeAdapter(), "", default_model="m")
    for _ in range(3 * UNPROVEN_CALLS):
        registry.increment_in_flight("p")
    assert not registry.takes_no_more("p")  # healthy: its limits are elsewhere
    registry.note_served("p", default_model=True)
    provider = registry.get_all()[0]
    provider.proved_at -= 1  # a second before it failed: it says nothing about now
    registry.mark_unhealthy("p", may_serve=True)
    assert registry.takes_no_more("p")
    registry.note_served("p", default_model=False)
    assert not registry.takes_no_more("p")


@pytest.mark.asyncio
@pytest.mark.parametrize("whole", [True, False])
async def test_a_stream_speaks_for_the_provider_only_when_it_ends_well(whole):
    upstream = Upstream()
    service, checker = _service(upstream)
    if not whole:
        broken = [StreamStart("x", "gpt-4o-mini"), ProviderError.unavailable("openai", "cut")]
        service._registry.get_all()[0].adapter = Probed(broken)
    await checker.check_once()
    opened = await service.open_stream(_ask())
    try:
        [_ async for _ in opened]
    except ProviderError:
        assert not whole
    await opened.aclose()
    assert (service._registry.get_all()[0].last_served_at is not None) is whole
