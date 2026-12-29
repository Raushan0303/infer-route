"""A tenant routing config (X-Config-Id) does what it says, and nothing else (RR-6).

At 720cead a config's target model was dropped (the request went out as
"auto", to the provider's default), the request went to any healthy provider
when the config's were down, fallback targets skipped the health check,
retry_attempts was stored and never read, a failed lookup quietly meant
default routing, and each process kept its copy of a config for good. No
test covered any of it.
"""
import fakeredis
import pytest
import pytest_asyncio

from app.adapters.errors import ProviderError
from app.gateway.models import InferRouteRequest
from app.gateway.tenancy import tenant_id_for_name
from app.main import app
from app.routing.config_registry import (
    CACHE_TTL,
    ConfigLookupFailed,
    ConfigRegistry,
    RoutingConfig,
    RoutingTarget,
)
from app.resilience.circuit_breaker import CircuitBreaker
from app.routing.pricing import prices_for
from app.routing.provider_registry import ProviderRegistry
from app.routing.routing_service import RouteInputs, RoutingService
from app.routing.strategies import IntelligenceAware
from tests.gateway.app_harness import FakeAdapter, reply
from tests.gateway.test_budget_routes import capped_tenant
from tests.gateway.test_streaming import sse_data


class Configs:
    """The configs a test sets, or a store that cannot be read (failing=True)."""

    def __init__(self, *configs: RoutingConfig, failing: bool = False):
        self.configs = {(c.tenant_id, c.config_id): c for c in configs}
        self.failing = failing

    async def get(self, tenant_id, config_id):
        if self.failing:
            raise ConfigLookupFailed("the routing config store is unavailable")
        return self.configs.get((tenant_id, config_id))


ACME = tenant_id_for_name("acme")


def _providers(harness, *configs: RoutingConfig, failing: bool = False) -> dict[str, FakeAdapter]:
    """Sonnet (premium, the anthropic default), Haiku (cheap) and OpenAI, each answering as its own model."""
    adapters = {
        "anthropic": FakeAdapter(reply(model="claude-sonnet-5-5", provider="anthropic")),
        "anthropic-cheap": FakeAdapter(reply(model="claude-haiku-5-5", provider="anthropic-cheap")),
        "openai": FakeAdapter(reply(model="gpt-4o-mini", provider="openai")),
    }
    registry = ProviderRegistry(strategy=IntelligenceAware())
    registry.register("anthropic", adapters["anthropic"], base_url="", cost_per_1m_input=2.0,
                      cost_per_1m_output=10.0, tier="premium", default_model="claude-sonnet-5-5",
                      model_patterns=("claude-*",))
    registry.register("anthropic-cheap", adapters["anthropic-cheap"], base_url="", cost_per_1m_input=0.1,
                      cost_per_1m_output=0.5, tier="cheap", default_model="claude-haiku-5-5",
                      model_patterns=("claude-*",))
    registry.register("openai", adapters["openai"], base_url="", cost_per_1m_input=0.15, cost_per_1m_output=0.6,
                      tier="cheap", default_model="gpt-4o-mini", model_patterns=("gpt-*",))
    service = RoutingService(registry, config_registry=Configs(*configs, failing=failing))
    harness.set_state(registry=registry, routing_service=service)
    return adapters


def _config(*targets: tuple[str, str], fallbacks=(), **fields) -> RoutingConfig:
    """Config "cfg" of tenant acme."""
    return RoutingConfig(config_id="cfg", tenant_id=ACME, targets=[RoutingTarget(p, m) for p, m in targets],
                         fallback_targets=[RoutingTarget(p, m) for p, m in fallbacks], **fields)


@pytest_asyncio.fixture
async def acme(harness) -> str:
    """An API key of tenant acme."""
    harness.keys_mode()
    return await harness.issue("acme")


CFG = {"X-Config-Id": "cfg"}


def _request() -> InferRouteRequest:
    return InferRouteRequest.model_validate({"model": "auto", "messages": [{"role": "user", "content": "hi"}]})


@pytest.mark.asyncio
async def test_each_target_is_asked_for_its_own_model(harness, acme):
    adapters = _providers(harness, _config(("anthropic", "claude-haiku-5-5")))
    r = await harness.chat(acme, model="auto", headers=CFG)
    assert r.status_code == 200, r.text
    assert [req.model for req in adapters["anthropic"].requests] == ["claude-haiku-5-5"]  # it was "auto": Sonnet


@pytest.mark.asyncio
async def test_a_streamed_call_asks_the_target_for_its_model_too(harness, acme):
    adapters = _providers(harness, _config(("anthropic", "claude-haiku-5-5")))
    r = await harness.chat(acme, model="auto", stream=True, headers=CFG)
    assert r.status_code == 200 and sse_data(r.text)[-1] == "[DONE]"
    assert [req.model for req in adapters["anthropic"].requests] == ["claude-haiku-5-5"]


def test_a_target_is_ranked_at_its_own_models_rates(harness):
    # The provider's registered rates are its default model's (Sonnet's here); scoring a Haiku target at
    # them would rank it as dear as Sonnet.
    _providers(harness)
    [entry] = app.state.routing_service.config_targets(_config(("anthropic", "claude-haiku-5-5")))
    assert entry.default_model == "claude-haiku-5-5"
    assert (entry.cost_per_1m_input, entry.cost_per_1m_output) == prices_for("claude-haiku-5-5") != (2.0, 10.0)


@pytest.mark.asyncio
async def test_a_target_off_the_providers_default_has_its_own_breaker(harness, acme):
    adapters = _providers(harness, _config(("anthropic", "claude-haiku-5-5")))
    breaker = CircuitBreaker("anthropic", failure_threshold=1, cooldown_seconds=30)
    app.state.routing_service.register_circuit_breaker("anthropic", breaker)
    await breaker.record_failure()  # Sonnet, anthropic's default, is failing
    r = await harness.chat(acme, model="auto", headers=CFG)
    assert r.status_code == 200, r.text  # Haiku at anthropic answers to a breaker of its own
    assert [req.model for req in adapters["anthropic"].requests] == ["claude-haiku-5-5"]


@pytest.mark.asyncio
async def test_when_no_listed_target_is_healthy_the_call_stays_with_them_and_is_never_sent_elsewhere(harness, acme):
    adapters = _providers(harness, _config(("anthropic", "claude-sonnet-5-5")))
    app.state.registry.mark_unhealthy("anthropic", may_serve=True)
    assert (await harness.chat(acme, model="auto", headers=CFG)).status_code == 200
    assert len(adapters["anthropic"].requests) == 1
    breaker = CircuitBreaker("anthropic", failure_threshold=1, cooldown_seconds=30)
    app.state.routing_service.register_circuit_breaker("anthropic", breaker)
    await breaker.record_failure()
    r = await harness.chat(acme, model="auto", headers=CFG)
    assert r.status_code == 503, r.text
    assert r.json()["error"]["code"] == "no_provider_available" and "Retry-After" in r.headers
    assert not adapters["openai"].requests and not adapters["anthropic-cheap"].requests


@pytest.mark.asyncio
async def test_fallback_targets_are_health_checked_and_come_after_the_targets(harness, acme):
    adapters = _providers(harness, _config(("anthropic", "claude-sonnet-5-5"),
                                           fallbacks=[("anthropic-cheap", "claude-haiku-5-5"),
                                                      ("openai", "gpt-4o-mini")]))
    app.state.registry.mark_unhealthy("anthropic-cheap")
    service = app.state.routing_service
    plan = await service.plan(_request(), inputs=RouteInputs(config=await service.resolve_config(ACME, "cfg")))
    assert [p.provider_id for p in plan.providers] == ["anthropic", "openai"]  # it was all three
    assert [p.default_model for p in plan.providers] == ["claude-sonnet-5-5", "gpt-4o-mini"]
    assert not adapters["anthropic-cheap"].requests


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["auto", "claude-haiku-5-5"])
async def test_a_target_whose_models_list_fails_leaves_the_call_to_the_healthy_fallback(harness, acme, model):
    _providers(harness, _config(("anthropic", "claude-haiku-5-5"), fallbacks=[("anthropic-cheap", "claude-haiku-5-5")]))
    service = app.state.routing_service
    inputs = RouteInputs(config=await service.resolve_config(ACME, "cfg"))
    request = _request().model_copy(update={"model": model})

    async def order() -> list[str]:
        return [p.provider_id for p in (await service.plan(request, inputs=inputs)).providers]

    app.state.registry.mark_unhealthy("anthropic", may_serve=True)
    assert await order() == ["anthropic-cheap"]
    app.state.registry.mark_unhealthy("anthropic-cheap", may_serve=True)
    assert await order() == ["anthropic", "anthropic-cheap"]
    app.state.registry.mark_unhealthy("anthropic")  # its probe is not even answered
    assert await order() == ["anthropic-cheap"]


@pytest.mark.asyncio
async def test_retry_attempts_caps_the_targets_tried(harness, acme):
    adapters = _providers(harness, _config(("anthropic", "claude-sonnet-5-5"), ("openai", "gpt-4o-mini"),
                                           fallbacks=[("anthropic-cheap", "claude-haiku-5-5")], retry_attempts=2))
    for adapter in adapters.values():
        adapter.replies = [ProviderError.from_status("x", 500, "boom")]
    r = await harness.chat(acme, model="auto", headers=CFG)
    assert r.status_code == 502
    tried = [pid for pid, adapter in adapters.items() if adapter.requests]
    assert len(tried) == 2 and "anthropic-cheap" not in tried


@pytest.mark.asyncio
async def test_a_config_that_does_not_exist_is_the_callers_404(harness, acme):
    adapters = _providers(harness)
    r = await harness.chat(acme, model="auto", headers={"X-Config-Id": "nope"})
    assert r.status_code == 404 and r.json()["error"]["code"] == "routing_config_not_found"
    assert not any(adapter.requests for adapter in adapters.values())


@pytest.mark.asyncio
async def test_a_config_that_cannot_be_read_is_a_503_and_nothing_is_sent(harness, acme):
    adapters = _providers(harness, failing=True)
    r = await harness.chat(acme, model="auto", headers=CFG)
    assert r.status_code == 503 and r.json()["error"]["code"] == "routing_config_unavailable"
    assert r.headers["Retry-After"] == "1"
    assert not any(adapter.requests for adapter in adapters.values())


@pytest.mark.asyncio
async def test_a_pinned_model_goes_only_to_the_listed_providers(harness, acme):
    adapters = _providers(harness, _config(("anthropic-cheap", "claude-haiku-5-5")))
    app.state.registry.mark_unhealthy("anthropic-cheap", may_serve=True)
    r = await harness.chat(acme, model="claude-sonnet-5-5", headers=CFG)
    assert r.status_code == 200 and len(adapters["anthropic-cheap"].requests) == 1
    assert not adapters["anthropic"].requests  # it serves claude-* too, and is healthy, but the config does not list it


@pytest.mark.asyncio
async def test_a_pinned_model_no_listed_provider_serves_is_a_404(harness, acme):
    _providers(harness, _config(("anthropic", "claude-haiku-5-5")))
    r = await harness.chat(acme, model="gpt-4o-mini", headers=CFG)
    assert r.status_code == 404 and r.json()["error"]["code"] == "model_not_found"


@pytest.mark.asyncio
async def test_the_budget_hold_covers_the_targets_model(harness):
    # Opus 5 is $5 / $25 per 1M, Sonnet 5.5 (anthropic's default) $2 / $10. 1000 output tokens bound
    # Sonnet's attempt at about $0.010 and Opus's at about $0.025: a $0.015 cap fits one and not the other.
    adapters = _providers(harness, _config(("anthropic", "claude-opus-5")))
    app.state.registry.mark_unhealthy("anthropic-cheap")
    app.state.registry.mark_unhealthy("openai")
    key = await capped_tenant(harness, monthly_usd=0.015)
    assert (await harness.chat(key, model="claude-sonnet-5-5", max_tokens=1000)).status_code == 200
    r = await harness.chat(key, model="auto", max_tokens=1000, headers=CFG)
    assert r.status_code == 402, r.text
    assert r.json()["error"]["requested_usd"] > 0.015
    assert [req.model for req in adapters["anthropic"].requests if req.model == "claude-opus-5"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("body,param", [
    ({"targets": [{"provider": "anthropic"}]}, "targets[0].model"),
    ({"targets": [{"provider": "anthropic", "model": "m", "region": "eu"}]}, "targets[0].region"),
    ({"targets": [{"provider": "anthropic", "model": "m", "tier": "gold"}]}, "targets[0].tier"),
    ({"targets": [{"provider": "anthropic", "model": "m", "weight": 0}]}, "targets[0].weight"),
    ({"fallback_targets": "anthropic"}, "fallback_targets"),
    ({"retry_attempts": 0}, "retry_attempts"),
    ({"retry_attempts": 11}, "retry_attempts"),
    ({"cost_ceiling": -1}, "cost_ceiling"),
    ({"name": "cheap\0"}, "name"),
    ({"config_id": "cfg\0"}, "config_id"),
    ({"targets": [{"provider": "anthropic", "model": "m\0"}]}, "targets[0].model"),
])
async def test_a_config_the_gateway_cannot_honour_is_the_admins_400(harness, body, param):
    from tests.gateway.app_harness import ADMIN_TOKEN
    harness.keys_mode()
    stored = []

    class Store:
        async def create(self, config):
            stored.append(config)
            return True

    harness.set_state(config_registry=Store())
    r = await harness.request("POST", "/v1/routing/configs", key=ADMIN_TOKEN,
                              json={"tenant": "acme", "config_id": "cfg", **body})
    assert r.status_code == 400, r.text
    assert r.json()["error"]["param"] == param and stored == []


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [[], "cfg", {}, {"tenant": "acme", "config_id": ""}])
async def test_a_config_with_no_id_is_a_400_and_nothing_is_kept(harness, body):
    from tests.gateway.app_harness import ADMIN_TOKEN

    class KeepsNothing(Configs):
        async def create(self, config):
            raise AssertionError("it was kept")

    harness.keys_mode()
    harness.set_state(config_registry=KeepsNothing())
    r = await harness.request("POST", "/v1/routing/configs", key=ADMIN_TOKEN, json=body)
    assert r.status_code == 400 and "config_id" in r.json()["error"]["message"]


@pytest.mark.asyncio
async def test_a_tenant_reads_its_config_as_an_object(harness, acme):
    harness.set_state(config_registry=Configs(_config(("anthropic", "claude-haiku-5-5"), retry_attempts=2)))
    r = await harness.request("GET", "/v1/routing/configs/cfg", key=acme)
    assert r.status_code == 200
    body = r.json()  # at 720cead: one JSON string holding the object
    assert body["targets"][0]["model"] == "claude-haiku-5-5" and body["retry_attempts"] == 2


@pytest.mark.asyncio
async def test_a_config_read_with_its_store_down_is_a_503(harness, acme):
    harness.set_state(config_registry=Configs(failing=True))
    r = await harness.request("GET", "/v1/routing/configs/cfg", key=acme)
    assert r.status_code == 503 and r.json()["error"]["code"] == "routing_config_unavailable"


# -- follow-up (skeptic F1-F3, F5, F6) ------------------------------------------------------------

async def _top_target_breaker_open(service: RoutingService, config: RoutingConfig) -> str:
    """Opens the breaker of the target the config ranks first (a 30 s cooldown); returns its provider."""
    plan = await service.plan(_request(), inputs=RouteInputs(config=config))
    top = plan.providers[0].provider_id
    breaker = CircuitBreaker(top, failure_threshold=1, cooldown_seconds=30)
    service.register_circuit_breaker(top, breaker)
    await breaker.record_failure()
    return top


@pytest.mark.asyncio
async def test_a_target_passed_over_for_its_breaker_does_not_use_up_retry_attempts(harness, acme):
    # Both targets healthy, one call allowed, the first-ranked one's breaker open. The plan was cut to
    # one target before the chain ran, so this was a 503 for the whole cooldown with nothing sent.
    config = _config(("anthropic-cheap", "claude-haiku-5-5"), ("openai", "gpt-4o-mini"), retry_attempts=1)
    adapters = _providers(harness, config)
    top = await _top_target_breaker_open(app.state.routing_service, config)
    r = await harness.chat(acme, model="auto", headers=CFG)
    assert r.status_code == 200, r.text
    other = ({"anthropic-cheap", "openai"} - {top}).pop()
    assert [o["outcome"] for o in r.json()["x_routing"]["attempts"]] == ["breaker_open", "success"]
    assert r.json()["x_routing"]["provider"] == other and len(adapters[other].requests) == 1


@pytest.mark.asyncio
async def test_a_pinned_model_under_a_config_goes_past_an_open_breaker_too(harness, acme):
    config = _config(("anthropic-cheap", "claude-haiku-5-5"), ("anthropic", "claude-sonnet-5-5"), retry_attempts=1)
    adapters = _providers(harness, config)
    breaker = CircuitBreaker("anthropic-cheap", failure_threshold=1, cooldown_seconds=30)
    app.state.routing_service.register_circuit_breaker("anthropic-cheap", breaker)
    await breaker.record_failure()  # Haiku at anthropic-cheap, its default
    r = await harness.chat(acme, model="claude-haiku-5-5", headers=CFG)
    assert r.status_code == 200, r.text
    assert [req.model for req in adapters["anthropic"].requests] == ["claude-haiku-5-5"]


@pytest.mark.asyncio
async def test_a_call_the_gateway_kept_back_does_not_use_up_max_attempts():
    from app.resilience.failover import FailoverChain
    from app.resilience.retry_budget import RetryBudget

    class Target:
        def __init__(self, provider_id):
            self.provider_id = provider_id

    async def action(target):
        if target.provider_id == "full":  # its connection pool is full: nothing was sent
            raise ProviderError.held_back("full", 503, "pool full", code="gateway_overloaded", retry_after_s=1)
        return target.provider_id

    chain = FailoverChain({}, RetryBudget(max_concurrent=10))
    assert await chain.execute([Target("full"), Target("next")], action, max_attempts=1) == "next"


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("targets", [
    (),  # no targets at all
    (("nope", "claude-haiku-5-5"),),  # a provider this gateway does not have
    (("anthropic", "gpt-4o-mini"),),  # a model its provider does not serve
], ids=["empty", "unregistered", "not-served"])
async def test_a_config_the_gateway_has_no_target_of_is_a_422_not_an_outage(harness, acme, targets, stream):
    # Waiting fixes nothing: as a 503 with Retry-After 10, a client retried it twice and gave up.
    adapters = _providers(harness, _config(*targets))
    r = await harness.chat(acme, model="auto", stream=stream, headers=CFG)
    assert r.status_code == 422, r.text
    assert r.json()["error"]["code"] == "routing_config_unusable" and "Retry-After" not in r.headers
    assert not any(adapter.requests for adapter in adapters.values())


@pytest.mark.asyncio
async def test_routing_itself_refuses_a_config_it_has_no_target_of():
    from app.routing.config_registry import RoutingConfigUnusable

    registry = ProviderRegistry(strategy=IntelligenceAware())
    registry.register("openai", FakeAdapter(), base_url="", default_model="gpt-4o-mini", model_patterns=("gpt-*",))
    service = RoutingService(registry)
    with pytest.raises(RoutingConfigUnusable):
        await service.plan(_request(), inputs=RouteInputs(config=_config(("nope", "m"))))


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_a_config_target_reports_the_tier_of_its_model(harness, acme, stream):
    # Haiku asked of anthropic (registered premium, for its default Sonnet): Haiku's tier is the one
    # anthropic-cheap is registered with. It said premium.
    adapters = _providers(harness, _config(("anthropic", "claude-haiku-5-5")))
    adapters["anthropic"].replies = [reply(model="claude-haiku-5-5", provider="anthropic")]
    r = await harness.chat(acme, model="auto", stream=stream, stream_options={"include_usage": True} if stream
                           else None, headers=CFG)
    routing = sse_data(r.text)[-2]["x_routing"] if stream else r.json()["x_routing"]
    assert (routing["provider"], routing["model"], routing["tier"]) == ("anthropic", "claude-haiku-5-5", "cheap")


def test_a_target_model_no_provider_defaults_to_has_the_configs_own_tier_label(harness):
    _providers(harness)
    config = RoutingConfig(config_id="cfg", tenant_id=ACME,
                           targets=[RoutingTarget("anthropic", "claude-opus-5", tier="standard")])
    [entry] = app.state.routing_service.config_targets(config)
    assert entry.tier == "standard"  # not anthropic's premium, which is Sonnet's


@pytest.mark.asyncio
async def test_a_cached_reply_reports_the_tier_that_answered(harness, acme):
    from app.cache.exact_cache import ExactMatchCache
    from app.cache.pipeline import CachePipeline
    from app.cache.coalescer import RequestCoalescer

    adapters = _providers(harness, _config(("anthropic", "claude-haiku-5-5")))
    adapters["anthropic"].replies = [reply(model="claude-haiku-5-5", provider="anthropic")]
    harness.set_state(cache_pipeline=CachePipeline(ExactMatchCache(harness.redis), None, RequestCoalescer(),
                                                   app.state.routing_service))
    first = await harness.chat(acme, model="auto", headers=CFG)
    second = await harness.chat(acme, model="auto", headers=CFG)
    assert second.json()["x_routing"]["cache_status"] == "exact", second.text
    assert [r.json()["x_routing"]["tier"] for r in (first, second)] == ["cheap", "cheap"]


@pytest.mark.asyncio
async def test_shadow_traffic_does_not_copy_a_config_routed_prompt_elsewhere(harness, acme):
    import asyncio

    from app.experiments.shadow_traffic import ShadowTrafficManager

    adapters = _providers(harness, _config(("anthropic", "claude-haiku-5-5")))
    shadow = ShadowTrafficManager()
    shadow._percentage, shadow._target_provider = 1.0, "openai"  # every call, to a provider not listed
    harness.set_state(shadow_traffic=shadow)
    assert (await harness.chat(acme, model="auto", headers=CFG)).status_code == 200
    await asyncio.sleep(0.05)  # a shadow copy is sent from a task of its own
    assert not adapters["openai"].requests


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_a_call_under_a_config_is_not_classified(harness, acme, stream):
    # The config's plan never reads the verdict, and the classifier can be a paid call nobody is billed for.
    from tests.gateway.test_auto_tiers import CountingClassifier

    _providers(harness, _config(("anthropic", "claude-haiku-5-5")))
    counting = CountingClassifier()
    app.state.registry.strategy_instance._classifier = counting
    r = await harness.chat(acme, model="auto", stream=stream, headers=CFG)
    assert r.status_code == 200, r.text
    assert counting.prompts == []

# -- the registry: what each process keeps, and for how long -----------------------------------

class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class Postgres:
    """routing_configs as a dict, or down."""

    def __init__(self):
        self.rows: dict[tuple[str, str], RoutingConfig] = {}
        self.down = False

    async def load(self, tenant_id, config_id):
        if self.down:
            raise OSError("connection refused")
        return self.rows.get((tenant_id, config_id))


def _registry(monkeypatch, postgres: Postgres, *, redis=None, clock=None) -> ConfigRegistry:
    monkeypatch.setattr(ConfigRegistry, "_load", staticmethod(postgres.load))
    return ConfigRegistry(redis_client=redis, clock=clock or Clock())


@pytest.mark.asyncio
async def test_a_failed_lookup_raises_rather_than_looking_like_no_config(monkeypatch):
    postgres = Postgres()
    postgres.down = True
    with pytest.raises(ConfigLookupFailed):
        await _registry(monkeypatch, postgres).get("acme", "cfg")


@pytest.mark.asyncio
async def test_without_redis_a_process_keeps_its_copy_for_the_cache_ttl_only(monkeypatch):
    postgres, clock = Postgres(), Clock()
    postgres.rows[("acme", "cfg")] = _stored()
    registry = _registry(monkeypatch, postgres, clock=clock)
    assert await registry.get("acme", "cfg") is not None
    del postgres.rows[("acme", "cfg")]  # another instance deleted it
    clock.now += CACHE_TTL - 1
    assert await registry.get("acme", "cfg") is not None
    clock.now += 1
    assert await registry.get("acme", "cfg") is None  # at 720cead: served until restart


@pytest.mark.asyncio
async def test_with_redis_up_a_change_elsewhere_is_seen_at_once(monkeypatch):
    postgres = Postgres()
    postgres.rows[("acme", "cfg")] = _stored()
    redis = fakeredis.FakeAsyncRedis(decode_responses=True)
    here = _registry(monkeypatch, postgres, redis=redis)
    assert await here.get("acme", "cfg") is not None
    # Another instance deletes it: the row and the Redis copy go; this process's copy stays.
    del postgres.rows[("acme", "cfg")]
    await redis.delete(here._cache_key("acme", "cfg"))
    assert await here.get("acme", "cfg") is None


@pytest.mark.asyncio
async def test_with_redis_down_the_fresh_copy_answers(monkeypatch):
    postgres = Postgres()
    postgres.rows[("acme", "cfg")] = _stored()

    class DownRedis:
        async def get(self, key):
            raise ConnectionError("down")

        async def setex(self, *args):
            raise ConnectionError("down")

    registry = _registry(monkeypatch, postgres, redis=DownRedis())
    assert await registry.get("acme", "cfg") is not None
    postgres.down = True
    assert await registry.get("acme", "cfg") is not None  # within CACHE_TTL, from this process


def _stored() -> RoutingConfig:
    return RoutingConfig(config_id="cfg", tenant_id="acme", targets=[RoutingTarget("anthropic", "claude-haiku-5-5")])
