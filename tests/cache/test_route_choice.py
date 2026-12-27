"""What chose the model is in every cache key: a routing config (X-Config-Id), or the provider of an A/B variant.

An "auto" call names no model, so two of them with the same body used to share one answer although
their configs send them to different models.
"""
import asyncio
import dataclasses

import fakeredis
import pytest

from app.cache.coalescer import RequestCoalescer
from app.cache.exact_cache import ExactMatchCache
from app.cache.pipeline import CachePipeline, route_choice
from app.cache.policy import CachePolicy
from app.cache.semantic_cache import SemanticCache
from app.gateway.models import InferRouteRequest, InferRouteResponse, InferRouteUsage
from app.routing.config_registry import RoutingConfig, RoutingTarget
from app.routing.routing_service import RouteInputs

OPENAI = RoutingConfig(config_id="cheap", tenant_id="t", targets=[RoutingTarget("openai", "gpt-4o-mini")])
CLAUDE = RoutingConfig(config_id="best", tenant_id="t", targets=[RoutingTarget("anthropic", "claude-sonnet-5-5")])


class Router:
    """Answers as the provider the inputs choose; holds the calls while `released` is not set."""

    def __init__(self):
        self.calls = 0
        self.released = asyncio.Event()
        self.released.set()

    async def route(self, request, extra_headers=None, preferred_provider=None, inputs=None):
        self.calls += 1
        await self.released.wait()
        config = inputs.config if inputs else None
        provider = config.targets[0].provider if config else preferred_provider or "default"
        return InferRouteResponse(content=provider, model="m", provider=provider,
                                  usage=InferRouteUsage(input_tokens=1, output_tokens=1))


class SameVector:
    async def embed(self, text):
        return [1.0, 0.0]


@pytest.fixture
def router():
    return Router()


@pytest.fixture
def pipeline(router):
    redis = fakeredis.FakeAsyncRedis(decode_responses=True)
    return CachePipeline(ExactMatchCache(redis), SemanticCache(redis, SameVector()), RequestCoalescer(), router)


async def ask(pipeline, text="hi", config=None, provider=None) -> tuple[str, str]:
    request = InferRouteRequest.model_validate({"model": "auto", "messages": [{"role": "user", "content": text}]})
    response, source = await pipeline.process("t", request, preferred_provider=provider,
                                              policy=CachePolicy(semantic=True), inputs=RouteInputs(config=config))
    await pipeline.drain()
    return response.content, source


@pytest.mark.asyncio
@pytest.mark.parametrize("text,source", [("hi", "exact"), ("hello", "semantic")])
async def test_an_answer_is_reused_only_under_the_config_it_was_made_for(pipeline, text, source):
    assert await ask(pipeline, config=CLAUDE) == ("anthropic", "upstream")
    assert await ask(pipeline, text, OPENAI) == ("openai", "upstream")
    assert await ask(pipeline, text) == ("default", "upstream")
    assert await ask(pipeline, "hey", CLAUDE) == ("anthropic", "semantic")
    # The same config again, each tier: the control.
    assert await ask(pipeline, text, CLAUDE) == ("anthropic", source)


@pytest.mark.asyncio
async def test_an_edited_config_takes_effect_at_once(pipeline):
    assert await ask(pipeline, config=CLAUDE) == ("anthropic", "upstream")
    edited = dataclasses.replace(CLAUDE, targets=OPENAI.targets)
    assert await ask(pipeline, config=edited) == ("openai", "upstream")


@pytest.mark.asyncio
async def test_each_ab_variant_has_answers_of_its_own(pipeline):
    assert await ask(pipeline, provider="a") == ("a", "upstream")
    assert await ask(pipeline, provider="b") == ("b", "upstream")
    assert await ask(pipeline, provider="a") == ("a", "exact")


@pytest.mark.asyncio
async def test_calls_in_flight_are_shared_only_under_one_config(pipeline, router):
    router.released.clear()
    asked = [asyncio.create_task(ask(pipeline, config=config)) for config in (CLAUDE, OPENAI, CLAUDE, None)]
    for _ in range(1000):  # turns of the loop, not time: every call that will be made is made
        await asyncio.sleep(0)
    assert router.calls == 3
    router.released.set()
    assert await asyncio.gather(*asked) == [("anthropic", "upstream"), ("openai", "upstream"),
                                            ("anthropic", "coalesced"), ("default", "upstream")]


def test_every_field_of_a_config_is_in_the_key():
    other = {"config_id": "x", "tenant_id": "x", "name": "x", "targets": OPENAI.targets,
             "fallback_targets": OPENAI.targets, "latency_budget_ms": 5, "cost_ceiling": 5.0, "retry_attempts": 5}
    assert set(other) == {field.name for field in dataclasses.fields(RoutingConfig)}
    keys = {route_choice(None, dataclasses.replace(CLAUDE, **{name: value})) for name, value in other.items()}
    assert len(keys | {route_choice(None, CLAUDE)}) == len(other) + 1
    # The registry reads it from Postgres once and from Redis after that.
    assert route_choice(None, RoutingConfig.from_json(CLAUDE.to_json())) == route_choice(None, CLAUDE)


def test_a_config_overrides_the_variant_and_without_either_the_key_is_as_it_was():
    assert route_choice("a", CLAUDE) == route_choice("b", CLAUDE) == route_choice(None, CLAUDE)
    assert route_choice("a", None) != route_choice("b", None)
    assert route_choice(None, None) == ""


@pytest.mark.asyncio
async def test_an_answer_cached_before_the_choice_was_in_the_keys_is_still_found(pipeline, router):
    """An upgrade must not empty the cache of the tenants that use neither."""
    request = InferRouteRequest.model_validate({"model": "auto", "messages": [{"role": "user", "content": "hi"}]})
    kept = InferRouteResponse(content="kept", model="m", provider="p",
                              usage=InferRouteUsage(input_tokens=1, output_tokens=1))
    await pipeline._exact.set("t", request, kept)  # under request_hash() alone, pinned in test_cache_keys.py
    assert await ask(pipeline) == ("kept", "exact")
    assert router.calls == 0


@pytest.mark.asyncio
async def test_the_provider_side_sees_the_request_as_the_caller_sent_it(pipeline, router, monkeypatch):
    sent = []
    real = router.route

    async def route(request, **kwargs):
        sent.append(request)
        return await real(request, **kwargs)

    monkeypatch.setattr(router, "route", route)
    await ask(pipeline, config=CLAUDE)
    assert [request.namespace for request in sent] == [None]  # the config is in the keys only
