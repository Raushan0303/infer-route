"""The app's own answers, and what a served chat leaves behind it: experiments, shadow copies, traces."""
import asyncio
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app.experiments.ab_router import ABRouter
from app.experiments.shadow_traffic import ShadowTrafficManager
from app.gateway import routes
from app.gateway.models import InferRouteUsage
from app.main import app
from app.observability.tracing import TracingContext
from app.observability.tracing_backend import NoopBackend
from tests.fake_clock import FakeClock
from tests.gateway.app_harness import ADMIN_TOKEN, SONNET, FakeAdapter, reply


def test_health_endpoint():
    # Changed on purpose (package 14): /v1/health answers as ready, and here
    # Postgres is at a closed port (tests/conftest.py), so it is a 503. The
    # process itself answers: liveness is a 200.
    with TestClient(app) as client:
        live = client.get("/v1/health/live")
        resp = client.get("/v1/health")
    assert live.status_code == 200 and live.json()["service"] == "inferroute"
    assert resp.status_code == 503
    assert resp.json()["service"] == "inferroute" and resp.json()["status"] == "not_ready"


def test_chat_completions_returns_valid_status():
    with TestClient(app) as client:
        resp = client.post(
            "/v1/chat/completions",
            json={
                "model": "test",
                "messages": [{"role": "user", "content": "hi"}],
            },
        )
        # "test" is a pinned model no registered provider serves: an OpenAI-style 404.
        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == "model_not_found"


@pytest.mark.asyncio
@pytest.mark.parametrize("part, state", [
    ("cache", "cache_pipeline"), ("rate_limiting", "rate_limiter"), ("experiments", "ab_router"), ("rag", "rag_service"),
    ("tracing", "tracing_ctx")])
async def test_the_operator_sees_which_parts_are_on(harness, part, state):
    harness.sonnet()
    harness.open_mode()
    harness.set_state(readiness=None)

    async def seen() -> dict:
        health = (await harness.request("GET", "/v1/health")).json()
        return {name: health[name] for name in ("cache", "rate_limiting", "experiments", "rag", "tracing")}

    off = await seen()
    assert set(off.values()) == {"disabled"}
    harness.set_state(**{state: _On()})
    assert await seen() == {**off, part: "enabled"}


class _On:
    """Any part of the gateway, there and used by nobody here."""

    def __getattr__(self, name):
        async def nothing(*args, **kwargs):
            return None

        return nothing


class CacheHit:
    """A cache that has the reply, with the usage the call it was made for billed."""

    async def process(self, tenant_id, request, **kwargs):
        return reply(usage=InferRouteUsage(input_tokens=60, output_tokens=10)), "exact"


@pytest.fixture
def clock(monkeypatch) -> FakeClock:
    clock = FakeClock()
    monkeypatch.setattr(routes, "time", SimpleNamespace(monotonic=clock, time=clock))
    return clock


def _an_experiment(harness, clock: FakeClock) -> ABRouter:
    class TakesTwoSeconds(FakeAdapter):
        async def complete(self, request, extra_headers=None):
            clock.advance(2.0)
            return await super().complete(request, extra_headers)

    experiment = ABRouter()
    experiment._provider_a, experiment._provider_b, experiment._split = "anthropic", "anthropic", 1.0  # all to A
    harness.providers(anthropic=(*SONNET, TakesTwoSeconds()))
    harness.set_state(ab_router=experiment)
    harness.open_mode()
    return experiment


@pytest.mark.asyncio
async def test_an_experiment_is_told_what_each_call_it_chose_cost_and_took(harness, clock):
    """Promoting a challenger rests on these figures, so a cached reply (free, and at once) is left out of them."""
    experiment = _an_experiment(harness, clock)
    cost = (await harness.chat(model="auto")).json()["cost_usd"]
    told = experiment.get_stats()["A"]
    assert cost > 0 and (told["count"], told["avg_cost"], told["avg_latency_ms"]) == (1, cost, 2000.0)
    assert (await harness.chat()).status_code == 200  # a named model is no part of the experiment
    harness.set_state(cache_pipeline=CacheHit())
    assert (await harness.chat(model="auto")).status_code == 200
    assert experiment.get_stats()["A"]["count"] == 1


@pytest.mark.asyncio
async def test_a_call_of_unknown_price_adds_nothing_to_an_experiments_cost(harness, clock):
    experiment = _an_experiment(harness, clock)
    house = FakeAdapter(reply(model="house-model", provider="house"))
    harness.providers(house=("house-model", (), house))
    assert (await harness.chat(model="auto")).json()["cost_usd"] is None
    assert (experiment.get_stats()["A"]["count"], experiment.get_stats()["A"]["avg_cost"]) == (1, 0.0)


@pytest.mark.asyncio
async def test_the_operator_reads_the_experiment_and_is_told_when_there_is_none(harness, clock):
    experiment = _an_experiment(harness, clock)
    harness.keys_mode()

    async def read(what: str):
        return (await harness.request("GET", f"/v1/experiments/{what}", key=ADMIN_TOKEN)).json()

    assert await read("stats") == experiment.get_stats() and await read("swaps") == {"swaps": []}
    harness.set_state(ab_router=None)
    assert (await read("stats"), await read("swaps")) == ({"experiments": "disabled"}, {"swaps": []})
    refused = await harness.request("POST", "/v1/experiments/promote", key=ADMIN_TOKEN, json={})
    assert refused.status_code == 503


@pytest.mark.asyncio
async def test_an_experiment_keeps_a_caller_s_user_with_one_variant(harness, monkeypatch, clock):
    experiment, users = _an_experiment(harness, clock), []
    assign = experiment.assign_variant
    monkeypatch.setattr(experiment, "assign_variant", lambda tenant, user: users.append(user) or assign(tenant, user))
    for fields in ({"user": "end-user-7"}, {}):
        assert (await harness.chat(model="auto", **fields)).status_code == 200
    assert users == ["end-user-7", ""]


@pytest.mark.asyncio
@pytest.mark.parametrize("model, copies", [("auto", 1), ("claude-sonnet-5-5", 0)])
async def test_only_an_auto_call_is_copied_to_the_shadow_provider(harness, model, copies):
    shadow, copied = ShadowTrafficManager(), FakeAdapter(reply(provider="vllm"))
    shadow._percentage, shadow._target_provider = 1.1, "vllm"  # every call
    harness.providers(anthropic=(*SONNET, FakeAdapter()), vllm=("llama", ("llama*",), copied))
    harness.set_state(shadow_traffic=shadow)
    harness.open_mode()
    app.state.registry.mark_unhealthy("vllm")  # the call itself goes to Claude
    assert (await harness.chat(model=model)).status_code == 200
    for _ in range(20):  # the copy is sent from a task of its own
        await asyncio.sleep(0)
    assert len(copied.requests) == copies


@pytest.mark.asyncio
async def test_a_gateway_that_shadows_nothing_serves_auto_beside_the_usual_shadow_provider(harness):
    harness.providers(anthropic=(*SONNET, FakeAdapter()), vllm=("llama", ("llama*",), FakeAdapter()))
    harness.open_mode()
    assert (await harness.chat(model="auto")).status_code == 200


@pytest.mark.asyncio
@pytest.mark.parametrize("provider, tier", [("anthropic", "premium"), ("gone", None)])
async def test_a_cached_reply_that_names_no_tier_has_its_providers(harness, monkeypatch, provider, tier):
    class Kept(CacheHit):
        async def process(self, *args, **kwargs):
            return reply(provider=provider), "exact"

    harness.sonnet()
    monkeypatch.setattr(app.state.registry.get_all()[0], "tier", "premium")
    harness.set_state(cache_pipeline=Kept())
    harness.open_mode()
    assert (await harness.chat(model="auto")).json()["x_routing"]["tier"] == tier


@pytest.mark.asyncio
async def test_a_trace_says_whether_its_reply_came_from_the_cache(harness):
    tracing, ended = TracingContext(backend=NoopBackend()), []
    end_span = tracing.end_span
    tracing.end_span = lambda span: (ended.append(span), end_span(span))
    harness.sonnet()
    harness.set_state(tracing_ctx=tracing)
    harness.open_mode()
    await harness.chat()
    harness.set_state(cache_pipeline=CacheHit())
    await harness.chat()
    assert [span.cache_hit for span in ended] == [False, True]
