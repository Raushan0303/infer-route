"""A call held back because a provider asked for no more is the provider's failure, not the caller's (RUN-N1).

It got the 429 code of the tenant's own rate limit and named no provider, so
the metrics booked it as the caller's doing: with one of two models
rate-limited, 314 of 320 failed calls left the failure ratio, no attempt was
counted for ProviderRateLimiting, and nothing fired.
"""
import asyncio
import json

import pytest
from prometheus_client import REGISTRY

from app.adapters.errors import ProviderError
from app.auth.keys import Limits
from app.cache.coalescer import RequestCoalescer
from app.cache.exact_cache import ExactMatchCache
from app.cache.pipeline import CachePipeline
from app.core.config import settings
from app.observability.logs import configure_logging
from app.routing.provider_registry import UNPROVEN_CALLS
from tests.gateway.app_harness import SONNET, FakeAdapter, reply

CHAT = "/v1/chat/completions"


def responses(status: int, cause: str, provider: str) -> tuple[str, dict]:
    return "inferroute_http_responses_total", {"route": CHAT, "status_code": str(status), "cause": cause,
                                               "provider": provider}


def held(cause: str, provider: str = "anthropic") -> tuple[str, dict]:
    return "inferroute_provider_held_back_total", {"provider": provider, "cause": cause}


def attempts(outcome: str, provider: str = "anthropic", family: str = "claude-sonnet-5-5") -> tuple[str, dict]:
    return "inferroute_provider_attempts_total", {"provider": provider, "model_family": family, "outcome": outcome}


def counted(*samples: tuple[str, dict]):
    """How far each sample moves from here on, read by calling the result."""
    def now() -> list[float]:
        return [REGISTRY.get_sample_value(name, labels) or 0.0 for name, labels in samples]
    start = now()
    return lambda: [after - before for after, before in zip(now(), start, strict=True)]


def busy(status: int) -> ProviderError:
    return ProviderError.from_status("anthropic", status, "busy", retry_after_s=30)


async def _tenants(harness, *names: str) -> list[str]:
    harness.keys_mode()
    return [await harness.issue(name) for name in names]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("status,answer,cause", [(429, 429, "provider_rate_limited"), (529, 503, "provider_overloaded")])
async def test_a_call_held_back_counts_against_the_provider_that_asked_for_the_wait(harness, capsys, stream, status,
                                                                                     answer, cause):
    adapter = harness.sonnet(busy(status))
    keys = await _tenants(harness, "acme", "bravo", "coyote")
    configure_logging("INFO", "json")
    why = "rate_limited" if status == 429 else "overloaded"
    moved = counted(responses(answer, cause, "anthropic"), held(why),
                    attempts("rate_limited"), attempts("provider_error"))
    capsys.readouterr()
    for key in [*keys, *keys]:
        assert (await harness.chat(key, stream=stream)).status_code == answer
    assert len(adapter.requests) == 2  # two tenants were told to wait: the other four calls were never sent
    assert moved() == [6, 4, *([2, 0] if status == 429 else [0, 2])]
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]
    access = [line for line in lines if line.get("event") == "access"]
    assert {(line["level"], line["cause"], line["provider"]) for line in access} == {("WARNING", cause, "anthropic")}
    assert len(access) == 6


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_calls_before_the_end_of_a_wait_only_this_tenant_was_told_are_its_own(harness, stream):
    """One tenant's oversized prompts got one 429; the 59 calls it then sent into the wait paged on-call, with every
    other tenant served."""
    adapter = harness.sonnet(busy(429))
    acme, bravo = await _tenants(harness, "acme", "bravo")
    told = "told_to_wait"
    moved = counted(responses(429, "provider_rate_limited", "anthropic"), responses(429, told, "anthropic"),
                    held("rate_limited"))
    for _ in range(4):
        assert (await harness.chat(acme, stream=stream)).status_code == 429
    assert moved() == [1, 3, 3] and len(adapter.requests) == 1
    assert (await harness.chat(bravo, stream=stream)).status_code == 429  # told too: now it is everyone's wait
    assert (await harness.chat(acme, stream=stream)).status_code == 429
    assert moved() == [3, 3, 4]


@pytest.mark.asyncio
async def test_a_wait_everyone_is_under_is_the_providers_though_another_was_told_to_this_tenant_alone(harness):
    limited = FakeAdapter(ProviderError.from_status("openai", 429, "busy", retry_after_s=30))
    harness.providers(anthropic=(*SONNET, FakeAdapter(busy(429))), openai=("gpt-4o-mini", ("gpt-*",), limited))
    acme, bravo = await _tenants(harness, "acme", "bravo")
    for key, model in ((acme, "auto"), (bravo, "claude-sonnet-5-5")):  # anthropic told two, openai one
        await harness.chat(key, model=model)
    before = sum(_causes("told_to_wait"))
    assert (await harness.chat(acme, model="auto")).status_code == 429
    assert sum(_causes("told_to_wait")) == before


def _causes(cause: str) -> list[float]:
    return [sample.value for metric in REGISTRY.collect() for sample in metric.samples
            if sample.name == "inferroute_http_responses_total" and sample.labels["cause"] == cause]


@pytest.mark.asyncio
async def test_a_call_that_shares_anothers_rate_limited_answer_names_the_provider_too(harness):
    """A coalesced call makes no attempt of its own, so nothing had named the provider: its 429 was "the caller's"."""
    started, go_on = asyncio.Event(), asyncio.Event()

    class Limited(FakeAdapter):
        async def complete(self, request, extra_headers=None):
            self.requests.append(request)
            started.set()
            await go_on.wait()
            raise busy(429)

    adapter, joined = Limited(), asyncio.Event()
    service = harness.providers(anthropic=(*SONNET, adapter))

    class SeenJoin(RequestCoalescer):
        async def join(self, key, factory, then=None, **rules):
            if key in self._in_flight:
                joined.set()
            return await super().join(key, factory, then, **rules)

    harness.set_state(cache_pipeline=CachePipeline(ExactMatchCache(harness.redis), None, SeenJoin(), service))
    harness.open_mode()
    moved = counted(responses(429, "provider_rate_limited", "anthropic"))
    first = asyncio.create_task(harness.chat())
    await asyncio.wait_for(started.wait(), 30)
    second = asyncio.create_task(harness.chat())
    await asyncio.wait_for(joined.wait(), 30)
    go_on.set()
    assert [r.status_code for r in await asyncio.gather(first, second)] == [429, 429]
    assert len(adapter.requests) == 1 and moved() == [2]


@pytest.mark.asyncio
async def test_a_used_up_share_of_the_account_is_the_accounts_limit_and_no_attempt(harness, monkeypatch):
    """The tenant is inside its own plan: what ran out is what the operator bought. It was a "provider_error"."""
    monkeypatch.setattr(settings, "upstream_requests_per_minute", "anthropic=5")
    harness.sonnet(reply())
    [key] = await _tenants(harness, "acme")
    moved = counted(responses(429, "provider_rate_limited", "anthropic"), held("share_used_up"),
                    attempts("success"), attempts("provider_error"))
    assert [(await harness.chat(key)).status_code for _ in range(5)] == [200, 200, 200, 200, 429]
    assert moved() == [1, 1, 4, 0]


@pytest.mark.asyncio
async def test_a_full_connection_pool_is_the_gateways_own_and_no_attempt(harness):
    harness.sonnet(ProviderError.pool_full("anthropic"))
    [key] = await _tenants(harness, "acme")
    moved = counted(held("gateway_busy"), attempts("provider_error"))
    assert (await harness.chat(key)).status_code == 503
    assert moved() == [1, 0]


@pytest.mark.asyncio
async def test_a_call_past_the_few_an_unhealthy_provider_gets_is_counted_as_held_back_for_its_health(harness):
    adapter = FakeAdapter(reply())
    registry = harness.providers(anthropic=(*SONNET, adapter))._registry
    [key] = await _tenants(harness, "acme")
    registry.mark_unhealthy("anthropic", may_serve=True)
    for _ in range(UNPROVEN_CALLS):
        registry.increment_in_flight("anthropic")
    moved = counted(held("unhealthy"), held("gateway_busy"), attempts("provider_error"))
    refused = await harness.chat(key)
    assert (refused.status_code, refused.headers["retry-after"]) == (503, "1")
    assert moved() == [1, 0, 0] and not adapter.requests


@pytest.mark.asyncio
async def test_a_wait_that_failover_hides_from_the_caller_is_counted_all_the_same(harness):
    harness.providers(anthropic=(*SONNET, FakeAdapter(busy(429))),
                      openai=("gpt-4o-mini", ("gpt-*",), FakeAdapter(reply(model="gpt-4o-mini", provider="openai"))))
    keys = await _tenants(harness, "acme", "bravo")
    moved = counted(held("rate_limited"), attempts("rate_limited"), responses(200, "none", "openai"))
    for key in keys * 4:  # round robin: half of them start at anthropic
        assert (await harness.chat(key, model="auto")).status_code == 200
    held_back, limited, served = moved()
    assert served == 8 and limited >= 1 and held_back + limited == 4


@pytest.mark.asyncio
async def test_the_tenants_own_rate_limit_stays_the_callers(harness):
    harness.sonnet(reply())
    harness.rate_limits()
    harness.keys_mode()
    key = await harness.issue("acme", limits=Limits(requests_per_minute=1))
    moved = counted(responses(429, "rate_limited", "none"))
    assert [(await harness.chat(key)).status_code for _ in range(2)] == [200, 429]
    assert moved() == [1]
