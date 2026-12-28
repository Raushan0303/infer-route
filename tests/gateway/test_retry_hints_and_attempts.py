"""A client is told when to retry, and what routing tried (RR-9).

At 720cead a 503 no_provider_available carried no Retry-After, though the
gateway knew when its next breaker test was due, and a 502 dropped the wait
an upstream gave. A reply named only the provider that answered and an
error only the last failure: x_routing.attempts now lists each provider
routing considered, the model asked for and how it ended, never the
provider's own error text.
"""
import json

import pytest

from app.adapters.errors import ProviderError
from app.gateway.models import InferRouteUsage
from app.main import app
from app.resilience.attempts_trail import collect_attempts, outcome_of, record_attempt
from app.resilience.circuit_breaker import CircuitBreaker, CircuitBreakerState
from tests.gateway.app_harness import FakeAdapter, reply
from tests.gateway.test_streaming import sse_data

SECRET = "account acct_42 is past its spend limit"  # provider text that must not reach the trail


def _two(harness, anthropic, openai):
    return harness.providers(anthropic=("claude-sonnet-5-5", ("claude-*",), anthropic),
                             openai=("gpt-4o-mini", ("gpt-*",), openai))


async def _trip(breaker: CircuitBreaker) -> None:
    for _ in range(5):
        await breaker.record_failure()
    assert breaker.state == CircuitBreakerState.OPEN


@pytest.mark.asyncio
async def test_every_breaker_open_is_a_503_that_says_when_the_soonest_test_is_due(harness):
    service = _two(harness, FakeAdapter(), FakeAdapter())
    harness.open_mode()
    for breaker in service._circuit_breakers.values():  # 30 s cooldowns (the harness's)
        await _trip(breaker)
    r = await harness.chat(model="auto")
    assert (r.status_code, r.json()["error"]["code"]) == (503, "no_provider_available")
    assert 28 <= int(r.headers["Retry-After"]) <= 30
    assert r.json()["x_routing"]["attempts"] == [
        {"provider": "anthropic", "model": "claude-sonnet-5-5", "outcome": "breaker_open"},
        {"provider": "openai", "model": "gpt-4o-mini", "outcome": "breaker_open"},
    ]


@pytest.mark.asyncio
async def test_with_no_provider_healthy_the_breakers_wait_is_the_one_given(harness):
    """It was the next health check's: a 503 on the probe's word alone, which a models list can get wrong (ROUTE-N1)."""
    service = _two(harness, FakeAdapter(), FakeAdapter())
    harness.open_mode()
    for provider_id in ("anthropic", "openai"):
        app.state.registry.mark_unhealthy(provider_id, may_serve=True)
    assert (await harness.chat(model="claude-sonnet-5-5")).status_code == 200
    await _trip(service._circuit_breakers["anthropic"])
    r = await harness.chat(model="claude-sonnet-5-5")
    assert r.status_code == 503 and 28 <= int(r.headers["Retry-After"]) <= 30


@pytest.mark.asyncio
async def test_a_502_passes_on_the_wait_an_upstream_gave(harness):
    overloaded = ProviderError.from_status("anthropic", 529, "overloaded", retry_after_s=6.2)
    _two(harness, FakeAdapter(overloaded), FakeAdapter(ProviderError.from_status("openai", 500, SECRET)))
    harness.open_mode()
    r = await harness.chat(model="auto")
    assert r.status_code == 502 and r.headers["Retry-After"] == "7"


@pytest.mark.asyncio
async def test_a_502_with_no_wait_to_give_leaves_the_clients_backoff_alone(harness):
    _two(harness, FakeAdapter(ProviderError.from_status("anthropic", 500, "boom")),
         FakeAdapter(ProviderError.from_status("openai", 500, SECRET)))
    harness.open_mode()
    r = await harness.chat(model="auto")
    assert r.status_code == 502 and "Retry-After" not in r.headers


@pytest.mark.asyncio
async def test_a_failed_over_reply_lists_each_attempt(harness):
    _two(harness, FakeAdapter(ProviderError.from_status("anthropic", 500, SECRET)),
         FakeAdapter(reply(model="gpt-4o-mini", provider="openai")))
    harness.open_mode()
    attempts = []
    for _ in range(2):  # round robin: one of the two calls starts at anthropic
        r = await harness.chat(model="auto")
        assert r.status_code == 200
        attempts.append(r.json()["x_routing"]["attempts"])
    assert [{"provider": "openai", "model": "gpt-4o-mini", "outcome": "success"}] in attempts
    assert [{"provider": "anthropic", "model": "claude-sonnet-5-5", "outcome": "provider_error"},
            {"provider": "openai", "model": "gpt-4o-mini", "outcome": "success"}] in attempts


@pytest.mark.asyncio
async def test_an_error_lists_each_attempt_without_the_providers_text(harness):
    _two(harness, FakeAdapter(ProviderError.from_status("anthropic", 429, SECRET, retry_after_s=3)),
         FakeAdapter(ProviderError.from_status("openai", 500, SECRET)))
    harness.open_mode()
    r = await harness.chat(model="auto")
    assert r.status_code == 502
    trail = r.json()["x_routing"]["attempts"]
    assert sorted(a["outcome"] for a in trail) == ["provider_error", "rate_limited"]
    assert SECRET not in json.dumps(trail) and "acct_42" not in json.dumps(trail)


@pytest.mark.asyncio
async def test_a_pinned_request_names_the_pinned_model_in_its_trail(harness):
    harness.providers(anthropic=("claude-sonnet-5-5", ("claude-*",), FakeAdapter(reply(model="claude-haiku-5-5"))))
    harness.open_mode()
    r = await harness.chat(model="claude-haiku-5-5")
    assert r.json()["x_routing"]["attempts"] == [
        {"provider": "anthropic", "model": "claude-haiku-5-5", "outcome": "success"}]


@pytest.mark.asyncio
async def test_a_refusal_before_routing_has_no_trail(harness):
    harness.sonnet()
    harness.open_mode()
    r = await harness.chat(model="auto", temperature="hot")
    assert r.status_code == 400 and "x_routing" not in r.json()


@pytest.mark.asyncio
async def test_a_stream_lists_its_attempts_in_the_usage_chunk(harness):
    usage = InferRouteUsage(input_tokens=10, output_tokens=2)
    _two(harness, FakeAdapter(ProviderError.from_status("anthropic", 500, SECRET)),
         FakeAdapter(reply(model="gpt-4o-mini", provider="openai", usage=usage)))
    harness.open_mode()
    trails = []
    for _ in range(2):
        r = await harness.chat(model="auto", stream=True, stream_options={"include_usage": True})
        *_, usage_chunk, _done = sse_data(r.text)
        trails.append([a["outcome"] for a in usage_chunk["x_routing"]["attempts"]])
    assert ["provider_error", "success"] in trails


def test_outcomes_come_from_a_fixed_list():
    assert outcome_of(None) == "success"
    assert outcome_of(RuntimeError(SECRET)) == "gateway_error"
    assert outcome_of(ProviderError.from_status("p", 529, SECRET)) == "overloaded"
    assert outcome_of(ProviderError.from_status("p", 400, SECRET)) == "refused"
    assert outcome_of(ProviderError.no_answer("p", SECRET, model="m")) == "unanswered"
    assert outcome_of(ProviderError.held_back("p", 503, SECRET, code="gateway_overloaded", retry_after_s=1)) == "held_back"


def test_outside_a_request_nothing_collects():
    record_attempt("p", "m", "success")  # no collector: goes nowhere, raises nothing
    with collect_attempts() as attempts:
        record_attempt("p", "", "success")
    assert attempts == [{"provider": "p", "model": None, "outcome": "success"}]


@pytest.mark.asyncio
async def test_a_breaker_says_how_long_until_its_next_test():
    now = [100.0]
    breaker = CircuitBreaker("p", failure_threshold=1, cooldown_seconds=30, half_open_max_calls=1, clock=lambda: now[0])
    assert breaker.seconds_until_test == 0
    await breaker.record_failure()
    now[0] += 12
    assert breaker.seconds_until_test == pytest.approx(18)
    now[0] += 18
    assert await breaker.admit() is not None  # the test call is out
    assert breaker.seconds_until_test == 1  # it can close the breaker any moment
