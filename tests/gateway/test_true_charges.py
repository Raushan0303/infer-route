"""Package 8 at the gateway: unpriced models are refused or flagged, and a call must fit its token quota.

meshloop ends a run on a 400 and retries a 429, so each refusal here uses the
status that says whether asking again can help.
"""
import time

import pytest

from app.auth.keys import Limits
from app.core.config import settings
from app.gateway.models import InferRouteUsage
from app.gateway.routes import COST_STATUS_HEADER
from app.gateway.tenancy import tenant_id_for_name
from tests.gateway.app_harness import FakeAdapter, reply
from tests.gateway.test_budget_routes import capped_tenant

UNPRICED = "gpt-9-preview"  # served by the gpt-* catalog, absent from the price table


def unpriced_provider(harness) -> FakeAdapter:
    adapter = FakeAdapter(reply(model=UNPRICED, provider="openai"))
    harness.providers(openai=(UNPRICED, ("gpt-*",), adapter))
    return adapter


async def uncapped_tenant(harness) -> str:
    harness.keys_mode()
    harness.budgets()
    return await harness.issue("acme")


@pytest.mark.asyncio
async def test_an_uncapped_tenant_is_served_an_unpriced_model_flagged_as_of_unknown_cost(harness):
    unpriced_provider(harness)
    r = await harness.chat(await uncapped_tenant(harness), model=UNPRICED)
    assert r.status_code == 200, r.text
    assert r.headers[COST_STATUS_HEADER] == "unknown"
    assert r.json()["cost_usd"] is None and r.json()["x_routing"]["cost_status"] == "unknown"
    assert (harness.usage_rows[0]["cost_usd"], harness.usage_rows[0]["cost_status"]) == (None, "unknown")


@pytest.mark.asyncio
async def test_an_unpriced_stream_says_so_before_its_first_byte(harness):
    unpriced_provider(harness)
    r = await harness.chat(await uncapped_tenant(harness), model=UNPRICED, stream=True,
                           stream_options={"include_usage": True})
    assert r.status_code == 200, r.text
    assert r.headers[COST_STATUS_HEADER] == "unknown"
    assert harness.usage_rows[0]["cost_status"] == "unknown"


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_a_priced_reply_carries_no_unknown_cost_flag(harness, stream):
    harness.sonnet()
    r = await harness.chat(await uncapped_tenant(harness), stream=stream)
    assert r.status_code == 200, r.text
    assert COST_STATUS_HEADER not in r.headers


@pytest.mark.asyncio
async def test_a_capped_tenant_is_refused_an_unpriced_stream_before_any_provider_call(harness):
    adapter = unpriced_provider(harness)
    r = await harness.chat(await capped_tenant(harness, monthly_usd=5.0), model=UNPRICED, stream=True)
    assert (r.status_code, r.json()["error"]["code"]) == (400, "model_price_unknown")
    assert not adapter.requests


@pytest.mark.asyncio
async def test_a_call_larger_than_the_whole_token_quota_is_a_400_not_a_429(harness):
    # Without max_tokens the bound holds 16,384 output tokens, more than this
    # plan's whole day: no reset makes room, so a 429 would only have meshloop
    # wait and ask again.
    adapter = harness.sonnet(reply(usage=InferRouteUsage(input_tokens=10, output_tokens=10)))
    harness.keys_mode()
    enforcer = harness.quotas()
    await harness.keys.set_tenant_limits("acme", Limits(daily_tokens=1000))
    key = await harness.issue("acme")
    r = await harness.chat(key)
    assert r.status_code == 400, r.text
    error = r.json()["error"]
    assert error["code"] == "request_exceeds_quota" and error["requested_tokens"] > 1000
    assert "max_tokens" in error["message"] and "fallback" not in error["message"]  # here a lower one helps
    assert "retry-after" not in r.headers
    assert not adapter.requests
    assert await enforcer.used(tenant_id_for_name("acme")) == (0, 0)
    assert (await harness.chat(key, max_tokens=100)).status_code == 200  # a smaller bound fits


@pytest.mark.asyncio
async def test_a_call_that_does_not_fit_what_is_left_today_is_a_429_until_midnight(harness):
    harness.sonnet(reply(usage=InferRouteUsage(input_tokens=10, output_tokens=850)))
    harness.keys_mode()
    harness.quotas()
    await harness.keys.set_tenant_limits("acme", Limits(daily_tokens=1500))
    key = await harness.issue("acme")
    assert (await harness.chat(key, max_tokens=900)).status_code == 200  # 860 used, 640 left
    r = await harness.chat(key, max_tokens=900)  # its bound (900 output and more) does not fit 640
    assert (r.status_code, r.json()["error"]["code"]) == (429, "quota_exceeded")
    assert int(r.headers["retry-after"]) >= 1


@pytest.mark.asyncio
async def test_a_429_caused_only_by_calls_in_flight_asks_again_in_seconds_not_at_midnight(harness):
    # Another call of this tenant holds 900 of its 1,000 tokens while in flight.
    # Holds settle to what was used within seconds, so the room is back long
    # before midnight; meshloop (and any client) waits what Retry-After says.
    harness.sonnet(reply(usage=InferRouteUsage(input_tokens=10, output_tokens=10)))
    harness.keys_mode()
    enforcer = harness.quotas()
    await harness.keys.set_tenant_limits("acme", Limits(daily_tokens=1000))
    key = await harness.issue("acme")
    _, in_flight = await enforcer.reserve(tenant_id_for_name("acme"), 900, daily_limit=1000)
    r = await harness.chat(key, max_tokens=200)
    assert (r.status_code, r.json()["error"]["code"]) == (429, "quota_exceeded")
    assert r.json()["error"]["held_by_calls_in_flight"] is True
    assert 1 <= int(r.headers["retry-after"]) <= 60
    await in_flight.settle(50)
    assert (await harness.chat(key, max_tokens=200)).status_code == 200


@pytest.mark.asyncio
async def test_a_429_body_says_when_to_ask_again_as_the_header_does(harness):
    # reset_at is when the window resets (midnight here, while calls in flight
    # hold the room); retry_at is the Retry-After as a timestamp (RC1-2). A
    # client reading reset_at alone was told to wait hours for seconds' room.
    harness.sonnet(reply())
    harness.keys_mode()
    enforcer = harness.quotas()
    await harness.keys.set_tenant_limits("acme", Limits(daily_tokens=1000))
    key = await harness.issue("acme")
    await enforcer.reserve(tenant_id_for_name("acme"), 900, daily_limit=1000)
    before = int(time.time())
    r = await harness.chat(key, max_tokens=200)
    error = r.json()["error"]
    assert error["held_by_calls_in_flight"] is True
    assert before + int(r.headers["retry-after"]) <= error["retry_at"] <= int(time.time()) + int(
        r.headers["retry-after"])
    assert error["retry_at"] < error["reset_at"] or time.gmtime().tm_hour == 23 and time.gmtime().tm_min == 59


class FallbackAdapter(FakeAdapter):
    """An adapter whose model a server-side refusal fallback may answer too (as AnthropicAdapter's can)."""

    def server_fallback_models(self, requested: str) -> tuple[str, ...]:
        return ("claude-opus-4-8",)


@pytest.mark.asyncio
async def test_a_call_a_refusal_fallback_may_answer_holds_both_attempts_against_the_quota(harness):
    # One attempt (about 1,500 tokens) fits a 2,500-token day; the declined
    # attempt and its fallback together cannot, since the quota settles to
    # their sum. Without fallbacks the same call is served.
    harness.providers(anthropic=("claude-sonnet-5-5", ("claude-*",), FallbackAdapter(reply())))
    harness.keys_mode()
    harness.quotas()
    await harness.keys.set_tenant_limits("acme", Limits(daily_tokens=2500))
    key = await harness.issue("acme")
    r = await harness.chat(key, max_tokens=1000)
    assert (r.status_code, r.json()["error"]["code"]) == (400, "request_exceeds_quota")
    assert r.json()["error"]["requested_tokens"] > 2000
    # The input and the output cap both count twice: the message names the
    # fallback, and each thing that helps (RC2-1, SKM-1). Here the output cap
    # is most of the bound, so a lower max_tokens is what fits.
    message = r.json()["error"]["message"]
    assert "refusal fallback" in message and "INFERROUTE_ANTHROPIC_REFUSAL_FALLBACKS" in message
    assert "a lower max_tokens" in message
    await harness.keys.set_tenant_limits("beta", Limits(daily_tokens=2500))  # a day of its own
    assert (await harness.chat(await harness.issue("beta"), max_tokens=500)).status_code == 200
    harness.sonnet(reply())
    assert (await harness.chat(key, max_tokens=1000)).status_code == 200


@pytest.mark.asyncio
async def test_a_call_with_no_max_tokens_is_told_a_lower_one_helps_when_a_fallback_doubles_its_bound(harness):
    # No max_tokens: each attempt counts the adapter's default output cap, so
    # a short prompt's bound is almost all output, and setting max_tokens is
    # the fix the 400 must name (SKM-1).
    harness.providers(anthropic=("claude-sonnet-5-5", ("claude-*",), FallbackAdapter(reply())))
    harness.keys_mode()
    harness.quotas()
    await harness.keys.set_tenant_limits("acme", Limits(daily_tokens=20_000))
    key = await harness.issue("acme")
    r = await harness.chat(key)
    assert (r.status_code, r.json()["error"]["code"]) == (400, "request_exceeds_quota")
    message = r.json()["error"]["message"]
    assert "a lower max_tokens" in message and "provider's default" in message
    assert (await harness.chat(key, max_tokens=1000)).status_code == 200


@pytest.mark.asyncio
async def test_a_long_context_call_to_a_1m_window_model_without_a_refusal_fallback_fits_the_shipped_daily_quota(
        harness):
    # A 990 KB prompt, no max_tokens, at the default 1,000,000 tokens a day: its
    # bound is the model's window (input and output together), so it fits a day
    # nothing else has used (SK8-2). It was a 400 request_exceeds_quota.
    # claude-haiku-5-5 has a 1M window and no refusal fallback in production
    # (checked here). A model with one (claude-sonnet-5-5, say) counts a second
    # attempt, and the same call is a 400 at this quota (the test above).
    from app.adapters.anthropic import AnthropicAdapter
    from app.routing.model_catalog import context_window
    production = AnthropicAdapter(base_url="https://api.anthropic.com/v1", api_key="test", model="claude-haiku-5-5")
    assert production.server_fallback_models("claude-haiku-5-5") == ()
    assert context_window("claude-haiku-5-5") == 1_000_000
    adapter = FakeAdapter(reply(model="claude-haiku-5-5", usage=InferRouteUsage(input_tokens=250_000,
                                                                                output_tokens=500)))
    harness.providers(anthropic=("claude-haiku-5-5", ("claude-*",), adapter))
    harness.keys_mode()
    enforcer = harness.quotas()
    key = await harness.issue("acme")
    assert settings.quota_daily_token_limit == 1_000_000
    r = await harness.chat(key, model="claude-haiku-5-5", messages=[{"role": "user", "content": "a" * 990_000}])
    assert r.status_code == 200, r.text
    assert len(adapter.requests) == 1
    assert await enforcer.used(tenant_id_for_name("acme")) == (250_500, 250_500)
