"""A request's budget hold: reserved before the call, and always settled or released after it.

Cancellation is the case that matters most: a client that hangs up mid-call
must not leave its reservation pinned until it expires.
"""
import asyncio
import logging

import anyio
import fakeredis
import pytest

from app.auth.keys import Limits
from app.budget.estimate import UnpricedModel
from app.budget.hold import BoundSettings, BudgetHold, open_hold
from app.budget.ledger import BudgetExceeded, BudgetLedger, BudgetStoreUnavailable, budget_scopes, to_nanos
from app.gateway.models import InferRouteRequest
from app.routing.strategies import ProviderHealth

SETTINGS = BoundSettings(bytes_per_token=2.0, tokens_per_image=5000, assumed_output_tokens=16384)
SONNET = ProviderHealth(provider_id="anthropic", adapter=object(), base_url="",
                        default_model="claude-sonnet-5-5", model_patterns=("claude-*",))
FREE = ProviderHealth(provider_id="vllm", adapter=object(), base_url="", default_model="llama-3-8b",
                      model_patterns=("llama-*",), flat_price=True)


@pytest.fixture
def redis():
    return fakeredis.FakeAsyncRedis(decode_responses=True)


@pytest.fixture
def ledger(redis):
    return BudgetLedger(redis)


def chat(model="claude-sonnet-5-5", max_tokens=1000) -> InferRouteRequest:
    return InferRouteRequest.model_validate(
        {"model": model, "max_tokens": max_tokens, "messages": [{"role": "user", "content": "hi"}]})


async def hold_for(ledger, *, monthly_usd=None, request=None, providers=(SONNET,), key_limits=Limits()):
    return await open_hold(ledger, tenant_id="t1", key_id="key_1", tenant_limits=Limits(monthly_usd=monthly_usd),
                           key_limits=key_limits, request=request or chat(), providers=list(providers),
                           bound_settings=SETTINGS)


class NetworkDelay:
    """fakeredis answers without suspending; a real Redis suspends on its socket.

    The delay gives a cancellation the chance to land on the release itself,
    as it would in production.
    """

    def __init__(self, redis, delay_s: float = 0.01):
        self._redis, self._delay_s = redis, delay_s

    def register_script(self, source):
        script = self._redis.register_script(source)

        async def call(keys, args):
            await asyncio.sleep(self._delay_s)
            return await script(keys=keys, args=args)
        return call


async def tenant_month(redis) -> tuple[int, int]:
    scope = budget_scopes("t1", None, tenant_monthly_usd=None, tenant_daily_usd=None)[0]
    spent, reserved = await redis.hmget(scope.ledger_key, ["spent", "reserved"])
    return int(spent or 0), int(reserved or 0)


@pytest.mark.asyncio
async def test_a_capped_request_reserves_its_bound(redis, ledger):
    hold = await hold_for(ledger, monthly_usd=5.0)
    assert hold.capped and hold.bound.model == "claude-sonnet-5-5"
    assert await tenant_month(redis) == (0, hold.reservation.amount_nanos)


@pytest.mark.asyncio
async def test_settle_charges_the_true_cost_and_gives_back_the_rest(redis, ledger):
    async with await hold_for(ledger, monthly_usd=5.0) as hold:
        await hold.settle(0.0123)
    assert await tenant_month(redis) == (to_nanos(0.0123), 0)


@pytest.mark.asyncio
async def test_an_error_inside_the_block_releases_the_reservation(redis, ledger):
    with pytest.raises(RuntimeError):
        async with await hold_for(ledger, monthly_usd=5.0):
            raise RuntimeError("provider blew up")
    assert await tenant_month(redis) == (0, 0)


@pytest.mark.asyncio
async def test_a_request_cancelled_by_a_cancel_scope_still_releases(redis):
    # anyio cancellation is level-triggered: every await inside the cancelled
    # scope is cancelled again, the release's included, unless it is shielded.
    hold = await hold_for(BudgetLedger(NetworkDelay(redis)), monthly_usd=5.0)
    with anyio.move_on_after(0.05):
        async with hold:
            await anyio.sleep(10)
    assert await tenant_month(redis) == (0, 0)


@pytest.mark.asyncio
async def test_a_cancelled_task_still_releases(redis):
    hold = await hold_for(BudgetLedger(NetworkDelay(redis)), monthly_usd=5.0)

    async def call():
        async with hold:
            await asyncio.sleep(10)

    task = asyncio.create_task(call())
    await asyncio.sleep(0.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert await tenant_month(redis) == (0, 0)


@pytest.mark.asyncio
async def test_an_unknown_cost_is_charged_as_the_reservation(redis, ledger, caplog):
    async with await hold_for(ledger, monthly_usd=5.0) as hold:
        await hold.settle(None)
    assert await tenant_month(redis) == (hold.reservation.amount_nanos, 0)
    assert "Unknown cost" in caplog.text


@pytest.mark.asyncio
async def test_an_uncapped_unknown_cost_adds_nothing(redis, ledger):
    async with await hold_for(ledger) as hold:
        await hold.settle(None)
    assert not hold.capped
    assert await tenant_month(redis) == (0, 0)


@pytest.mark.asyncio
async def test_an_uncapped_tenants_spend_is_still_counted(redis, ledger):
    async with await hold_for(ledger) as hold:
        await hold.settle(0.25)
    assert await tenant_month(redis) == (to_nanos(0.25), 0)


@pytest.mark.asyncio
async def test_settling_twice_charges_once(redis, ledger):
    hold = await hold_for(ledger, monthly_usd=5.0)
    await hold.settle(0.10)
    await hold.settle(0.10)
    await hold.release()
    assert await tenant_month(redis) == (to_nanos(0.10), 0)


@pytest.mark.asyncio
async def test_over_the_cap_is_budget_exceeded(ledger):
    with pytest.raises(BudgetExceeded):
        await hold_for(ledger, monthly_usd=0.001, request=chat(max_tokens=100_000))


@pytest.mark.asyncio
async def test_a_key_cap_is_enforced_too(ledger):
    with pytest.raises(BudgetExceeded) as refused:
        await hold_for(ledger, key_limits=Limits(daily_usd=0.001), request=chat(max_tokens=100_000))
    assert refused.value.scope.level == "key"


@pytest.mark.asyncio
async def test_a_free_model_needs_no_reservation_even_at_the_cap(redis, ledger):
    hold = await hold_for(ledger, monthly_usd=0.001, request=chat("llama-3-8b"), providers=(FREE,))
    assert hold.reservation is None and hold.bound.usd == 0.0


@pytest.mark.asyncio
async def test_a_model_nobody_serves_reserves_nothing(ledger):
    hold = await hold_for(ledger, monthly_usd=5.0, request=chat("mistral-large"))
    assert hold.reservation is None and hold.bound is None


@pytest.mark.asyncio
async def test_a_capped_tenant_cannot_use_an_unpriced_model(ledger):
    unpriced = ProviderHealth(provider_id="openai", adapter=object(), base_url="", default_model="gpt-9",
                              model_patterns=("gpt-*",))
    with pytest.raises(UnpricedModel):
        await hold_for(ledger, monthly_usd=5.0, request=chat("gpt-9"), providers=(unpriced,))


class DownRedis:
    def register_script(self, _source):
        async def script(keys, args):
            raise ConnectionError("connection refused")
        return script


@pytest.mark.asyncio
async def test_a_capped_tenant_fails_closed_when_the_store_is_down(caplog):
    with pytest.raises(BudgetStoreUnavailable):
        await hold_for(BudgetLedger(DownRedis()), monthly_usd=5.0)
    assert "failing closed, 503" in caplog.text


@pytest.mark.asyncio
async def test_an_uncapped_tenant_fails_open_and_the_log_says_so(caplog):
    caplog.set_level(logging.WARNING, logger="inferroute")
    async with await hold_for(BudgetLedger(DownRedis())) as hold:
        await hold.settle(0.25)  # does not raise: the reply is already paid for
    assert "failing open" in caplog.text


@pytest.mark.asyncio
async def test_without_a_ledger_the_hold_does_nothing():
    hold = await hold_for(None, monthly_usd=5.0)
    async with hold:
        await hold.settle(1.0)
    assert not hold.capped and hold.reservation is None
    assert not BudgetHold.inactive().capped
