"""A request's budget hold: reserved before the call, and always settled or released after it.

Cancellation is the case that matters most: a client that hangs up mid-call
must not leave its reservation pinned until it expires.
"""
import asyncio
import logging
from datetime import datetime, timedelta, timezone

import anyio
import pytest

from app.auth.keys import Limits
from app.budget.estimate import UnpricedModel, attempt_bound_usd
from app.budget.hold import BoundSettings, BudgetHold, open_hold
from app.budget.ledger import BudgetExceeded, BudgetLedger, BudgetStoreUnavailable, budget_scopes, scopes_at, to_nanos
from app.gateway.models import InferRouteRequest
from app.routing.strategies import ProviderHealth

SETTINGS = BoundSettings(bytes_per_token=2.0, tokens_per_image=5000, assumed_output_tokens=16384)
SONNET = ProviderHealth(provider_id="anthropic", adapter=object(), base_url="",
                        default_model="claude-sonnet-5-5", model_patterns=("claude-*",))
FREE = ProviderHealth(provider_id="vllm", adapter=object(), base_url="", default_model="llama-3-8b",
                      model_patterns=("llama-*",), flat_price=True)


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


MINI = ProviderHealth(provider_id="openai", adapter=object(), base_url="", default_model="gpt-4o-mini",
                      model_patterns=("gpt-4o*",))
GPT_4O = ProviderHealth(provider_id="openai_big", adapter=object(), base_url="", default_model="gpt-4o",
                        model_patterns=("gpt-4o*",))


@pytest.mark.asyncio
async def test_an_unanswered_attempt_is_charged_its_own_bound_not_the_dearest_candidates(redis, ledger):
    request = chat(model="auto")
    hold = await hold_for(ledger, monthly_usd=5.0, request=request, providers=(MINI, GPT_4O))
    assert hold.bound.model == "gpt-4o"  # the reservation is priced at the dearer candidate

    await hold.settle_unanswered("openai", "gpt-4o-mini")

    charged = attempt_bound_usd(request, MINI, "gpt-4o-mini", bytes_per_token=SETTINGS.bytes_per_token,
                                tokens_per_image=SETTINGS.tokens_per_image,
                                assumed_output_tokens=SETTINGS.assumed_output_tokens)
    assert 0 < charged < hold.reserved_usd
    assert await tenant_month(redis) == (to_nanos(charged), 0)


@pytest.mark.asyncio
async def test_an_unanswered_attempt_that_cannot_be_priced_is_charged_the_whole_reservation(redis, ledger):
    hold = await hold_for(ledger, monthly_usd=5.0)
    await hold.settle_unanswered("anthropic", "claude-from-the-future")
    assert await tenant_month(redis) == (hold.reservation.amount_nanos, 0)


@pytest.mark.asyncio
async def test_an_uncapped_unanswered_attempt_adds_nothing_and_settles_the_hold(redis, ledger):
    hold = await hold_for(ledger)
    await hold.settle_unanswered("anthropic", "claude-sonnet-5-5")
    await hold.settle(0.5)  # already settled: no second charge
    assert await tenant_month(redis) == (0, 0)


@pytest.mark.asyncio
async def test_an_unanswered_attempt_after_retrieval_is_bounded_with_the_context_it_carried(redis, ledger):
    hold = await hold_for(ledger, monthly_usd=5.0)
    augmented = chat().model_copy(update={"messages": [InferRouteRequest.model_validate(
        {"model": "m", "messages": [{"role": "user", "content": "x" * 20_000}]}).messages[0]]})
    await hold.cover(augmented)

    await hold.settle_unanswered("anthropic", "claude-sonnet-5-5")

    charged = attempt_bound_usd(augmented, SONNET, "claude-sonnet-5-5", bytes_per_token=SETTINGS.bytes_per_token,
                                tokens_per_image=SETTINGS.tokens_per_image,
                                assumed_output_tokens=SETTINGS.assumed_output_tokens)
    assert await tenant_month(redis) == (to_nanos(min(charged, hold.reserved_usd)), 0)
    assert charged > attempt_bound_usd(chat(), SONNET, "claude-sonnet-5-5", bytes_per_token=SETTINGS.bytes_per_token,
                                       tokens_per_image=SETTINGS.tokens_per_image,
                                       assumed_output_tokens=SETTINGS.assumed_output_tokens)


# -- a call over midnight (MONEY-R1) ------------------------------------------


async def held_since(ledger, opened: datetime) -> BudgetHold:
    return await open_hold(ledger, tenant_id="t1", key_id="key_1", tenant_limits=Limits(monthly_usd=5.0),
                           key_limits=Limits(daily_usd=5.0), request=chat(), providers=[SONNET],
                           bound_settings=SETTINGS, now=opened)


async def spent_and_held(ledger, at: datetime) -> list[tuple[float, float]]:
    """The tenant's month and day, then the key's, in the periods `at` is in."""
    balances = await ledger.balances(budget_scopes("t1", "key_1", tenant_monthly_usd=None, tenant_daily_usd=None, now=at))
    return [(balance.spent_usd, balance.reserved_usd) for balance in balances]


@pytest.mark.asyncio
async def test_a_call_that_outlives_its_period_is_charged_where_it_ends_and_only_there(ledger):
    now = datetime.now(timezone.utc)
    opened = now - timedelta(days=40)  # its month and its day are both over
    hold = await held_since(ledger, opened)
    assert [held > 0 for _, held in await spent_and_held(ledger, opened)] == [True, False, False, True]  # the caps
    await hold.settle(0.002)
    assert await spent_and_held(ledger, opened) == [(0, 0)] * 4
    assert await spent_and_held(ledger, now) == [(0.002, 0)] * 4


@pytest.mark.asyncio
async def test_a_hold_charged_in_full_when_it_expired_is_taken_back_in_its_own_period(redis):
    now = datetime.now(timezone.utc)
    opened = now - timedelta(days=40)
    ledger = BudgetLedger(redis, reservation_ttl_s=0.05)
    hold = await held_since(ledger, opened)
    await asyncio.sleep(0.1)
    old = budget_scopes("t1", "key_1", tenant_monthly_usd=5.0, tenant_daily_usd=None, now=opened)
    assert max(await ledger.charge_expired(old)) > 0
    await hold.settle(0.002)
    assert await spent_and_held(ledger, opened) == [(0, 0)] * 4
    assert await spent_and_held(ledger, now) == [(0.002, 0)] * 4


def test_only_the_periods_that_are_over_change():
    def scopes(*at) -> list:
        return budget_scopes("t1", "key_1", tenant_monthly_usd=5.0, tenant_daily_usd=1.0, key_daily_usd=0.5,
                             now=datetime(*at, tzinfo=timezone.utc))

    held = scopes(2026, 12, 30, 23, 59)
    assert scopes_at(held, datetime(2026, 12, 30, 23, 59, 59, tzinfo=timezone.utc)) == held
    next_day = scopes_at(held, datetime(2026, 12, 31, tzinfo=timezone.utc))
    assert next_day == [held[0], scopes(2026, 12, 31)[1], held[2], scopes(2026, 12, 31)[3]]
    assert scopes_at(held, datetime(2027, 1, 1, 0, 1, tzinfo=timezone.utc)) == scopes(2027, 1, 1, 0, 1)
