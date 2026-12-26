"""The edges of a budget hold that the main suite left open: found by mutation testing (Q-03, ci/mutate.py).

Each test pins a rule a planted bug broke while every other test passed: a top-up that must not happen,
a second settle that must not charge twice, the embeddings hold's own refusals.
"""
import pytest

from app.auth.keys import Limits
from app.budget.estimate import UnpricedModel
from app.budget.hold import BudgetHold, open_spend_hold
from app.budget.ledger import BudgetLedger, budget_scopes, to_nanos
from tests.budget.test_hold import SETTINGS, SONNET, chat, hold_for, tenant_month


@pytest.fixture
def ledger(redis):
    return BudgetLedger(redis)


class CountingLedger(BudgetLedger):
    """A real ledger that counts its reserves and settles."""

    def __init__(self, redis):
        super().__init__(redis)
        self.reserves: list[float] = []
        self.settles: list[float] = []

    async def reserve(self, scopes, amount_usd):
        self.reserves.append(amount_usd)
        return await super().reserve(scopes, amount_usd)

    async def settle(self, scopes, reservation, actual_usd):
        self.settles.append(actual_usd)
        return await super().settle(scopes, reservation, actual_usd)


@pytest.mark.asyncio
async def test_cover_tops_up_nothing_when_the_request_did_not_grow(redis):
    ledger = CountingLedger(redis)
    hold = await hold_for(ledger, monthly_usd=5.0)
    reserved = hold.reserved_usd
    await hold.cover(chat())  # the same request: its bound is exactly what is held
    assert ledger.reserves == [reserved] and hold.reserved_usd == reserved


@pytest.mark.asyncio
async def test_cover_tops_up_exactly_the_difference_when_the_request_grew(redis):
    ledger = CountingLedger(redis)
    hold = await hold_for(ledger, monthly_usd=5.0)
    first = hold.reserved_usd
    await hold.cover(chat(max_tokens=3000))
    assert len(ledger.reserves) == 2
    assert ledger.reserves[1] == pytest.approx(hold.bound.usd - first)
    assert hold.reserved_usd == pytest.approx(hold.bound.usd)
    await hold.settle(0.001)
    assert await tenant_month(redis) == (to_nanos(0.001), 0)  # the top-up is given back too


@pytest.mark.asyncio
async def test_cover_holds_nothing_for_a_model_nobody_serves(redis):
    ledger = CountingLedger(redis)
    hold = await hold_for(ledger, monthly_usd=5.0)
    await hold.cover(chat(model="mistral-large-2"))
    assert len(ledger.reserves) == 1


@pytest.mark.asyncio
async def test_cover_on_an_uncapped_or_settled_hold_does_nothing(redis):
    ledger = CountingLedger(redis)
    uncapped = await hold_for(ledger)
    await uncapped.cover(chat(max_tokens=3000))
    capped = await hold_for(ledger, monthly_usd=5.0)
    await capped.settle(0.001)
    await capped.cover(chat(max_tokens=3000))
    assert len(ledger.reserves) == 1  # the capped hold's own reservation only


@pytest.mark.asyncio
async def test_release_twice_gives_back_once(redis):
    ledger = CountingLedger(redis)
    hold = await hold_for(ledger, monthly_usd=5.0)
    await hold.release()
    await hold.release()
    await hold.settle(1.0)  # after a release, a settle charges nothing
    assert ledger.settles == [0.0]
    assert await tenant_month(redis) == (0, 0)


@pytest.mark.asyncio
async def test_settle_estimate_charges_a_capped_tenant_its_reservation_and_an_uncapped_one_the_estimate(redis,
                                                                                                         ledger):
    capped = await hold_for(ledger, monthly_usd=5.0)
    await capped.settle_estimate(0.0001)
    assert await tenant_month(redis) == (capped.reservation.amount_nanos, 0)

    uncapped_ledger = CountingLedger(redis)
    uncapped = await hold_for(uncapped_ledger)
    await uncapped.settle_estimate(0.0001)
    assert uncapped_ledger.settles == [0.0001]


@pytest.mark.asyncio
async def test_an_unanswered_attempt_at_a_provider_the_hold_does_not_know_is_charged_the_whole_reservation(redis,
                                                                                                         ledger):
    hold = await hold_for(ledger, monthly_usd=5.0)
    await hold.settle_unanswered("a-provider-never-registered", "claude-sonnet-5-5")
    assert await tenant_month(redis) == (hold.reservation.amount_nanos, 0)


@pytest.mark.asyncio
async def test_an_unanswered_attempt_is_charged_its_own_bound(redis, ledger):
    hold = await hold_for(ledger, monthly_usd=5.0, request=chat(max_tokens=1000))
    await hold.settle_unanswered("anthropic", "claude-sonnet-5-5")
    spent, reserved = await tenant_month(redis)
    assert reserved == 0 and 0 < spent <= hold.reservation.amount_nanos


@pytest.mark.asyncio
async def test_a_hold_without_its_request_charges_an_unanswered_attempt_the_reservation(redis, ledger):
    scopes = budget_scopes("t1", None, tenant_monthly_usd=5.0, tenant_daily_usd=None)
    reservation = await ledger.reserve(scopes, 0.5)
    hold = BudgetHold(ledger, scopes, reservation, "t1", providers=[SONNET], bound_settings=SETTINGS)
    await hold.settle_unanswered("anthropic", "claude-sonnet-5-5")
    assert await tenant_month(redis) == (reservation.amount_nanos, 0)


# --- the embeddings hold -------------------------------------------------------------------------

async def spend_hold(ledger, *, monthly_usd=None, bound_usd=0.01, key_monthly_usd=None):
    return await open_spend_hold(ledger, tenant_id="t1", key_id="key_1", tenant_limits=Limits(monthly_usd=monthly_usd),
                                 key_limits=Limits(monthly_usd=key_monthly_usd), model="text-embedding-3-small",
                                 bound_usd=bound_usd)


@pytest.mark.asyncio
async def test_a_spend_hold_without_a_ledger_is_inactive():
    hold = await spend_hold(None, monthly_usd=5.0)
    assert not hold.capped and hold._ledger is None


@pytest.mark.asyncio
async def test_a_spend_hold_reserves_its_bound_for_a_capped_tenant_or_key(redis, ledger):
    hold = await spend_hold(ledger, monthly_usd=5.0, bound_usd=0.25)
    assert hold.capped and hold.reserved_usd == pytest.approx(0.25)
    assert await tenant_month(redis) == (0, to_nanos(0.25))
    key_capped = await spend_hold(ledger, key_monthly_usd=1.0, bound_usd=0.25)
    assert key_capped.capped


@pytest.mark.asyncio
async def test_an_uncapped_spend_hold_reserves_nothing_even_for_an_unpriced_model(redis, ledger):
    hold = await spend_hold(ledger, bound_usd=None)
    assert not hold.capped and await tenant_month(redis) == (0, 0)


@pytest.mark.asyncio
async def test_a_capped_spend_hold_refuses_an_unpriced_model(redis, ledger):
    with pytest.raises(UnpricedModel):
        await spend_hold(ledger, monthly_usd=5.0, bound_usd=None)


@pytest.mark.asyncio
@pytest.mark.parametrize("bound", [0.0, -1.0])
async def test_a_free_call_holds_nothing_even_for_a_capped_tenant(redis, ledger, bound):
    hold = await spend_hold(ledger, monthly_usd=5.0, bound_usd=bound)
    assert not hold.capped and await tenant_month(redis) == (0, 0)


@pytest.mark.asyncio
async def test_a_spend_hold_bound_of_a_tiny_positive_amount_is_still_reserved(redis, ledger):
    hold = await spend_hold(ledger, monthly_usd=5.0, bound_usd=0.5)
    assert hold.capped and await tenant_month(redis) == (0, to_nanos(0.5))


@pytest.mark.asyncio
async def test_an_unanswered_attempt_on_a_cheaper_model_is_charged_that_models_bound_not_the_reservation(redis,
                                                                                                   ledger):
    # Held at Sonnet's bound; the attempt that got no answer was Haiku's, on the same provider.
    hold = await hold_for(ledger, monthly_usd=5.0, request=chat(max_tokens=1000))
    await hold.settle_unanswered("anthropic", "claude-haiku-5-5")
    spent, reserved = await tenant_month(redis)
    assert reserved == 0 and 0 < spent < hold.reservation.amount_nanos
