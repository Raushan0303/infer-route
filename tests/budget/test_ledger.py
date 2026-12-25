"""The budget ledger's Lua scripts, run for real (fakeredis with Lua).

What must hold: a reservation is all-or-nothing across every cap, two
requests racing for the last dollars cannot both get in, a reservation that
outlives its TTL is charged in full (its call may still be spending), and a
late settle swaps that charge for the true cost exactly once.
"""
import asyncio
from datetime import datetime, timezone

import fakeredis
import pytest

from app.budget.ledger import (
    BudgetExceeded,
    BudgetLedger,
    BudgetStoreUnavailable,
    budget_scopes,
    to_nanos,
    to_usd,
)

NOW = datetime(2026, 12, 25, 12, 0, tzinfo=timezone.utc)


@pytest.fixture
def redis():
    return fakeredis.FakeAsyncRedis(decode_responses=True)


@pytest.fixture
def ledger(redis):
    return BudgetLedger(redis)


def scopes(*, monthly=None, daily=None, key_id=None, key_monthly=None, key_daily=None, tenant="t1"):
    return budget_scopes(tenant, key_id, tenant_monthly_usd=monthly, tenant_daily_usd=daily,
                         key_monthly_usd=key_monthly, key_daily_usd=key_daily, now=NOW)


async def held(redis, scope) -> tuple[int, int]:
    """(spent, reserved) in nano-dollars."""
    spent, reserved = await redis.hmget(scope.ledger_key, ["spent", "reserved"])
    return int(spent or 0), int(reserved or 0)


@pytest.mark.asyncio
async def test_reserve_holds_the_bound_and_settle_charges_the_true_cost(redis, ledger):
    month, day = scopes(monthly=5.0)
    reservation = await ledger.reserve([month, day], 0.50)
    assert await held(redis, month) == (0, to_nanos(0.50))
    assert await held(redis, day) == (0, 0)  # uncapped: nothing to hold against

    await ledger.settle([month, day], reservation, 0.20)
    assert await held(redis, month) == (to_nanos(0.20), 0)
    assert await held(redis, day) == (to_nanos(0.20), 0)  # counted, so a cap set later starts from it


@pytest.mark.asyncio
async def test_a_bound_that_does_not_fit_is_refused_with_the_numbers(ledger):
    month, day = scopes(monthly=1.0)
    first = await ledger.reserve([month, day], 0.80)
    await ledger.settle([month, day], first, 0.80)
    with pytest.raises(BudgetExceeded) as refused:
        await ledger.reserve([month, day], 0.30)
    e = refused.value
    assert (e.scope.level, e.scope.period, e.scope.cap_usd) == ("tenant", "month", 1.0)
    assert (e.spent_usd, e.reserved_usd, e.requested_usd) == (0.80, 0.0, 0.30)
    assert str(e) == "tenant monthly budget exceeded"


@pytest.mark.asyncio
async def test_two_requests_racing_for_the_last_dollars_cannot_both_get_in(redis, ledger):
    month, day = scopes(monthly=1.0)
    spent = await ledger.reserve([month, day], 0.60)
    await ledger.settle([month, day], spent, 0.60)

    results = await asyncio.gather(*(ledger.reserve([month, day], 0.30) for _ in range(2)),
                                   return_exceptions=True)
    assert sum(not isinstance(r, Exception) for r in results) == 1
    assert sum(isinstance(r, BudgetExceeded) for r in results) == 1
    assert await held(redis, month) == (to_nanos(0.60), to_nanos(0.30))


@pytest.mark.asyncio
async def test_many_concurrent_reservations_never_overspend(redis, ledger):
    month, day = scopes(monthly=1.0)
    results = await asyncio.gather(*(ledger.reserve([month, day], 0.30) for _ in range(10)),
                                   return_exceptions=True)
    granted = [r for r in results if not isinstance(r, Exception)]
    assert len(granted) == 3  # 3 x 0.30 fits in 1.00, a fourth would not
    assert all(isinstance(r, BudgetExceeded) for r in results if isinstance(r, Exception))
    assert await held(redis, month) == (0, to_nanos(0.90))


@pytest.mark.asyncio
async def test_a_reservation_holds_in_every_cap_or_in_none(redis, ledger):
    every = scopes(monthly=10.0, key_id="key_a", key_daily=0.10)
    tenant_month = every[0]
    with pytest.raises(BudgetExceeded) as refused:
        await ledger.reserve(every, 0.20)
    assert (refused.value.scope.level, refused.value.scope.period) == ("key", "day")
    assert await held(redis, tenant_month) == (0, 0)  # the tenant's month was not touched


@pytest.mark.asyncio
async def test_an_abandoned_reservation_is_charged_in_full_after_its_ttl(redis):
    # Changed on purpose: an expired reservation used to be given back, which
    # let a call that outlived it (or whose settle was lost) spend past the cap.
    ledger = BudgetLedger(redis, reservation_ttl_s=0.05)
    month, day = scopes(monthly=1.0)
    await ledger.reserve([month, day], 0.90)  # its holder "dies": never settles
    await asyncio.sleep(0.1)
    with pytest.raises(BudgetExceeded):
        await ledger.reserve([month, day], 0.50)  # the expired 0.90 now counts as spent
    assert await held(redis, month) == (to_nanos(0.90), 0)
    await ledger.reserve([month, day], 0.10)
    assert await held(redis, month) == (to_nanos(0.90), to_nanos(0.10))


@pytest.mark.asyncio
async def test_a_call_that_outlives_its_reservation_cannot_let_another_past_the_cap(redis):
    ledger = BudgetLedger(redis, reservation_ttl_s=0.05)
    month, day = scopes(monthly=0.03)
    long_stream = await ledger.reserve([month, day], 0.02)
    await asyncio.sleep(0.1)  # still streaming when its reservation expires
    with pytest.raises(BudgetExceeded):
        await ledger.reserve([month, day], 0.02)  # 0.02 presumed spent + 0.02 > 0.03
    await ledger.settle([month, day], long_stream, 0.019)  # it finally ends
    assert await held(redis, month) == (to_nanos(0.019), 0)


@pytest.mark.asyncio
async def test_a_settle_only_corrects_the_scopes_its_reservation_was_held_in(redis):
    ledger = BudgetLedger(redis, reservation_ttl_s=0.05)
    capped_month, uncounted_day = scopes(monthly=1.0)  # the day has no cap: nothing is held there
    call = await ledger.reserve([capped_month, uncounted_day], 0.40)
    await asyncio.sleep(0.1)
    await ledger.reserve([capped_month, uncounted_day], 0.10)  # charges the expired 0.40
    await ledger.settle([capped_month, uncounted_day], call, 0.25)
    assert await held(redis, capped_month) == (to_nanos(0.25), to_nanos(0.10))
    assert await held(redis, uncounted_day) == (to_nanos(0.25), 0)


@pytest.mark.asyncio
async def test_settling_a_purged_reservation_does_not_give_it_back_twice(redis):
    ledger = BudgetLedger(redis, reservation_ttl_s=0.05)
    month, day = scopes(monthly=1.0)
    slow = await ledger.reserve([month, day], 0.40)
    await asyncio.sleep(0.1)
    fresh = await ledger.reserve([month, day], 0.30)  # purges `slow`
    await ledger.settle([month, day], slow, 0.10)  # the slow call finally settles
    assert await held(redis, month) == (to_nanos(0.10), to_nanos(0.30))
    await ledger.settle([month, day], fresh, 0.30)
    assert await held(redis, month) == (to_nanos(0.40), 0)


@pytest.mark.asyncio
async def test_ledgers_expire_a_week_after_their_period(redis, ledger):
    month, day = scopes(monthly=5.0, daily=1.0)
    reservation = await ledger.reserve([month, day], 0.10)
    # Month ends 2027-01-01, 6.5 days after NOW; the day ends 12 hours after it.
    assert month.ttl_s == int(6.5 * 86_400) + 7 * 86_400
    assert day.ttl_s == 12 * 3600 + 7 * 86_400
    for scope in (month, day):
        for key in (scope.ledger_key, scope.pending_key):
            assert scope.ttl_s - 5 <= await redis.ttl(key) <= scope.ttl_s
    await ledger.settle([month, day], reservation, 0.05)
    assert month.ttl_s - 5 <= await redis.ttl(month.ledger_key) <= month.ttl_s


def test_every_key_of_a_request_shares_one_cluster_slot():
    every = scopes(monthly=1.0, daily=1.0, key_id="key_a", key_monthly=1.0, key_daily=1.0, tenant="tid9")
    assert len(every) == 4
    for scope in every:
        assert scope.ledger_key.startswith("budget:{tid9}:")
        assert scope.pending_key == scope.ledger_key + ":pending"
    assert {(s.level, s.period) for s in every} == {("tenant", "month"), ("tenant", "day"),
                                                    ("key", "month"), ("key", "day")}
    assert every[0].ledger_key.endswith(":tenant:month:202612")
    assert every[3].ledger_key.endswith(":key:key_a:day:20261225")
    assert every[0].resets_at == int(datetime(2027, 1, 1, tzinfo=timezone.utc).timestamp())


class BrokenRedis:
    """Every script call fails, or hangs past the ledger's timeout."""

    def __init__(self, hang: bool = False):
        self.calls = 0
        self.hang = hang

    def register_script(self, _source):
        async def script(keys, args):
            self.calls += 1
            if self.hang:
                await asyncio.sleep(10)
            raise ConnectionError("connection refused")
        return script

    def pipeline(self):
        raise ConnectionError("connection refused")


@pytest.mark.asyncio
async def test_uncapped_scopes_reserve_without_touching_redis():
    redis = BrokenRedis()
    reservation = await BudgetLedger(redis).reserve(scopes(), 0.50)
    assert reservation.scopes == () and redis.calls == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("hang", [False, True])
async def test_store_failures_and_timeouts_are_budget_store_unavailable(hang):
    ledger = BudgetLedger(BrokenRedis(hang=hang), timeout_s=0.05)
    with pytest.raises(BudgetStoreUnavailable):
        await ledger.reserve(scopes(monthly=1.0), 0.10)
    with pytest.raises(BudgetStoreUnavailable):
        await ledger.settle(scopes(monthly=1.0), None, 0.10)
    with pytest.raises(BudgetStoreUnavailable):
        await ledger.balances(scopes(monthly=1.0))


@pytest.mark.asyncio
async def test_balances_report_spent_held_and_left(ledger):
    month, day = scopes(monthly=2.0)
    done = await ledger.reserve([month, day], 0.50)
    await ledger.settle([month, day], done, 0.25)
    await ledger.reserve([month, day], 0.40)  # in flight
    month_balance, day_balance = await ledger.balances([month, day])
    assert (month_balance.spent_usd, month_balance.reserved_usd, month_balance.remaining_usd) == (0.25, 0.40, 1.35)
    assert (day_balance.spent_usd, day_balance.remaining_usd) == (0.25, None)  # uncapped


def test_amounts_are_whole_nano_dollars_and_bounds_round_up():
    assert to_nanos(0.0000035) == 3500  # one short Haiku call, exactly
    assert to_nanos(1e-10) == 0 and to_nanos(1e-10, round_up=True) == 1
    assert to_nanos(-1.0) == 0
    assert to_usd(1_500_000_000) == 1.5
