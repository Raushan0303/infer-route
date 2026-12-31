"""The ledger's rules a planted bug broke while every other test passed (Q-03, ci/mutate.py).

On fakeredis and on a real Redis (the `redis` fixture): periods that start and end where the calendar
says, the lifetimes of a hold and of the tenant's epoch record, a rebuild that gives each scope its own
spend from usage_log, a settle that must not mark a lost scope as whole, and the reads of an empty ledger.
"""
import asyncio
from datetime import datetime, timezone

import pytest

from app.budget.ledger import (
    Balance,
    BudgetExceeded,
    BudgetLedger,
    BudgetStoreUnavailable,
    budget_scopes,
    to_nanos,
    to_usd,
)

DAY_S = 86_400


async def forget_tenant(redis, tenant: str) -> None:
    """What a flush does to one tenant: every key of its ledger, its holds and its epoch record, gone."""
    keys = [key async for key in redis.scan_iter(match=f"budget:{{{tenant}}}*")]
    if keys:
        await redis.delete(*keys)


def test_a_month_starts_on_its_first_and_resets_on_the_next_months_first():
    for now, start, end in [
        (datetime(2026, 12, 15, 9, tzinfo=timezone.utc), datetime(2026, 12, 1, tzinfo=timezone.utc),
         datetime(2027, 1, 1, tzinfo=timezone.utc)),
        (datetime(2026, 6, 30, 23, 59, tzinfo=timezone.utc), datetime(2026, 6, 1, tzinfo=timezone.utc),
         datetime(2026, 7, 1, tzinfo=timezone.utc)),
    ]:
        month, day = budget_scopes("t", None, tenant_monthly_usd=1.0, tenant_daily_usd=1.0, now=now)
        assert (month.starts_at, month.resets_at) == (int(start.timestamp()), int(end.timestamp()))
        midnight = datetime(now.year, now.month, now.day, tzinfo=timezone.utc)
        assert (day.starts_at, day.resets_at) == (int(midnight.timestamp()), int(midnight.timestamp()) + DAY_S)


@pytest.mark.asyncio
async def test_the_tenants_epoch_record_outlives_its_last_use_by_62_days(redis):
    ledger = BudgetLedger(redis)
    scopes = budget_scopes("t-epoch", None, tenant_monthly_usd=5.0, tenant_daily_usd=None)
    await ledger.reserve(scopes, 0.1)
    ttl = await redis.ttl(scopes[0].epoch_key)
    assert 62 * DAY_S - 5 <= ttl <= 62 * DAY_S


@pytest.mark.asyncio
async def test_a_hold_expires_its_reservation_ttl_after_it_was_taken(redis):
    ledger = BudgetLedger(redis, reservation_ttl_s=10)
    scopes = budget_scopes("t-ttl", None, tenant_monthly_usd=5.0, tenant_daily_usd=None)
    reservation = await ledger.reserve(scopes, 0.1)
    seconds, micros = await redis.time()
    now_ms = int(seconds) * 1000 + int(micros) // 1000
    expires_ms = await redis.zscore(scopes[0].pending_key, reservation.member)
    assert 9_000 <= expires_ms - now_ms <= 10_000


@pytest.mark.asyncio
async def test_a_fraction_of_a_nano_dollar_is_held_as_a_whole_one(redis):
    ledger = BudgetLedger(redis)
    scopes = budget_scopes("t-nano", None, tenant_monthly_usd=5.0, tenant_daily_usd=None)
    reservation = await ledger.reserve(scopes, 1e-12)
    assert reservation.amount_nanos == 1
    assert int(await redis.hget(scopes[0].ledger_key, "reserved")) == 1


class Log:
    """usage_log, as the ledger reads it: each period's spend for the scope asked about, in nanos."""

    def __init__(self, month_usd: float, day_usd: float):
        self.nanos = {"month": to_nanos(month_usd), "day": to_nanos(day_usd)}
        self.asked: list[str] = []

    async def __call__(self, scope) -> int:
        self.asked.append(scope.period)
        return self.nanos[scope.period]


@pytest.mark.asyncio
async def test_after_redis_loses_a_tenant_each_scope_is_rebuilt_from_its_own_periods_spend(redis):
    log = Log(month_usd=3.0, day_usd=1.0)
    ledger = BudgetLedger(redis, spend_log=log)
    scopes = budget_scopes("t-rebuild", None, tenant_monthly_usd=10.0, tenant_daily_usd=2.0)
    await ledger.reserve(scopes, 0.01)
    await forget_tenant(redis, "t-rebuild")

    await ledger.reserve(scopes, 0.5)  # day: 1.0 logged + 0.5 fits its 2.0

    month, day = await ledger.balances(scopes)
    assert (month.spent_usd, day.spent_usd) == (3.0, 1.0)
    with pytest.raises(BudgetExceeded) as refused:
        await ledger.reserve(scopes, 0.6)  # day: 1.0 + 0.5 held + 0.6 > 2.0
    assert refused.value.scope.period == "day"


@pytest.mark.asyncio
async def test_a_settle_that_comes_first_after_a_loss_does_not_mark_the_lost_day_whole(redis):
    # A settle notes each scope in the epoch record too. It must not mark today's ledger as seen whole when
    # the day began before Redis lost the tenant: the next capped call still rebuilds it from usage_log.
    log = Log(month_usd=0.0, day_usd=0.0)
    ledger = BudgetLedger(redis, spend_log=log)
    scopes = budget_scopes("t-settle-first", None, tenant_monthly_usd=None, tenant_daily_usd=2.0)
    await ledger.reserve(scopes, 0.01)
    log.nanos = {"month": to_nanos(2.0), "day": to_nanos(2.0)}  # the day's calls, in usage_log
    await forget_tenant(redis, "t-settle-first")
    log.asked.clear()

    await ledger.settle(scopes, None, 0.1)  # an uncapped settle lands first
    with pytest.raises(BudgetExceeded):
        await ledger.reserve(scopes, 0.5)  # usage_log says the day's 2.0 is spent
    assert "day" in log.asked


@pytest.mark.asyncio
async def test_a_scope_never_charged_reads_as_zero(redis):
    ledger = BudgetLedger(redis)
    scopes = budget_scopes("t-empty", None, tenant_monthly_usd=5.0, tenant_daily_usd=None)
    balances = await ledger.balances(scopes)
    assert [(b.spent_usd, b.reserved_usd) for b in balances] == [(0.0, 0.0), (0.0, 0.0)]
    assert (balances[0].remaining_usd, balances[1].remaining_usd) == (5.0, None)


def test_what_remains_is_the_cap_less_spend_and_holds_and_never_below_zero():
    month = budget_scopes("t", None, tenant_monthly_usd=1.0, tenant_daily_usd=None)[0]
    assert Balance(month, 0.25, 0.25).remaining_usd == 0.5
    assert Balance(month, 0.9, 0.3).remaining_usd == 0.0
    assert Balance(month, 0.123456789, 0.0).remaining_usd == pytest.approx(0.876543211, abs=1e-12)
    large = budget_scopes("t", None, tenant_monthly_usd=679067.85, tenant_daily_usd=None)[0]
    # GET /v1/usage shows it: rounded to a tenth decimal it would be 396112.2423843889, noise of the subtraction.
    assert Balance(large, 133585.255930347, 149370.351685264).remaining_usd == 396112.242384389


def test_the_store_error_says_what_failed_and_when_to_retry():
    error = BudgetStoreUnavailable("Redis timed out")
    assert (str(error), error.retry_after_s) == ("Redis timed out", 1)


def test_nanos_convert_back_to_the_dollar_exactly():
    assert to_usd(123_456_789) == 0.123456789
    assert to_usd(to_nanos(0.0123)) == 0.0123


class LosesItAgain(BudgetLedger):
    """Redis loses the tenant's keys again each time they are rebuilt."""

    def __init__(self, redis, tenant):
        super().__init__(redis, spend_log=self._log)
        self.tenant = tenant
        self.rebuilds = 0

    async def _log(self, scope) -> int:
        return 0

    async def _rebuild(self, scopes):
        self.rebuilds += 1
        await super()._rebuild(scopes)
        await forget_tenant(self._redis, self.tenant)


@pytest.mark.asyncio
async def test_a_redis_that_loses_keys_as_fast_as_they_are_rebuilt_is_given_three_tries(redis):
    scopes = budget_scopes("t-lossy", None, tenant_monthly_usd=5.0, tenant_daily_usd=None)
    await BudgetLedger(redis).reserve(scopes, 0.01)
    await forget_tenant(redis, "t-lossy")
    ledger = LosesItAgain(redis, "t-lossy")
    with pytest.raises(BudgetStoreUnavailable, match="lost its keys again"):
        await ledger.reserve(scopes, 0.01)
    assert ledger.rebuilds == 3


@pytest.mark.asyncio
async def test_the_epoch_record_is_pruned_at_most_once_an_hour(redis):
    ledger = BudgetLedger(redis)
    tenant_scopes = budget_scopes("t-prune", None, tenant_monthly_usd=5.0, tenant_daily_usd=None)
    await ledger.reserve(tenant_scopes, 0.01)
    epoch = tenant_scopes[0].epoch_key
    first = await redis.hget(epoch, "pruned_at")
    assert first is not None
    await asyncio.sleep(0.01)
    key_scopes = budget_scopes("t-prune", "key_1", tenant_monthly_usd=5.0, tenant_daily_usd=None,
                               key_monthly_usd=1.0)
    await ledger.reserve(key_scopes, 0.01)  # new scopes in the record, a minute later at most
    assert await redis.hget(epoch, "pruned_at") == first

    # An hour on, a new scope drops the fields of scopes whose ledgers have expired.
    seconds, _ = await redis.time()
    await redis.hset(epoch, mapping={"pruned_at": (int(seconds) - 3601) * 1000, "budget:{t-prune}:gone": 1})
    other_key = budget_scopes("t-prune", "key_2", tenant_monthly_usd=5.0, tenant_daily_usd=None,
                              key_monthly_usd=1.0)
    await ledger.reserve(other_key, 0.01)
    assert not await redis.hexists(epoch, "budget:{t-prune}:gone")
    assert int(await redis.hget(epoch, "pruned_at")) > int(first)


class RecordingLog:
    """A usage_log that records which scopes it was asked for."""

    def __init__(self, nanos: int = 0):
        self.nanos = nanos
        self.asked: list[str] = []

    async def __call__(self, scope) -> int:
        self.asked.append(scope.ledger_key)
        return self.nanos


@pytest.mark.asyncio
async def test_a_period_that_began_on_the_millisecond_redis_began_was_seen_whole(redis):
    # The epoch record says Redis has had every charge since `since`. A period starting at that very
    # millisecond is all inside it: marked whole, with no query to usage_log on the request's path.
    log = RecordingLog()
    ledger = BudgetLedger(redis, spend_log=log)
    month = budget_scopes("t-since", None, tenant_monthly_usd=5.0, tenant_daily_usd=None)[0]
    await redis.hset(month.epoch_key, "since", month.starts_at * 1000)
    await ledger.reserve([month], 0.1)
    assert log.asked == []
    await redis.delete(month.ledger_key)  # now lost: the next reservation must rebuild it
    await ledger.reserve([month], 0.1)
    assert log.asked == [month.ledger_key]
    await forget_tenant(redis, "t-since")


def rebuilds(reason: str) -> float:
    from prometheus_client import REGISTRY
    return REGISTRY.get_sample_value("inferroute_budget_ledger_rebuilds_total", {"reason": reason}) or 0.0


@pytest.mark.asyncio
async def test_a_rebuild_counts_as_missing_only_when_the_log_had_more_than_the_ledger(redis):
    month = budget_scopes("t-missing", None, tenant_monthly_usd=5.0, tenant_daily_usd=None)[0]
    ledger = BudgetLedger(redis, spend_log=RecordingLog(0))
    await redis.hset(month.epoch_key, mapping={"since": 0, month.ledger_key: 0})  # seen, and its hash gone
    before = rebuilds("missing")
    await ledger.reserve([month], 0.1)  # rebuilt from a log that has nothing: nothing was missing
    assert rebuilds("missing") == before
    await redis.delete(month.ledger_key)
    await BudgetLedger(redis, spend_log=RecordingLog(to_nanos(1.0))).reserve([month], 0.1)
    assert rebuilds("missing") == before + 1  # the log had $1 the lost hash no longer did
    await forget_tenant(redis, "t-missing")
