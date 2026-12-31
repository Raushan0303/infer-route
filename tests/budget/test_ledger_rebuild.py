"""A ledger Redis lost is rebuilt from usage_log, so a cap holds through a FLUSHALL mid-month (MON-01).

At abdea11 (probe_flush.py): a tenant with $9 of a $10 cap spent, and one
$1 call in flight, lost its ledger to a flush. The in-flight call's settle
then took its whole hold back out of a spend that no longer had it (-$0.99),
and the tenant got 10 more $1 calls: the cap opened again, and then some.

Here `usage_log` is a dict the test keeps as the gateway keeps the table: a
settled call's true cost is added to it. Deleting the budget keys is what
FLUSHALL does to the ledger, and the only thing a shared test Redis allows;
tests/budget/test_rebuild_postgres.py runs a real FLUSHALL on a Redis of
the suite's own, with a real usage_log.
"""
import asyncio
from datetime import datetime, timedelta, timezone

import pytest

from app.budget import ledger as ledger_module
from app.budget import shared_runs
from app.budget.ledger import BudgetExceeded, BudgetLedger, BudgetStoreUnavailable, budget_scopes, to_nanos
from tests.budget.test_shared_runs import once_so_many_wait
from tests.redis_server import delete_money_keys


@pytest.fixture(autouse=True)
def _no_run_is_slow(monkeypatch):
    """However loaded the machine is: a slow run starts again (app/budget/shared_runs.py), and these tests count sums."""
    monkeypatch.setattr(shared_runs, "QUICK_S", 3600)


class UsageLog:
    """What usage_log has per scope: the true cost of every settled call, by the scope's ledger key."""

    def __init__(self):
        self.nanos: dict[str, int] = {}
        self.reads: list[str] = []
        self.down = False

    def record(self, scopes, usd: float) -> None:
        for scope in scopes:
            self.nanos[scope.ledger_key] = self.nanos.get(scope.ledger_key, 0) + to_nanos(usd)

    async def spent(self, scope) -> int:
        if self.down:
            raise OSError("Postgres is down")
        self.reads.append(scope.ledger_key)
        return self.nanos.get(scope.ledger_key, 0)


@pytest.fixture
def log():
    return UsageLog()


def tenant(name="t-rebuild", *, monthly=10.0, now=None, key_id=None, key_monthly=None):
    return budget_scopes(name, key_id, tenant_monthly_usd=monthly, tenant_daily_usd=None,
                         key_monthly_usd=key_monthly, now=now)


async def spend(ledger, log, scopes, usd: float) -> None:
    reservation = await ledger.reserve(scopes, usd)
    await ledger.settle(scopes, reservation, usd)
    log.record(scopes, usd)


async def spent_usd(ledger, scopes) -> float:
    return (await ledger.balances(scopes))[0].spent_usd


@pytest.mark.asyncio
async def test_a_flush_mid_month_does_not_open_the_cap(redis, log):
    ledger = BudgetLedger(redis, spend_log=log.spent)
    scopes = tenant()
    for _ in range(9):
        await spend(ledger, log, scopes, 1.0)
    in_flight = await ledger.reserve(scopes, 1.0)

    await delete_money_keys(redis)  # what FLUSHALL does to the ledger

    await ledger.settle(scopes, in_flight, 0.01)  # the call in flight ends after the flush
    log.record(scopes, 0.01)
    with pytest.raises(BudgetExceeded) as refused:
        await ledger.reserve(scopes, 1.0)  # $9.01 of $10 is spent: a $1 call does not fit
    assert refused.value.spent_usd == 9.01
    assert await spent_usd(ledger, scopes) == 9.01


@pytest.mark.asyncio
async def test_a_hold_lost_with_the_ledger_is_not_given_back_out_of_the_spend(redis):
    ledger = BudgetLedger(redis)  # nothing to rebuild from: what is in Redis is all there is
    scopes = tenant()
    in_flight = await ledger.reserve(scopes, 1.0)
    await delete_money_keys(redis)
    await ledger.settle(scopes, in_flight, 0.01)
    # The settle used to take the whole $1 hold back out of the spend: -$0.99.
    assert await spent_usd(ledger, scopes) == 0.01


@pytest.mark.asyncio
async def test_usage_log_is_read_once_per_scope_and_never_for_a_period_redis_saw_whole(redis, log):
    ledger = BudgetLedger(redis, spend_log=log.spent)
    scopes = budget_scopes("t-once", "key_a", tenant_monthly_usd=10.0, tenant_daily_usd=5.0, key_monthly_usd=3.0)
    for _ in range(3):
        await spend(ledger, log, scopes, 0.10)
    # First sight of the tenant: each capped scope began before its epoch, so each is read once.
    assert sorted(log.reads) == sorted(s.ledger_key for s in scopes if s.capped)
    log.reads.clear()
    # Tomorrow's day began after the epoch: Redis has all of it, and the log is not asked.
    tomorrow = budget_scopes("t-once", None, tenant_monthly_usd=None, tenant_daily_usd=5.0,
                             now=datetime.now(timezone.utc) + timedelta(days=1))
    await ledger.reserve(tomorrow, 0.10)
    assert log.reads == []


@pytest.mark.asyncio
async def test_a_rebuild_takes_the_larger_of_the_ledger_and_the_log(redis, log):
    ledger = BudgetLedger(redis, spend_log=log.spent)
    uncapped = tenant(monthly=None)
    await spend(ledger, log, uncapped, 2.0)  # counted, never reserved: the scope is not rebuilt yet
    # The ledger charged an unknown cost at its bound, which usage_log has as NULL: more than the log.
    await ledger.settle(uncapped, None, 3.0)
    capped = tenant(monthly=10.0)  # a cap set mid-month: the first reservation rebuilds the scope
    await ledger.reserve(capped, 0.10)
    assert log.reads == [capped[0].ledger_key]
    assert await spent_usd(ledger, capped) == 5.0  # not lowered to the log's $2


@pytest.mark.asyncio
async def test_many_requests_after_a_flush_rebuild_the_spend_once(redis, log):
    ledger = BudgetLedger(redis, spend_log=log.spent)
    scopes = tenant(monthly=10.0)
    await spend(ledger, log, scopes, 6.0)
    await delete_money_keys(redis)
    results = await asyncio.gather(*(ledger.reserve(scopes, 1.0) for _ in range(10)), return_exceptions=True)
    assert sum(not isinstance(r, Exception) for r in results) == 4  # $6 + 4 x $1 fills $10
    assert all(isinstance(r, BudgetExceeded) for r in results if isinstance(r, Exception))
    assert await spent_usd(ledger, scopes) == 6.0  # rebuilt to the log's $6, never added twice


class HeldLog(UsageLog):
    """usage_log whose sums end only when let go."""

    def __init__(self):
        super().__init__()
        self.go_on = asyncio.Event()

    async def spent(self, scope) -> int:
        spent = await super().spent(scope)
        await self.go_on.wait()
        return spent


@pytest.mark.asyncio
async def test_calls_that_find_a_ledger_missing_at_once_share_one_sum(redis):
    # Each summed for itself, and a burst of them took every Postgres connection (SK-MONEY-15).
    log = HeldLog()
    ledger, scopes = BudgetLedger(redis, spend_log=log.spent), tenant(monthly=10.0)
    log.record(scopes, 9.0)
    all_wait = once_so_many_wait(ledger._rebuilds, 30)
    calls = [asyncio.create_task(ledger.reserve(scopes, 0.25)) for _ in range(30)]
    await all_wait.wait()
    log.go_on.set()
    results = await asyncio.gather(*calls, return_exceptions=True)
    assert len(log.reads) == 1
    assert sum(isinstance(result, BudgetExceeded) for result in results) == 26  # $1 of room, for four
    assert await spent_usd(ledger, scopes) == 9.0


@pytest.mark.asyncio
async def test_a_tenant_with_many_keys_has_each_ledger_summed_once(redis):
    # The keys' rebuilds stood in one line, and each summed the tenant's month and day again: with 0.3 s a sum, 32 of
    # 40 calls got a 503 after 10 s, and so did their retries (SK-MONEY-17).
    log = HeldLog()
    ledger = BudgetLedger(redis, spend_log=log.spent)
    keys = [budget_scopes("t-keys", f"key_{i}", tenant_monthly_usd=100.0, tenant_daily_usd=50.0,
                          key_monthly_usd=10.0, key_daily_usd=5.0) for i in range(40)]
    calls = [asyncio.create_task(ledger.reserve(scopes, 1.0)) for scopes in keys]
    all_wait = once_so_many_wait(ledger._rebuilds, 4 * len(keys))
    await all_wait.wait()
    log.go_on.set()
    await asyncio.gather(*calls)
    assert sorted(log.reads) == sorted({scope.ledger_key for scopes in keys for scope in scopes})
    [month, _, _, _] = await ledger.balances(keys[0])
    assert month.reserved_usd == 40.0


@pytest.mark.asyncio
async def test_a_ledger_rebuilt_while_it_waited_for_its_turn_is_not_summed_again(redis, log):
    ledger = BudgetLedger(redis, spend_log=log.spent)
    month, day = budget_scopes("t-first", None, tenant_monthly_usd=10.0, tenant_daily_usd=5.0)
    await BudgetLedger(redis, spend_log=log.spent).reserve([month], 1.0)  # another instance was first
    log.reads.clear()
    await ledger._rebuild_once([month, day])
    assert log.reads == [day.ledger_key]


@pytest.mark.asyncio
async def test_a_reservation_waits_so_long_for_a_rebuild_then_refuses(redis, monkeypatch):
    monkeypatch.setattr(ledger_module, "_REBUILD_WAIT_S", 0.01)
    log = HeldLog()
    ledger, scopes = BudgetLedger(redis, spend_log=log.spent), tenant()
    log.record(scopes, 10.0)
    with pytest.raises(BudgetStoreUnavailable, match="still being rebuilt"):
        await ledger.reserve(scopes, 1.0)
    monkeypatch.setattr(ledger_module, "_REBUILD_WAIT_S", 60)
    log.go_on.set()  # the rebuild went on without it
    with pytest.raises(BudgetExceeded):
        await ledger.reserve(scopes, 1.0)
    assert len(log.reads) == 1


@pytest.mark.asyncio
async def test_a_ledger_that_cannot_be_rebuilt_refuses_until_it_can(redis, log):
    ledger = BudgetLedger(redis, spend_log=log.spent)
    scopes = tenant()
    await spend(ledger, log, scopes, 9.5)
    await delete_money_keys(redis)
    log.down = True
    with pytest.raises(BudgetStoreUnavailable, match="usage_log"):
        await ledger.reserve(scopes, 1.0)  # neither Redis nor the log can say what is spent
    assert (await ledger.balances(scopes))[0].reserved_usd == 0  # nothing held meanwhile
    log.down = False
    with pytest.raises(BudgetExceeded):
        await ledger.reserve(scopes, 1.0)
    await ledger.reserve(scopes, 0.5)


@pytest.mark.asyncio
async def test_a_keys_ledger_is_rebuilt_from_that_keys_rows(redis, log):
    ledger = BudgetLedger(redis, spend_log=log.spent)
    scopes = tenant(monthly=None, key_id="key_a", key_monthly=2.0)
    await spend(ledger, log, scopes, 1.5)
    await delete_money_keys(redis)
    with pytest.raises(BudgetExceeded) as refused:
        await ledger.reserve(scopes, 1.0)
    assert (refused.value.scope.level, refused.value.spent_usd) == ("key", 1.5)


def tomorrow(name: str, *, daily: float) -> list:
    """The tenant's scopes in a day that began after its epoch: a period this Redis sees whole."""
    return budget_scopes(name, None, tenant_monthly_usd=None, tenant_daily_usd=daily,
                         now=datetime.now(timezone.utc) + timedelta(days=1))


@pytest.mark.asyncio
async def test_a_ledger_evicted_alone_is_rebuilt_though_its_tenants_epoch_survives(redis, log):
    # A volatile-* eviction takes an idle ledger and leaves the epoch, which every reservation touches.
    # The ledger used to look like one never created, in a period seen whole: counted from $0 (SK7-01).
    ledger = BudgetLedger(redis, spend_log=log.spent)
    scopes = tomorrow("t-evicted", daily=10.0)
    for _ in range(9):
        await spend(ledger, log, scopes, 1.0)
    assert log.reads == []  # seen whole: the log is not asked
    await redis.delete(scopes[1].ledger_key)  # the day's ledger alone is evicted
    with pytest.raises(BudgetExceeded) as refused:
        await ledger.reserve(scopes, 1.5)  # $9 + $1.50 does not fit in $10
    assert refused.value.spent_usd == 9.0
    assert log.reads == [scopes[1].ledger_key]


@pytest.mark.asyncio
async def test_the_epoch_record_forgets_scopes_whose_ledgers_have_expired(redis, log):
    ledger = BudgetLedger(redis, spend_log=log.spent)
    scopes = tomorrow("t-prune", daily=10.0)
    epoch = scopes[1].epoch_key
    await ledger.reserve(scopes, 0.1)
    await redis.hset(epoch, mapping={"budget:{t-prune}:tenant:day:20000101": 1, "pruned_at": 0})
    with_key = budget_scopes("t-prune", "key_a", tenant_monthly_usd=None, tenant_daily_usd=10.0,
                             key_daily_usd=1.0, now=datetime.now(timezone.utc) + timedelta(days=1))
    await ledger.reserve(with_key, 0.1)  # the key's day is new to the record: it is pruned on the way
    fields = set(await redis.hkeys(epoch))
    assert "budget:{t-prune}:tenant:day:20000101" not in fields  # its ledger expired with its period
    assert scopes[1].ledger_key in fields and "since" in fields


@pytest.mark.asyncio
async def test_a_rebuild_that_lands_after_another_requests_leaves_the_ledger_alone(redis, log):
    # Two requests find the ledger lost. The second rebuilds it, holds $1, and its row is written before
    # its settle lands. The first's slow read of the log, which has that row, must not raise the ledger
    # to it: the settle adds the $1 too, and the call would count twice.
    scopes = tenant(monthly=10.0)
    fast = BudgetLedger(redis, spend_log=log.spent)
    await spend(fast, log, scopes, 6.0)
    await delete_money_keys(redis)
    entered, gate = asyncio.Event(), asyncio.Event()

    async def slow_log(scope) -> int:
        entered.set()
        await gate.wait()
        return await log.spent(scope)

    first = asyncio.create_task(BudgetLedger(redis, spend_log=slow_log).reserve(scopes, 0.5))
    await entered.wait()
    held = await fast.reserve(scopes, 1.0)  # rebuilt to the log's $6
    log.record(scopes, 1.0)  # the call's row, before its settle
    gate.set()
    late = await first
    await fast.settle(scopes, held, 1.0)
    await fast.settle(scopes, late, 0.0)
    assert await spent_usd(fast, scopes) == 7.0  # not $8


@pytest.mark.asyncio
async def test_the_reconcile_counts_a_hold_that_expired_unsettled_once(redis, monkeypatch):
    # A call held its $2 bound, its settle was lost, and its $0.50 row is in usage_log. The reconcile
    # used to raise the ledger by the $0.50 and the next reservation then charged the $2 hold as well:
    # $2.50 for one call (SK7-02). The expired hold is charged first, as that reservation would.
    from app.budget import rebuild

    ledger = BudgetLedger(redis, reservation_ttl_s=0.05)
    scopes = tenant(monthly=10.0)
    await ledger.reserve(scopes, 2.0)
    await asyncio.sleep(0.15)  # the hold expires; the tenant is idle until the reconcile

    async def logged(now, cutoff):
        return [(scopes[0], rebuild._Logged(nanos=to_nanos(0.5), rows=1))]

    monkeypatch.setattr(rebuild, "_logged_by_scope", logged)
    report = await rebuild.reconcile(ledger, settle_margin_s=0)
    assert report.raised == [] and report.above_log_nanos == to_nanos(1.5)
    await ledger.reserve(scopes, 0.01)
    assert await spent_usd(ledger, scopes) == 2.0  # once, at its bound


async def known_since_last_month(redis, name: str) -> None:
    """The tenant's epoch began 40 days ago: this Redis has had every charge of it since last month."""
    seconds, _ = await redis.time()
    await redis.hset(tenant(name)[0].epoch_key, "since", (seconds - 40 * 86_400) * 1000)


@pytest.mark.asyncio
async def test_a_keys_ledger_evicted_before_it_had_a_cap_is_rebuilt_once_it_has_one(redis, log):
    # A key with no cap is charged by settles alone, which used to leave its scope out of the epoch
    # record. Its ledger evicted, then a $10 cap set mid-month for its $9 of spend: the ledger read as
    # never created, in a period seen whole, and the key got 10 more $1 calls (NEW-R1-01).
    name = "t-capped-later"
    await known_since_last_month(redis, name)
    ledger = BudgetLedger(redis, spend_log=log.spent)
    uncapped = budget_scopes(name, "k1", tenant_monthly_usd=None, tenant_daily_usd=None)
    for _ in range(9):
        await spend(ledger, log, uncapped, 1.0)
    await redis.delete(uncapped[2].ledger_key)  # the key's month ledger alone is evicted
    capped = budget_scopes(name, "k1", tenant_monthly_usd=None, tenant_daily_usd=None, key_monthly_usd=10.0)
    granted = 0
    for _ in range(3):
        try:
            await spend(ledger, log, capped, 1.0)
            granted += 1
        except BudgetExceeded:
            break
    assert granted == 1  # $9 + $1 fills the $10 cap
    assert log.reads == [capped[2].ledger_key]


@pytest.mark.asyncio
async def test_a_cap_set_on_a_key_redis_saw_whole_costs_no_read_of_the_log(redis, log):
    # The settle that notes an uncapped scope also marks it seen whole when its period began after the
    # epoch, as a reservation would: setting a cap later does not send the first capped call to Postgres.
    name = "t-capped-whole"
    await known_since_last_month(redis, name)
    ledger = BudgetLedger(redis, spend_log=log.spent)
    uncapped = budget_scopes(name, "k1", tenant_monthly_usd=None, tenant_daily_usd=None)
    await spend(ledger, log, uncapped, 9.0)
    capped = budget_scopes(name, "k1", tenant_monthly_usd=None, tenant_daily_usd=None, key_monthly_usd=10.0)
    with pytest.raises(BudgetExceeded) as refused:
        await ledger.reserve(capped, 1.5)
    assert refused.value.spent_usd == 9.0
    assert log.reads == []


@pytest.mark.asyncio
async def test_settles_alone_keep_the_epoch_record_pruned(redis, log):
    # A tenant with no cap is only ever settled: its record must still forget scopes that expired.
    name = "t-prune-settle"
    ledger = BudgetLedger(redis, spend_log=log.spent)
    scopes = budget_scopes(name, None, tenant_monthly_usd=None, tenant_daily_usd=None)
    await ledger.settle(scopes, None, 0.1)
    epoch = scopes[0].epoch_key
    await redis.hset(epoch, mapping={f"budget:{{{name}}}:tenant:day:20000101": 1, "pruned_at": 0})
    with_key = budget_scopes(name, "key_a", tenant_monthly_usd=None, tenant_daily_usd=None)
    await ledger.settle(with_key, None, 0.1)  # the key's scopes are new to the record
    fields = set(await redis.hkeys(epoch))
    assert f"budget:{{{name}}}:tenant:day:20000101" not in fields
    assert {s.ledger_key for s in with_key} <= fields


@pytest.mark.asyncio
async def test_a_reservation_that_must_rebuild_still_prunes_the_epoch_record(redis, log):
    # The prune used to run only once nothing was left to rebuild, so a new scope from an older
    # period (rebuilt first) recorded itself and skipped it.
    name = "t-prune-rebuild"
    ledger = BudgetLedger(redis, spend_log=log.spent)
    first = budget_scopes(name, "ka", tenant_monthly_usd=None, tenant_daily_usd=None, key_monthly_usd=10.0)
    await ledger.reserve(first, 0.1)
    epoch = first[0].epoch_key
    await redis.hset(epoch, mapping={f"budget:{{{name}}}:old:day:20000101": 1, "pruned_at": 0})
    second = budget_scopes(name, "kb", tenant_monthly_usd=None, tenant_daily_usd=None, key_monthly_usd=10.0)
    await ledger.reserve(second, 0.1)  # its month began before the epoch: rebuilt, and pruned on the way
    fields = set(await redis.hkeys(epoch))
    assert f"budget:{{{name}}}:old:day:20000101" not in fields
    assert {first[2].ledger_key, second[2].ledger_key} <= fields


async def reserved_usd(ledger, scopes) -> float:
    return (await ledger.balances(scopes))[0].reserved_usd


@pytest.mark.asyncio
async def test_a_ledger_evicted_under_a_live_hold_does_not_open_the_cap_when_the_hold_settles(redis, log):
    # An LRU eviction takes the ledger hash and leaves its :pending set. The live $5 hold's settle
    # found it still pending and gave it back out of a fresh hash: reserved -$5, which no rebuild or
    # reconcile touched, so $4 spent + $5 settled left $6 of room under a $10 cap (NEW-R2-01).
    ledger = BudgetLedger(redis, spend_log=log.spent)
    scopes = tenant("t-evicted-hold")
    await spend(ledger, log, scopes, 4.0)
    in_flight = await ledger.reserve(scopes, 5.0)
    await redis.delete(scopes[0].ledger_key)  # the month's hash alone is evicted
    await ledger.settle(scopes, in_flight, 5.0)
    assert await reserved_usd(ledger, scopes) == 0.0  # /v1/usage never shows room the cap has not got
    log.record(scopes, 5.0)
    with pytest.raises(BudgetExceeded) as refused:
        await ledger.reserve(scopes, 1.5)  # $9 + $1.50 does not fit in $10
    assert (refused.value.spent_usd, refused.value.reserved_usd) == (9.0, 0.0)
    await ledger.reserve(scopes, 1.0)  # the last dollar is still there


@pytest.mark.asyncio
async def test_a_rebuild_counts_the_holds_still_pending_as_reserved(redis, log):
    # The same eviction, but another request rebuilds the scope while the $5 hold is still out:
    # the rebuild restored the spend and left reserved at $0, so the live hold no longer took room.
    ledger = BudgetLedger(redis, spend_log=log.spent)
    scopes = tenant("t-evicted-live")
    await spend(ledger, log, scopes, 4.0)
    in_flight = await ledger.reserve(scopes, 5.0)
    await redis.delete(scopes[0].ledger_key)
    with pytest.raises(BudgetExceeded) as refused:
        await ledger.reserve(scopes, 1.5)  # $4 spent + $5 held + $1.50 does not fit in $10
    assert (refused.value.spent_usd, refused.value.reserved_usd) == (4.0, 5.0)
    await ledger.settle(scopes, in_flight, 5.0)
    assert await reserved_usd(ledger, scopes) == 0.0  # given back once, never below zero
    assert await spent_usd(ledger, scopes) == 9.0


@pytest.mark.asyncio
async def test_the_reconcile_leaves_an_evicted_ledgers_expired_holds_to_the_rebuild(redis, log, monkeypatch):
    # The eviction again, but the $5 hold's holder crashed and the hold expired before the nightly
    # reconcile. Its charge_expired moved the hold out of :pending into the fresh hash (reserved -$5,
    # spent $5), and the next rebuild's max($5, the log's $4) dropped the $5 presumed charge: $1.50
    # fitted under the $10 cap after $4 + $5 (SK-AM-1). The rebuild counts and charges it instead.
    from app.budget import rebuild

    ledger = BudgetLedger(redis, spend_log=log.spent, reservation_ttl_s=0.05)
    scopes = tenant("t-evicted-expired")
    await spend(ledger, log, scopes, 4.0)
    await ledger.reserve(scopes, 5.0)  # never settles: its holder crashed
    await redis.delete(scopes[0].ledger_key)  # the month's hash alone is evicted
    await asyncio.sleep(0.15)  # the hold expires; the tenant is idle until the reconcile

    async def logged(now, cutoff):
        return [(scopes[0], rebuild._Logged(nanos=log.nanos[scopes[0].ledger_key], rows=1))]

    monkeypatch.setattr(rebuild, "_logged_by_scope", logged)
    report = await rebuild.reconcile(ledger, settle_margin_s=0)
    assert report.raised == [(scopes[0].ledger_key, to_nanos(4.0))]  # the lost ledger shows as raised
    assert await reserved_usd(ledger, scopes) == 0.0  # /v1/usage never shows a negative hold
    with pytest.raises(BudgetExceeded) as refused:
        await ledger.reserve(scopes, 1.5)  # $4 spent + the $5 presumed charge + $1.50 does not fit
    assert (refused.value.spent_usd, refused.value.reserved_usd) == (9.0, 0.0)
    await ledger.reserve(scopes, 1.0)  # the last dollar is still there
