"""A token quota Redis lost is rebuilt from usage_log before a limit is checked against it (MONEY-N3).

A Redis that restarted empty gave every tenant its whole day and month again,
while the USD caps beside them were rebuilt.
"""
import asyncio
from datetime import datetime, timezone

import fakeredis
import pytest

from app.budget import shared_runs
from app.core.config import settings
from app.ratelimit import quota as quota_module
from app.ratelimit.quota import QuotaEnforcer, TokenSumTooSlow, _epoch_key, quota_counters
from tests.budget.test_lost_replies import LateRedis
from tests.budget.test_shared_runs import once_so_many_wait
from tests.virtual_time import run_in_virtual_time

pytestmark = pytest.mark.asyncio

@pytest.fixture(autouse=True)
def _no_run_is_slow(monkeypatch):
    """However loaded the machine is: a slow run starts again (app/budget/shared_runs.py), and these tests count sums."""
    monkeypatch.setattr(shared_runs, "QUICK_S", 3600)


LIMIT = 1000


class Log:
    """usage_log as a quota reads it: tokens by (tenant, key), the same for both windows unless said."""

    def __init__(self):
        self.tokens: dict[tuple[str, str | None], int] = {}
        self.today: int | None = None
        self.error: Exception | None = None
        self.asked: list[tuple[str, str | None, datetime]] = []
        self.meanwhile = None  # what happens once, while the log is read

    async def __call__(self, tenant_id, key_id, since):
        self.asked.append((tenant_id, key_id, since))
        if self.error is not None:
            raise self.error
        if self.meanwhile is not None:
            meanwhile, self.meanwhile = self.meanwhile, None
            await meanwhile()
        if self.today is not None and len(self.asked) % 2:  # the day is asked first
            return self.today
        return self.tokens.get((tenant_id, key_id), 0)


class Clock:
    now = 100.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def log() -> Log:
    return Log()


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def quota(redis, log, clock) -> QuotaEnforcer:
    return QuotaEnforcer(redis, token_log=log, clock=clock)


async def reserve(quota, tokens: int, scope: str = "t1"):
    return await quota.reserve(scope, tokens, daily_limit=LIMIT, on_outage="closed")


async def lose_everything(quota, redis, scope: str = "t1") -> None:
    keys = await redis.keys(f"quota:*:{scope}:*")
    if keys:
        await redis.delete(*keys)


async def test_a_tenant_at_its_limit_is_still_refused_after_redis_lost_everything(quota, redis, log):
    _, hold = await reserve(quota, 900)
    await hold.settle(900)
    log.tokens["t1", None] = 900
    await lose_everything(quota, redis)

    refused, hold = await reserve(quota, 200)

    assert (refused.allowed, hold) == (False, None)
    assert await quota.used("t1") == (900, 900)
    allowed, _ = await reserve(quota, 100)
    assert allowed.allowed  # exactly the room left


async def test_the_day_and_the_month_are_each_asked_from_their_own_start(quota, log):
    log.today, log.tokens["t1", None] = 10, 400
    now = datetime.now(timezone.utc)
    await reserve(quota, 1)
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    assert log.asked == [("t1", None, midnight), ("t1", None, midnight.replace(day=1))]
    assert await quota.used("t1") == (11, 401)


async def test_usage_log_is_read_once_for_each_window_not_on_every_call(quota, log):
    for _ in range(3):
        await reserve(quota, 10)
    assert len(log.asked) == 2


async def test_a_window_that_began_after_redis_did_is_not_asked_about(quota, redis, log):
    # Every midnight each tenant would otherwise cost a query, all at once.
    await redis.hset(_epoch_key("t1"), "since", 1)
    await reserve(quota, 10)
    assert log.asked == []


async def recorded_ttls_s(quota, redis) -> list[float]:
    """For how long the epoch record says each window's counter lives, from now."""
    seconds, _ = await redis.time()
    ends_ms = await redis.hmget(_epoch_key("t1"), *quota._period("t1").counters)
    return [int(end) / 1000 - int(seconds) for end in ends_ms]


def about_two_and_thirty_five_days(ttls_s) -> bool:
    return all(days - 0.01 < ttl_s / 86_400 < days + 0.01 for ttl_s, days in zip(ttls_s, (2, 35), strict=True))


async def test_a_window_that_began_as_redis_did_is_seen_whole_and_recorded_until_it_expires(quota, redis, log):
    _, month_ms = quota._period("t1").starts_ms
    await redis.hset(_epoch_key("t1"), "since", month_ms)
    refused, _ = await reserve(quota, LIMIT + 1)  # refused: what is written comes from the first sight alone
    assert not refused.allowed and log.asked == []
    assert about_two_and_thirty_five_days(await recorded_ttls_s(quota, redis))
    assert about_two_and_thirty_five_days([await redis.ttl(key) for key in quota._period("t1").counters])


async def test_a_rebuilt_counter_is_recorded_until_it_expires(quota, redis):
    await reserve(quota, 1)
    assert about_two_and_thirty_five_days(await recorded_ttls_s(quota, redis))


async def test_a_counter_seen_whole_costs_a_call_one_command(quota, monkeypatch):
    await reserve(quota, 10)
    sent = []
    run = quota._reserve

    async def counting(keys, args):
        sent.append(args)
        return await run(keys, args)

    monkeypatch.setattr(quota, "_reserve", counting)
    await reserve(quota, 10)
    assert len(sent) == 1


async def test_counters_lost_again_at_every_try_are_rebuilt_twice_then_counted_as_they_are(quota, redis, log,
                                                                                           monkeypatch):
    run = quota._reserve

    async def evicted_first(keys, args):
        await redis.delete(*keys[:2])
        return await run(keys, args)

    monkeypatch.setattr(quota, "_reserve", evicted_first)
    allowed, _ = await reserve(quota, 10)
    assert allowed.allowed  # a Redis that evicts as fast as it is filled must not hold the caller for ever
    assert len(log.asked) == 2 * 2


async def test_only_a_counter_that_lacked_tokens_is_reported_as_lost(quota, redis, log, caplog):
    log.tokens["t1", None] = 0
    _, hold = await reserve(quota, 5)  # a new tenant: nothing was lost
    await hold.settle(5)
    log.tokens["t1", None] = 5
    await quota._complete_from_log(quota_counters("t1", None)[:1])  # rebuilt by another already
    await redis.delete(_epoch_key("t1"))  # the counters have it all, only the record of that is gone
    await reserve(quota, 0)
    assert len(log.asked) == 5 and "rebuilt from usage_log" not in caplog.text

    await lose_everything(quota, redis)
    await reserve(quota, 1)
    assert caplog.text.count("had 0 of the 5 tokens") == 2


async def test_an_evicted_counter_is_rebuilt_with_the_holds_still_out(quota, redis, log):
    await reserve(quota, 300)  # still in flight
    log.tokens["t1", None] = 500
    await redis.delete(quota._daily_key("t1"))
    refused, _ = await reserve(quota, 201)
    assert not refused.allowed
    assert (await quota.used("t1"))[0] == 800
    assert refused.held_by_calls_in_flight


async def test_a_counter_a_settle_wrote_again_does_not_pass_for_a_whole_one(quota, redis, log):
    await redis.hset(_epoch_key("t1"), "since", 1)  # Redis has long had this tenant: a new window would pass for whole
    _, hold = await reserve(quota, 100)
    daily = quota._daily_key("t1")
    await redis.delete(daily, f"{daily}:holds")
    await hold.settle(50)  # writes the counter again, with this call's tokens only
    log.tokens["t1", None] = 950
    refused, _ = await reserve(quota, 100)
    assert not refused.allowed
    assert (await quota.used("t1"))[0] == 950


async def test_a_rebuild_never_lowers_a_counter(quota, redis, log):
    await quota.consume("t1", 700)  # counted by a build from before the epoch record; its rows are on their way
    log.tokens["t1", None] = 600
    await reserve(quota, 1)
    assert await quota.used("t1") == (701, 701)


async def test_a_counter_another_request_rebuilt_first_gets_the_logs_rows_and_nothing_twice(quota, redis, log):
    _, hold = await reserve(quota, 100)
    await hold.settle(60)
    period = quota._period("t1")
    for in_log, counted in ((50, 60), (900, 900)):  # 900: rows that were in this instance's outbox until now
        log.tokens["t1", None] = in_log
        await quota._complete_from_log(quota_counters("t1", None)[:1])
        assert (await quota.used("t1"))[0] == counted
    assert about_two_and_thirty_five_days([await redis.ttl(key) for key in period.counters])


async def test_a_counter_another_instance_rebuilt_from_a_shorter_log_meanwhile_gets_the_rest_of_the_rows(quota, redis,
                                                                                                       log):
    # The other read the log before this one's outbox was written to it.
    other_log = Log()
    other_log.tokens["t1", None] = 100
    other = QuotaEnforcer(redis, token_log=other_log)
    log.tokens["t1", None] = 900
    log.meanwhile = lambda: other._complete_from_log(quota_counters("t1", None)[:1])
    await quota._complete_from_log(quota_counters("t1", None)[:1])
    assert (await quota.used("t1"))[0] == 900


async def test_a_keys_quota_is_rebuilt_from_its_own_rows(quota, log):
    log.tokens = {("t1", None): 900, ("t1", "key_a"): 40}
    await reserve(quota, 1, scope="t1:key:key_a")
    assert await quota.used("t1:key:key_a") == (41, 41)
    assert {(tenant, key) for tenant, key, _ in log.asked} == {("t1", "key_a")}


async def test_usage_log_out_of_reach_serves_from_what_redis_has_and_is_asked_again(quota, log, clock):
    log.error = ConnectionRefusedError("Postgres is away")
    log.tokens["t1", None] = 950
    allowed, hold = await reserve(quota, 100)
    assert allowed.allowed
    await hold.settle(100)
    await reserve(quota, 10)
    asked_at, clock.now = clock.now, clock.now + 29.9
    await reserve(quota, 10)
    assert len(log.asked) == 1  # not once per request: each try may take seconds

    log.error, clock.now = None, asked_at + 30
    refused, _ = await reserve(quota, 100)
    assert not refused.allowed
    assert await quota.used("t1") == (970, 970)  # the log, and the two holds of 10 still out


async def test_without_a_log_the_counters_are_what_redis_has(redis):
    quota = QuotaEnforcer(redis)
    allowed, _ = await reserve(quota, 100)
    assert allowed.allowed and await quota.used("t1") == (100, 100)


async def test_a_call_that_settles_while_the_log_is_read_is_counted_on_top_of_it(quota, redis, log):
    # Its row is on its way: the larger of the two alone counted 500 where 900 were used.
    _, hold = await reserve(quota, 400)
    await lose_everything(quota, redis)
    log.tokens["t1", None] = 500
    log.meanwhile = lambda: hold.settle(400)
    refused, _ = await reserve(quota, 101)
    assert not refused.allowed and refused.daily_remaining == 100
    assert (await quota.used("t1"))[0] == 900


async def test_a_call_whose_hold_is_still_there_is_counted_at_what_it_settled_to(quota, redis, log):
    _, hold = await reserve(quota, 400)
    await redis.delete(_epoch_key("t1"))  # as after an upgrade: the counter is there, and nothing says it is whole
    log.tokens["t1", None] = 500
    log.meanwhile = lambda: hold.settle(150)
    await reserve(quota, 1)
    assert (await quota.used("t1"))[0] == 500 + 150 + 1


async def test_what_was_counted_before_the_log_was_read_is_not_added_to_it(quota, redis, log):
    await quota.consume("t1", 300)  # in the log already
    await redis.zadd(f"{quota._daily_key('t1')}:holds", {"other|50": 2**53})  # a call still in flight
    await redis.incrby(quota._daily_key("t1"), 50)
    log.tokens["t1", None] = 500
    await reserve(quota, 1)
    assert await quota.used("t1") == (551, 501)


async def test_an_outages_use_does_not_make_a_lost_counter_pass_for_a_whole_one(redis, log, monkeypatch):
    # Only the counter was evicted while Redis was away: adding the outage's use made it again, and
    # the record still had it as seen, so a tenant at 905 of 1,000 was let in with 900 more.
    late = LateRedis(redis)
    quota = QuotaEnforcer(late, token_log=log)
    monkeypatch.setattr(quota_module, "_ROW_FOLLOWS_S", 0)
    await redis.hset(_epoch_key("t1"), "since", 1)
    _, hold = await reserve(quota, 900)
    await hold.settle(900)
    late.refuse = ConnectionError("down")
    _, hold = await quota.reserve("t1", 5, daily_limit=LIMIT, on_outage="local")
    await hold.settle(5)
    late.refuse = None
    await redis.delete(quota._daily_key("t1"))
    log.tokens["t1", None] = 905
    await quota._hand_in_outage_use()
    refused, _ = await reserve(quota, 96)
    assert not refused.allowed
    assert await redis.mget(quota._period("t1").counters) == ["905", "905"]


async def test_a_counter_evicted_while_the_log_is_away_does_not_pass_for_a_whole_one(quota, redis, log, clock):
    # The call served meanwhile wrote it again, and it was never rebuilt: 910 of 1,000 used read as 10.
    _, hold = await reserve(quota, 900)
    await hold.settle(900)
    await redis.delete(quota._daily_key("t1"))
    log.error = ConnectionRefusedError("Postgres is away")
    _, hold = await reserve(quota, 10)
    await hold.settle(10)

    log.error, log.tokens["t1", None], clock.now = None, 910, clock.now + 30
    refused, _ = await reserve(quota, 100)
    assert not refused.allowed
    assert await quota.used("t1") == (910, 910)


async def test_a_call_that_settles_below_its_hold_during_the_rebuild_of_its_evicted_counter_is_counted(quota, redis,
                                                                                                        log):
    # Its hold was still there and the counter was not, so settling took 100 off nothing (SK-MONEY-12).
    _, hold = await reserve(quota, 400)
    await redis.delete(quota._daily_key("t1"))
    log.tokens["t1", None] = 500
    log.meanwhile = lambda: hold.settle(300)
    await reserve(quota, 0)
    assert (await quota.used("t1"))[0] == 800


@pytest.mark.parametrize("settled_first", [True, False])
async def test_an_evicted_counter_starts_again_from_the_holds_still_out(redis, settled_first):
    quota = QuotaEnforcer(redis)  # no log to rebuild from
    _, settling = await reserve(quota, 400)
    await reserve(quota, 200)
    daily = quota._daily_key("t1")
    await redis.delete(daily)
    if settled_first:
        await settling.release()
        assert await redis.get(daily) == "200"
    else:
        refused, _ = await reserve(quota, 401)
        assert not refused.allowed and refused.held_by_calls_in_flight
        assert await redis.get(daily) == "600"
    assert about_two_and_thirty_five_days([await redis.ttl(daily), await redis.ttl(quota._monthly_key("t1"))])


async def test_a_counter_forgotten_in_the_millisecond_its_reader_asked_is_told_apart(quota, redis):
    # A reader compares the record's `since` with the one it saw: equal ones would mark a short counter whole.
    seconds, _ = await redis.time()
    seen = (int(seconds) + 60) * 1000  # a minute ahead of the clock, as this very millisecond is not behind it
    await reserve(quota, 1)
    await redis.hset(_epoch_key("t1"), "since", seen)
    await redis.delete(quota._daily_key("t1"))
    await reserve(quota, 1)
    assert int(await redis.hget(_epoch_key("t1"), "since")) == seen + 1


async def test_one_tenants_slow_sum_does_not_stop_the_others_rebuilds(quota, log, clock):
    # One wait served for all: a small tenant past its quota was let in for as long as a big one kept asking.
    log.error = TokenSumTooSlow("stopped")
    allowed, _ = await reserve(quota, 10, scope="big")
    assert allowed.allowed and len(log.asked) == 1  # not its month too: that sum is slower yet

    log.error, log.tokens["small", None] = None, LIMIT
    refused, _ = await reserve(quota, 10, scope="small")
    assert not refused.allowed

    asked, clock.now = len(log.asked), clock.now + 29.9
    await reserve(quota, 10, scope="big")
    assert len(log.asked) == asked
    log.tokens["big", None], clock.now = LIMIT, clock.now + 0.1
    refused, _ = await reserve(quota, 10, scope="big")
    assert not refused.allowed


class HeldLog(Log):
    """usage_log whose sums of one tenant end only when let go."""

    def __init__(self, slow: str):
        super().__init__()
        self.slow = slow
        self.go_on = asyncio.Event()
        self.summing = asyncio.Event()

    async def __call__(self, tenant_id, key_id, since):
        tokens = await super().__call__(tenant_id, key_id, since)
        if tenant_id == self.slow:
            self.summing.set()
            await self.go_on.wait()
        return tokens


async def test_calls_that_find_a_counter_missing_at_once_share_one_sum(redis):
    # Each summed for itself: 30 calls of one tenant took every Postgres connection (SK-MONEY-15).
    log = HeldLog("t1")
    log.tokens["t1", None] = 900
    log.go_on.set()
    quota = QuotaEnforcer(redis, token_log=log)
    await reserve(quota, 0)
    log.go_on.clear()
    log.asked.clear()
    await redis.delete(quota._daily_key("t1"))  # one counter: every call finds the same one missing
    all_wait = once_so_many_wait(quota._rebuilds, 30)
    calls = [asyncio.create_task(reserve(quota, 10)) for _ in range(30)]
    await all_wait.wait()
    calls[0].cancel()  # the sum it began goes on for the others
    await asyncio.gather(calls[0], return_exceptions=True)
    log.go_on.set()
    results = await asyncio.gather(*calls[1:])
    assert len(log.asked) == 1
    assert sum(result.allowed for result, _ in results) == 10
    assert await quota.used("t1") == (1000, 1000)


async def test_a_tenants_slow_sums_leave_room_for_the_others(redis, monkeypatch):
    # One sum of the tenant at a time, its own counters' or any of its keys': the other slots stay free.
    monkeypatch.setattr(settings, "postgres_pool_max_size", 6)
    log = HeldLog("big")
    log.tokens["small", None] = LIMIT
    quota = QuotaEnforcer(redis, token_log=log)
    calls = [asyncio.create_task(reserve(quota, 10, scope=scope))
             for scope in ("big", *(f"big:key:key_{i}" for i in range(30)))]
    await log.summing.wait()
    refused, _ = await reserve(quota, 10, scope="small")
    assert not refused.allowed
    assert [tenant for tenant, _, _ in log.asked] == ["big", "small", "small"]
    log.go_on.set()
    await asyncio.gather(*calls)


async def test_a_tenants_many_keys_are_rebuilt_together(redis):
    # They stood in one line for a sum each: with 0.3 s a sum, 25 of 40 keys at their limit were let past
    # (SK-MONEY-17).
    log = HeldLog("t1")
    keys = [f"key_{i}" for i in range(40)]
    log.tokens = {("t1", key): LIMIT for key in keys}
    quota = QuotaEnforcer(redis, token_log=log)
    first = asyncio.create_task(reserve(quota, 10, scope=f"t1:key:{keys[0]}"))
    await log.summing.wait()
    all_wait = once_so_many_wait(quota._rebuilds, 39)
    rest = [asyncio.create_task(reserve(quota, 10, scope=f"t1:key:{key}")) for key in keys[1:]]
    await all_wait.wait()
    runs, asked = quota._rebuilds._runs, len(log.asked)
    assert asked == 1 and len({id(run) for run in runs.values()}) == 2  # the one under way, and one for all the others
    log.go_on.set()
    results = await asyncio.gather(first, *rest)
    assert not any(result.allowed for result, _ in results)
    assert len(log.asked) == len(set(log.asked)) == 2 * 40  # each key's day and month, once


async def test_a_sum_too_slow_for_a_tenants_keys_is_asked_again_later_for_each(quota, log, clock):
    log.error = TokenSumTooSlow("stopped")
    counters = [quota_counters("t1", key)[0] for key in ("key_a", "key_b")]
    assert await quota._complete_from_log(counters) == {counter.key for counter in counters}
    log.asked.clear()
    for key in ("key_a", "key_b"):
        assert (await reserve(quota, 10, scope=f"t1:key:{key}"))[0].allowed
    assert log.asked == []


async def test_a_call_waits_so_long_and_the_rebuild_goes_on_without_it(redis, monkeypatch, clock):
    monkeypatch.setattr(quota_module, "_REBUILD_WAIT_S", 0.01)
    log = HeldLog("t1")
    log.tokens["t1", None] = 900
    quota = QuotaEnforcer(redis, token_log=log, clock=clock)
    allowed, _ = await reserve(quota, 10)
    assert allowed.allowed  # counted from what Redis has
    with monkeypatch.context() as second_call:
        second_call.setattr(quota._rebuilds, "run", lambda *_, **__: pytest.fail("the second call waited too"))
        await reserve(quota, 10)
    monkeypatch.setattr(quota_module, "_REBUILD_WAIT_S", 60)
    log.go_on.set()
    clock.now += 30
    refused, _ = await reserve(quota, 100)
    assert not refused.allowed
    assert await quota.used("t1") == (920, 920)


async def test_a_call_waits_five_seconds_for_its_counters_to_be_rebuilt():
    async def the_wait_of_one_call() -> float:
        async def never(*_args) -> int:
            await asyncio.Event().wait()

        loop = asyncio.get_running_loop()
        quota = QuotaEnforcer(fakeredis.FakeAsyncRedis(decode_responses=True), token_log=never, clock=loop.time)
        began = loop.time()
        assert (await reserve(quota, 10))[0].allowed
        return loop.time() - began

    # On a loop whose time only a wait moves (tests/virtual_time.py).
    assert await asyncio.to_thread(run_in_virtual_time, the_wait_of_one_call()) == pytest.approx(5.0)


async def test_a_rebuild_that_waited_for_its_turn_asks_no_log_found_away_meanwhile(redis, clock):
    log = HeldLog("t1")
    quota = QuotaEnforcer(redis, token_log=log, clock=clock)
    first = asyncio.create_task(reserve(quota, 10, scope="t1:key:key_a"))
    await log.summing.wait()
    second = asyncio.create_task(reserve(quota, 10, scope="t1:key:key_b"))
    while len(quota._rebuilds._runs) < 2:  # noqa: ASYNC110 - a dict, with no event to wait on
        await asyncio.sleep(0)
    quota._ask_later("t2", ConnectionRefusedError("Postgres is away"))
    log.go_on.set()
    await asyncio.gather(first, second)
    assert [key for _, key, _ in log.asked] == ["key_a"]


async def test_what_settled_while_a_rebuild_waited_for_its_turn_is_not_added_to_the_log(redis):
    # Its row is in the log by the time the sum begins: read earlier, `settled` would count it a second time.
    log = HeldLog("t1")
    quota = QuotaEnforcer(redis, token_log=log)
    key_b = "t1:key:key_b"
    first = asyncio.create_task(reserve(quota, 10, scope="t1:key:key_a"))
    await log.summing.wait()
    second = asyncio.create_task(reserve(quota, 0, scope=key_b))
    while len(quota._rebuilds._runs) < 2:  # noqa: ASYNC110 - a dict, with no event to wait on
        await asyncio.sleep(0)
    await quota.consume(key_b, 70)
    log.tokens["t1", "key_b"] = 70
    log.go_on.set()
    await asyncio.gather(first, second)
    assert await quota.used(key_b) == (70, 70)


async def test_a_log_that_is_away_is_asked_by_one_tenant_for_all(quota, log):
    log.error = TimeoutError("no answer")
    await reserve(quota, 10, scope="t1")
    await reserve(quota, 10, scope="t2")
    assert len(log.asked) == 1  # each would wait 5 s to learn the same
