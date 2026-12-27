"""A token quota Redis lost is rebuilt from usage_log before a limit is checked against it (MONEY-N3).

A Redis that restarted empty gave every tenant its whole day and month again,
while the USD caps beside them were rebuilt.
"""
from datetime import datetime, timezone

import pytest

from app.ratelimit.quota import QuotaEnforcer, TokenSumTooSlow, _epoch_key
from tests.budget.test_lost_replies import LateRedis

pytestmark = pytest.mark.asyncio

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
    await reserve(quota, 5)  # a new tenant: nothing was lost
    assert "Redis lost it" not in caplog.text
    log.tokens["t1", None] = 5
    await quota._complete_from_log("t1", quota._period("t1"), 0, settled_before=0, since=1)  # rebuilt by another already
    assert "Redis lost it" not in caplog.text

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
        await quota._complete_from_log("t1", period, 0, settled_before=0, since=1)
        assert (await quota.used("t1"))[0] == counted
    assert about_two_and_thirty_five_days([await redis.ttl(key) for key in period.counters])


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


async def test_an_outages_use_does_not_make_a_lost_counter_pass_for_a_whole_one(redis, log):
    # Only the counter was evicted while Redis was away: adding the outage's use made it again, and
    # the record still had it as seen, so a tenant at 905 of 1,000 was let in with 900 more.
    late = LateRedis(redis)
    quota = QuotaEnforcer(late, token_log=log)
    await redis.hset(_epoch_key("t1"), "since", 1)
    _, hold = await reserve(quota, 900)
    await hold.settle(900)
    late.refuse = ConnectionError("down")
    _, hold = await quota.reserve("t1", 5, daily_limit=LIMIT, on_outage="local")
    await hold.settle(5)
    late.refuse = None
    await redis.delete(quota._daily_key("t1"))
    log.tokens["t1", None] = 905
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


async def test_a_log_that_is_away_is_asked_by_one_tenant_for_all(quota, log):
    log.error = TimeoutError("no answer")
    await reserve(quota, 10, scope="t1")
    await reserve(quota, 10, scope="t2")
    assert len(log.asked) == 1  # each would wait 5 s to learn the same
