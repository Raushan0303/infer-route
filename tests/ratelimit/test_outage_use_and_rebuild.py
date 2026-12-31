"""Several gateway instances after an outage: the tokens each counted for itself, and usage_log, which has them too.

The rule (app/ratelimit/quota.py): an instance counts its calls' tokens itself until usage_log has their rows.
Then it adds them to a counter still of the build it last saw, which has had no sum of usage_log since, and rebuilds
any other counter from usage_log. Nothing compares a clock with another.

What it replaced lost tokens (SK-MONEY-13: 1,510 used read as 10) or counted them twice (SK-MONEY-9 and 14).
Each enforcer here is one instance, with its own way to Redis and to Postgres; they share both.
"""
import asyncio
import random
import time
from datetime import datetime, timezone

import fakeredis
import pytest
from fakeredis.commands_mixins import server_mixin

from app.budget import shared_runs
from app.budget.reset import ResetOvertaken, TokenCounter, plan_reset
from app.ratelimit import quota as quota_module
from app.ratelimit.quota import NoConnectionFree, QuotaEnforcer, RowsNotWritten, TokenSumTooSlow, quota_counters
from tests.budget.test_lost_replies import LateRedis

pytestmark = pytest.mark.asyncio

LIMITS = {"daily_limit": 2000, "monthly_limit": 100_000}
NO_LIMITS = {"daily_limit": 10**9, "monthly_limit": 10**9}


class Instance:
    """One gateway process: its enforcer, its way to Redis, its outbox and its way to Postgres."""

    def __init__(self, gateway: "Gateway"):
        self.gateway = gateway
        self.redis = LateRedis(gateway.redis)
        self.outbox = 0  # tokens in rows that wait for Postgres
        self.postgres = True
        self.while_read = None  # what happens once, while this instance reads usage_log
        self.sum_fails: Exception | None = None  # what every sum of a tenant ends in
        self.quota = QuotaEnforcer(self.redis, token_log=self.read_log, clock=lambda: gateway.now)
        self.quota.outage_use._sleep = lambda seconds: asyncio.Event().wait()  # hand_in() is called by the test

    async def read_log(self, tenant_id, key_id, since) -> int:
        self.write_rows()  # app/main.py: its own outbox first
        logged = self.gateway.logged if tenant_id else 0
        if tenant_id and since.day < datetime.now(timezone.utc).day:
            logged += self.gateway.earlier
        if tenant_id and self.sum_fails is not None:
            raise self.sum_fails
        if tenant_id and self.while_read is not None:
            while_read, self.while_read = self.while_read, None
            await while_read()
        return logged

    def write_rows(self) -> None:
        if not self.postgres:
            raise ConnectionRefusedError("Postgres is away")
        self.gateway.logged, self.outbox = self.gateway.logged + self.outbox, 0

    @property
    def cut_off(self) -> bool:
        return self.redis.refuse is not None

    def lose_redis(self) -> None:
        self.redis.refuse = ConnectionError("down")

    def find_redis(self) -> None:
        self.redis.refuse = None

    async def hold(self, tokens: int, limits=LIMITS):
        return await self.quota.reserve("t1", tokens, **limits, on_outage="local")

    async def end(self, hold, used: int) -> None:
        await hold.settle(used)
        self.outbox += used
        if self.postgres:
            self.write_rows()

    async def call(self, tokens: int, limits=LIMITS):
        result, hold = await self.hold(tokens, limits)
        await self.end(hold, tokens)
        return result

    async def hand_in(self) -> None:
        await self.quota._hand_in_outage_use()


class Gateway:
    def __init__(self, redis):
        self.redis = redis
        self.logged = 0
        self.earlier = 0  # tokens of this month's days before today
        self.now = 1000.0
        self.instances = self.a, self.b, self.c = [Instance(self) for _ in range(3)]

    async def lose(self, *keys: str) -> None:
        await self.redis.delete(*(keys or await self.redis.keys("quota:*:t1:*") or ["none"]))
        await asyncio.sleep(0.002)  # a build is named by Redis's millisecond: no loss is over within one
        self.now += 0.002

    async def counted(self) -> tuple[int, int]:
        """What Redis has, whatever an instance still counts for itself."""
        day, month = await self.redis.mget(self.a.quota._period("t1").counters)
        return int(day or 0), int(month or 0)

    async def reset(self, *, meanwhile) -> None:
        """python -m app.admin ledger reset, with what happens while it waits for rows on their way."""
        async def in_log(tenant_id, key_id, since) -> int:
            return self.logged

        async def wait(seconds) -> None:
            await meanwhile()

        counters = [TokenCounter(self.redis, counter, in_log) for counter in quota_counters("t1", None)]
        for plan in await plan_reset(counters, wait_s=5, sleep=wait):
            await plan.apply()


async def nothing() -> None:
    pass


ROW_FOLLOWS_S = quota_module._ROW_FOLLOWS_S  # as it is outside these tests


@pytest.fixture(autouse=True)
def _rows_follow_at_once(monkeypatch):
    monkeypatch.setattr(quota_module, "_ROW_FOLLOWS_S", 0)
    monkeypatch.setattr(shared_runs, "QUICK_S", 3600)  # however loaded the machine is, each sum is read once


@pytest.fixture
def gateway(redis) -> Gateway:
    return Gateway(redis)


async def test_what_each_instance_counted_is_counted_once_after_redis_comes_back_empty(gateway):
    await gateway.a.call(1)
    for instance in gateway.instances:
        instance.lose_redis()
        await instance.call(300)
    await gateway.lose()
    for instance in gateway.instances:
        instance.find_redis()
        await instance.hand_in()
        await instance.call(0)
        assert await gateway.counted() == (901, 901)


async def test_an_instance_cut_off_alone_adds_nothing_another_read_from_the_log(gateway):
    gateway.b.lose_redis()
    await gateway.b.call(900)
    await gateway.a.call(0)  # a tenant new to this Redis: rebuilt
    gateway.b.find_redis()
    await gateway.b.hand_in()
    assert await gateway.counted() == (900, 900)  # without waiting for another call
    assert (await gateway.b.call(500)).allowed
    assert await gateway.counted() == (1400, 1400)


async def test_calls_on_both_sides_of_a_rebuild_are_each_counted_once(gateway):
    gateway.b.lose_redis()
    await gateway.b.call(100)
    await gateway.a.call(10)  # rebuilds it with the first 100
    await gateway.b.call(200)  # after it: in no counter yet
    gateway.b.find_redis()
    await gateway.b.hand_in()
    await gateway.b.call(0)
    assert await gateway.counted() == (310, 310)


async def test_a_call_still_running_when_the_counter_was_rebuilt_is_counted_once(gateway):
    await gateway.b.call(1)
    gateway.b.lose_redis()
    _, hold = await gateway.b.hold(500)
    await gateway.lose()
    await gateway.a.call(10)
    gateway.b.find_redis()
    await gateway.b.call(0)  # it has seen the new build by the time its call ends
    await gateway.b.end(hold, 300)
    await gateway.b.hand_in()
    await gateway.b.call(0)
    assert await gateway.counted() == (311, 311)


async def test_counters_redis_kept_get_every_instances_use_without_a_sum(gateway, monkeypatch):
    # A sum can take seconds for a large tenant, and what a call was charged that no provider answered is in the
    # counter alone.
    for instance in (gateway.a, gateway.b):
        await instance.call(1)
    _, hold = await gateway.a.hold(50)
    await hold.settle(50)  # no row has these
    for instance, tokens in ((gateway.a, 100), (gateway.b, 900)):
        instance.lose_redis()
        await instance.call(tokens)
        instance.find_redis()
        instance.while_read = lambda: pytest.fail("usage_log was summed")
    for instance in (gateway.a, gateway.b):
        await instance.hand_in()
        await instance.call(0)
    assert await gateway.counted() == (1052, 1052)


async def test_an_instance_cut_off_from_both_loses_none_of_its_tokens(gateway):
    # SK-MONEY-13. Its Redis comes back first: it dropped the tokens, which nothing had yet, and the next rebuild,
    # by another instance, marked the counter whole without them.
    gateway.b.lose_redis()
    gateway.b.postgres = False
    await gateway.b.call(1500)
    await gateway.a.call(10)  # a tenant new to this Redis: rebuilt without the rows in b's outbox
    gateway.b.find_redis()
    with pytest.raises(RowsNotWritten):
        await gateway.b.hand_in()
    refused, hold = await gateway.b.hold(500)
    assert hold is None and refused.daily_remaining == 490  # it counts them itself meanwhile
    assert await gateway.b.quota.used("t1") == (1510, 1510)
    await gateway.a.call(0)

    gateway.b.postgres = True
    await gateway.b.hand_in()
    refused, hold = await gateway.a.hold(500)
    assert hold is None
    assert await gateway.counted() == await gateway.b.quota.used("t1") == (1510, 1510)


async def test_a_hand_in_whose_caller_is_gone_goes_on(gateway):
    # SK-MONEY-13's second way: it ran inside a call, and was lost with one that was cancelled.
    gateway.b.lose_redis()
    await gateway.b.call(1500)
    await gateway.a.call(10)
    gateway.b.find_redis()
    assert len(gateway.b.quota.outage_use) == 1  # in the background, with no call at all
    await gateway.b.quota.outage_use.stop()  # at shutdown: one last try
    await gateway.a.call(0)
    assert await gateway.counted() == (1510, 1510)


async def test_a_tenant_too_large_to_sum_keeps_its_outage_tokens(gateway):
    # SK-MONEY-18: its counter is of no build, so the tokens were left to a rebuild that never succeeds, and the
    # instance dropped its own count: 1,600 used read as 100, and 1,000 more were let past a limit of 2,000.
    for instance in gateway.instances:
        instance.sum_fails = TokenSumTooSlow("stopped after 4.5 s")
    await gateway.b.call(100)
    gateway.b.lose_redis()
    await gateway.b.call(1500)
    gateway.b.find_redis()
    await gateway.b.hand_in()
    assert await gateway.counted() == (1600, 1600)
    for instance in (gateway.a, gateway.b):
        refused, _ = await instance.hold(1000)
        assert not refused.allowed and refused.daily_remaining == 400


@pytest.mark.parametrize("error", [ConnectionRefusedError("Postgres is away"), NoConnectionFree("busy")])
async def test_use_stays_with_its_instance_while_its_counter_cannot_be_rebuilt(gateway, error):
    # The rows are written, and then usage_log is away, or too busy to be asked, before the sum.
    gateway.b.lose_redis()
    await gateway.b.call(1500)
    gateway.b.find_redis()
    gateway.b.sum_fails = error
    with pytest.raises(RowsNotWritten):
        await gateway.b.hand_in()
    refused, _ = await gateway.b.hold(501)
    assert not refused.allowed and refused.daily_remaining == 500
    gateway.b.sum_fails = None
    await gateway.b.hand_in()
    assert await gateway.counted() == (1500, 1500)


async def test_an_added_counter_is_done_with_though_the_other_ones_sum_fails(gateway):
    # The month alone was lost. Told together, the day would be in doubt at the next try, and summed for nothing.
    await gateway.b.call(1)
    gateway.b.lose_redis()
    await gateway.b.call(500)
    day, month = gateway.b.quota._period("t1").counters
    await gateway.lose(month)
    gateway.b.find_redis()
    gateway.b.sum_fails = ConnectionRefusedError("Postgres is away")
    with pytest.raises(RowsNotWritten):
        await gateway.b.hand_in()
    [(_, left)] = gateway.b.quota._local.unsynced()
    assert list(left) == [month]
    assert (await gateway.counted())[0] == 501


async def test_a_log_that_has_just_taken_rows_is_asked_though_it_was_away_a_moment_ago(gateway):
    gateway.b.postgres = False
    _, hold = await gateway.b.hold(0)  # usage_log is away: asked again in 30 s
    gateway.b.lose_redis()
    await gateway.b.call(100)
    gateway.b.find_redis()
    gateway.b.postgres = True
    await gateway.b.hand_in()
    assert await gateway.counted() == (100, 100)


async def test_use_of_a_day_that_is_over_is_handed_in_without_a_sum(gateway):
    # No limit is checked against that day's counter again, and a sum from its start would have today in it too.
    yesterday = ("quota:daily:t1:20200101", "quota:monthly:t1:202001")
    gateway.b.quota._local.settle("t1", yesterday, 0, 100, builds=("", ""))
    gateway.b.while_read = lambda: pytest.fail("usage_log was summed")
    await gateway.b.hand_in()
    assert gateway.b.quota._local.unsynced() == []


async def counted_by_both(gateway) -> None:
    """b's 1,500 tokens are in Redis's count, which a rebuilt with them, and b still counts them itself."""
    gateway.b.lose_redis()
    await gateway.b.call(1500)
    await gateway.a.call(10)
    gateway.b.find_redis()


@pytest.mark.parametrize("limits, earlier", [
    (LIMITS, 5000), ({"daily_limit": 100_000, "monthly_limit": 2000}, 0)], ids=["day", "month"])
async def test_a_call_refused_for_tokens_counted_twice_is_told_to_come_back_soon(gateway, limits, earlier):
    # SK-MONEY-20: with 490 tokens left, a call of 100 was told to wait until the window ends, over 4 days.
    gateway.earlier = earlier
    await counted_by_both(gateway)
    refused, _ = await gateway.b.hold(100, limits)
    assert not refused.allowed and refused.may_be_counted_twice and not refused.held_by_calls_in_flight
    assert refused.retry_after_s <= quota_module.HELD_RETRY_AFTER_S
    await gateway.b.hand_in()
    assert (await gateway.b.call(100, limits)).allowed


async def test_a_call_that_would_not_fit_either_way_waits_for_the_window(gateway):
    await counted_by_both(gateway)
    refused, _ = await gateway.b.hold(491)
    assert not refused.allowed and not refused.may_be_counted_twice


async def test_tokens_that_only_this_instance_counts_are_not_taken_for_ones_counted_twice(gateway):
    await gateway.b.call(1)
    gateway.b.lose_redis()
    await gateway.b.call(1500)
    gateway.b.find_redis()
    refused, _ = await gateway.b.hold(500)  # Redis's counter is of the build b saw: nothing was read into it since
    assert not refused.allowed and not refused.may_be_counted_twice


async def test_a_day_full_of_this_instances_own_tokens_is_not_in_doubt_because_the_month_is(gateway):
    await gateway.b.call(1)
    gateway.b.lose_redis()
    await gateway.b.call(1500)
    _, month = gateway.b.quota._period("t1").counters
    await gateway.lose(month)
    await gateway.a.call(0)  # rebuilds the month alone, with b's 1,500
    gateway.b.find_redis()
    refused, _ = await gateway.b.hold(500)
    assert not refused.allowed and not refused.may_be_counted_twice


async def test_a_call_refused_while_the_tokens_are_handed_in_is_told_to_come_back_soon(gateway):
    await gateway.b.call(1)
    gateway.b.lose_redis()
    await gateway.b.call(1500)
    gateway.b.find_redis()
    reserve = gateway.b.quota._reserve

    async def handed_in_first(keys, args):
        gateway.b.quota._reserve = reserve
        await gateway.b.hand_in()
        return await reserve(keys=keys, args=args)

    gateway.b.quota._reserve = handed_in_first
    refused, _ = await gateway.b.hold(400)
    assert not refused.allowed and refused.may_be_counted_twice


async def test_a_reset_that_an_instance_hands_its_use_in_to_changes_nothing_and_says_so(gateway):
    # SK-MONEY-14: it took the tokens for calls that settled meanwhile, on top of a log that had them: 1,900 for 1,000.
    for instance in (gateway.a, gateway.b):
        await instance.call(50)
    gateway.b.lose_redis()
    await gateway.b.call(900)
    gateway.b.find_redis()
    with pytest.raises(ResetOvertaken, match="Run the reset again"):
        await gateway.reset(meanwhile=gateway.b.hand_in)
    assert await gateway.counted() == (1000, 1000)
    await gateway.reset(meanwhile=nothing)
    assert await gateway.counted() == (1000, 1000)


async def test_a_reset_during_an_outage_is_not_added_to_either(gateway):
    # It sets the counter from the log, so the counter is of a new build.
    for instance in (gateway.a, gateway.b):
        await instance.call(1)
    gateway.b.lose_redis()
    await gateway.b.call(900)
    await gateway.reset(meanwhile=nothing)
    gateway.b.find_redis()
    await gateway.b.hand_in()
    await gateway.b.call(0)
    assert await gateway.counted() == (902, 902)


async def test_a_second_slow_reader_makes_a_new_build_too(gateway):
    # SK-MONEY-14: c read the log 6 s after a had rebuilt the month, and raised it with b's rows in, unrecorded.
    gateway.logged = 5
    read, go_on = asyncio.Event(), asyncio.Event()

    async def slow() -> None:
        read.set()
        await go_on.wait()
        gateway.c.quota._token_log = gateway.c.read_log  # the month is read after b's rows are in

    gateway.c.while_read = slow
    late = asyncio.create_task(gateway.c.call(0))
    await read.wait()
    await gateway.a.call(0)
    await gateway.b.call(0)
    gateway.b.lose_redis()
    await gateway.b.call(900)
    go_on.set()
    await late
    gateway.b.find_redis()
    await gateway.b.hand_in()
    await gateway.b.call(0)
    assert await gateway.counted() == (905, 905)


@pytest.mark.parametrize("written_before", [True, False])
async def test_use_that_is_handed_in_while_another_instance_reads_the_log_is_counted_once(gateway, written_before):
    # In the sum or not, as its rows were in the log before it or only after.
    gateway.b.lose_redis()
    gateway.b.postgres = written_before
    await gateway.b.call(900)
    gateway.b.find_redis()

    async def meanwhile() -> None:
        gateway.b.postgres = True
        await gateway.b.hand_in()

    gateway.a.while_read = meanwhile
    await gateway.a.call(0)
    assert await gateway.counted() == (900, 900)


async def test_while_postgres_is_away_each_instance_counts_its_own_use(gateway):
    for instance in (gateway.a, gateway.b):
        instance.postgres = False
        instance.lose_redis()
        await instance.call(700)
        instance.find_redis()
        with pytest.raises(RowsNotWritten):
            await instance.hand_in()
        refused, _ = await instance.hold(1301)
        assert not refused.allowed and refused.daily_remaining == 1300
    gateway.now += 30
    for instance in (gateway.a, gateway.b):
        instance.postgres = True
        await instance.hand_in()
        await instance.call(0)
    assert await gateway.counted() == (1400, 1400)


async def test_nothing_is_handed_in_before_its_rows_are_written(gateway):
    # Even to a counter that would only be added to: if Redis lost it then, the tokens would be in neither.
    await gateway.b.call(1)
    gateway.b.lose_redis()
    gateway.b.postgres = False
    await gateway.b.call(500)
    gateway.b.find_redis()
    with pytest.raises(RowsNotWritten):
        await gateway.b.hand_in()
    assert await gateway.counted() == (1, 1)
    assert await gateway.b.quota.used("t1") == (501, 501)


async def test_use_that_comes_in_while_it_is_handed_in_is_handed_in_after_it(gateway):
    await gateway.b.call(1)
    gateway.b.lose_redis()
    _, late = await gateway.b.hold(40)
    await gateway.b.call(500)
    gateway.b.find_redis()
    send = gateway.b.quota._hand_in

    async def settles_meanwhile(keys, args):
        gateway.b.quota._hand_in = send
        forgotten = await send(keys=keys, args=args)
        await gateway.b.end(late, 30)
        return forgotten

    gateway.b.quota._hand_in = settles_meanwhile
    await gateway.b.hand_in()
    await gateway.b.call(0)
    assert await gateway.counted() == (531, 531)
    assert gateway.b.quota._local.unsynced() == []


async def test_a_redis_that_is_still_away_puts_no_use_in_doubt(gateway):
    # Sent to it, the use might be there or not: the counter would need a sum of usage_log it can do without.
    await gateway.b.call(1)
    gateway.b.lose_redis()
    await gateway.b.call(500)
    waiting = gateway.b.quota._local.unsynced()
    with pytest.raises(ConnectionError):
        await gateway.b.hand_in()
    assert gateway.b.quota._local.unsynced() == waiting


async def test_a_hand_in_waits_for_the_row_of_a_call_that_has_just_settled(gateway, monkeypatch):
    # The row is on its way to the outbox: a hand-in that did not wait for it would find the outbox empty.
    gateway.b.lose_redis()
    _, hold = await gateway.b.hold(500)
    await hold.settle(500)
    gateway.b.find_redis()
    monkeypatch.setattr(quota_module, "_ROW_FOLLOWS_S", ROW_FOLLOWS_S)

    async def the_row_arrives(seconds) -> None:
        assert seconds == 1.0
        gateway.b.outbox += 500

    with monkeypatch.context() as patched:
        patched.setattr(quota_module.asyncio, "sleep", the_row_arrives)
        await gateway.b.hand_in()
    assert gateway.logged == 500


async def test_the_month_alone_can_be_full_of_use_that_is_not_handed_in_yet(gateway):
    limits = {"daily_limit": 10**9, "monthly_limit": 1000}
    gateway.b.lose_redis()
    gateway.b.postgres = False
    await gateway.b.call(900, limits)
    gateway.b.find_redis()
    result, hold = await gateway.b.hold(60, limits)
    assert result.monthly_remaining == 100
    await hold.release()
    refused, hold = await gateway.b.hold(101, limits)
    assert hold is None and refused.monthly_remaining == 100


async def test_one_token_used_during_an_outage_is_handed_in(gateway):
    gateway.b.lose_redis()
    await gateway.b.call(1)
    assert len(gateway.b.quota.outage_use) == 1


async def test_what_an_outage_and_a_rebuild_write_expires(gateway):
    gateway.b.lose_redis()
    await gateway.b.call(1)
    gateway.b.find_redis()
    await gateway.b.hand_in()
    await gateway.b.call(1)
    keys = await gateway.redis.keys("quota:*:t1:*")
    assert len(keys) >= 3 and [key for key in keys if await gateway.redis.ttl(key) < 0] == []


# -- any order --------------------------------------------------------------------------------------


@pytest.fixture
def one_clock(monkeypatch) -> Gateway:
    """fakeredis whose TIME is the instances' clock, so that an order of events is the same every time it runs."""
    gateway = Gateway(fakeredis.FakeAsyncRedis(decode_responses=True))
    started = time.time() - gateway.now

    class OneClock:
        def __getattr__(self, name):
            return getattr(time, name)

        def time(self) -> float:
            return started + gateway.now

    monkeypatch.setattr(server_mixin, "time", OneClock())
    return gateway


async def test_two_reads_of_the_log_in_one_millisecond_make_two_builds(one_clock):
    # Else an instance that saw the first would add its tokens to the second, which may have them.
    quota = one_clock.a.quota
    await one_clock.a.call(0)
    seen = [quota._local.build(quota._daily_key("t1"))]
    for _ in range(2):
        await quota._complete_from_log(quota_counters("t1", None)[:1])
        await one_clock.a.call(0)
        seen.append(quota._local.build(quota._daily_key("t1")))
    assert len(set(seen)) == 3 and seen == sorted(seen, key=int)


async def play(gateway: Gateway, seed: int) -> None:
    """Play one random order from the start, put everything right again, and check that the count is what was used.

    Any instance may lose Redis or Postgres or both; Redis may lose a counter
    or everything; a hand-in may lose its reply, or land while another
    instance reads the log; an operator may reset the counters.

    Left out, since no count can be right then (see "Not covered" in CHANGES): a call held in Redis whose instance
    cannot settle it, or cannot write its row, before Redis loses the counter. Here such a call finds both again.
    """
    await gateway.lose()
    gateway.__init__(gateway.redis)
    rnd = random.Random(seed)
    used, running, handing_in, beside = 0, [], set(), []

    async def end(instance: Instance, hold, tokens: int) -> None:
        nonlocal used
        if not hold.local:
            instance.find_redis()
            instance.postgres = True
        await instance.end(hold, tokens)
        used += tokens

    async def try_to_hand_in(instance: Instance) -> None:
        if instance in handing_in:
            return  # LateCloses runs one at a time
        send, unheard = instance.quota._hand_in, rnd.random() < 0.3

        async def hand_in(keys, args):
            forgotten = await send(keys=keys, args=args)
            if unheard:
                raise TimeoutError("no answer")
            return forgotten

        handing_in.add(instance)
        instance.quota._hand_in = hand_in
        try:
            await instance.hand_in()
        except (ConnectionError, TimeoutError, RowsNotWritten):
            pass  # LateCloses runs it again
        finally:
            instance.quota._hand_in = send
            handing_in.remove(instance)

    async def meanwhile() -> None:
        if rnd.random() < 0.7:
            other = rnd.choice(gateway.instances)
            other.find_redis()
            other.postgres = True
            # Beside the read, not in it: it may have to wait for the very run that reads.
            beside.append(asyncio.create_task(try_to_hand_in(other)))
            for _ in range(200):
                await asyncio.sleep(0)
        else:
            await gateway.lose(rnd.choice(gateway.a.quota._period("t1").counters))

    for _ in range(60):
        gateway.now += rnd.choice((0.001, 1, 20, 40))
        instance = rnd.choice(gateway.instances)
        match rnd.randrange(12):
            case 0 | 1:
                instance.find_redis() if instance.cut_off else instance.lose_redis()
            case 2:
                instance.postgres = not instance.postgres
            case 3 if rnd.random() < 0.5:
                await gateway.lose()
            case 4:
                await gateway.lose(rnd.choice(gateway.a.quota._period("t1").counters))
            case 5 | 6:
                await try_to_hand_in(instance)
            case 7:
                instance.while_read = meanwhile
                await gateway.lose(rnd.choice(gateway.a.quota._period("t1").counters))
            case 8 if rnd.random() < 0.3:
                try:
                    await gateway.reset(meanwhile=meanwhile if rnd.random() < 0.5 else nothing)
                except ResetOvertaken:
                    pass
            case 9 if running:
                await end(*running.pop(rnd.randrange(len(running))))
            case _:
                tokens = rnd.randrange(1, 50)
                _, hold = await instance.hold(tokens, NO_LIMITS)
                running.append((instance, hold, rnd.randrange(tokens + 1)))
                if rnd.random() < 0.7:
                    await end(*running.pop())
        await asyncio.gather(*beside)

    gateway.now += 60
    for instance in gateway.instances:
        instance.find_redis()
        instance.postgres, instance.while_read = True, None
    for call in running:
        await end(*call)
    for instance in gateway.instances:
        await instance.hand_in()
    for instance in gateway.instances:
        await instance.call(0, NO_LIMITS)
        assert instance.quota._local.unsynced() == []
    assert await gateway.counted() == (used, used), f"seed {seed}"


@pytest.mark.parametrize("block", range(6))
async def test_however_outages_losses_and_hand_ins_fall_the_count_ends_at_what_was_used(one_clock, block):
    for seed in range(block * 10, (block + 1) * 10):
        await play(one_clock, seed)


async def test_sums_that_are_too_slow_at_times_can_only_make_the_count_too_high(one_clock):
    # Tokens are then added to a counter that may have them. Never left out: that would let calls past the limit.
    for seed in range(40):
        gateway, rnd, used = one_clock, random.Random(seed), 0
        await gateway.lose()
        gateway.__init__(gateway.redis)
        for _ in range(40):
            gateway.now += 40
            instance = rnd.choice(gateway.instances)
            instance.sum_fails = rnd.choice((None, TokenSumTooSlow("stopped")))
            match rnd.randrange(4):
                case 0:
                    instance.find_redis() if instance.cut_off else instance.lose_redis()
                case 1 if not instance.cut_off:
                    await instance.hand_in()
                case _:
                    tokens = rnd.randrange(1, 50)
                    assert (await instance.call(tokens, NO_LIMITS)).allowed
                    used += tokens
        for instance in gateway.instances:
            instance.find_redis()
            await instance.hand_in()
        assert min(await gateway.counted()) >= used, f"seed {seed}"
