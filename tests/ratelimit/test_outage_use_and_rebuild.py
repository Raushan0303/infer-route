"""Several gateway instances after an outage: the tokens each counted for itself, and usage_log, which has them too (SK-MONEY-9).

The first instance back rebuilt a lost counter from usage_log, rows of the
others included; then each of the others added its tokens on top. A tenant at
900 tokens read as 1,800, and was refused until the day or the month ended.
Each enforcer here is one instance; they share a Redis and a usage_log.
"""
import random

import pytest

from app.budget.reset import TokenCounter, plan_reset
from app.ratelimit.quota import QuotaEnforcer, quota_counters
from tests.budget.test_lost_replies import LateRedis

pytestmark = pytest.mark.asyncio

LIMITS = {"daily_limit": 2000, "monthly_limit": 100_000}


class Instances:
    def __init__(self, redis):
        self.redis = redis
        self.logged = 0
        self.log_error: Exception | None = None
        self.while_read = None  # what happens once, while usage_log is read
        self.links = [LateRedis(redis) for _ in range(3)]
        self.now = 1000.0
        self.a, self.b, self.c = (QuotaEnforcer(link, token_log=self.token_log, clock=lambda: self.now)
                                  for link in self.links)

    async def token_log(self, tenant_id, key_id, since) -> int:
        if self.log_error is not None:
            raise self.log_error
        logged = self.logged
        if self.while_read is not None:
            while_read, self.while_read = self.while_read, None
            await while_read()
        return logged

    def cut_off(self, *instances) -> None:
        for quota, link in zip((self.a, self.b, self.c), self.links, strict=True):
            link.refuse = ConnectionError("down") if quota in instances else None

    async def call(self, quota, tokens: int, *, logged: bool = True):
        result, hold = await quota.reserve("t1", tokens, **LIMITS, on_outage="local")
        await hold.settle(tokens)
        self.logged += tokens if logged else 0
        return result

    async def lose_everything(self) -> None:
        if keys := await self.redis.keys("quota:*:t1:*"):
            await self.redis.delete(*keys)

    async def used(self) -> tuple[int, int]:
        day, month = await self.redis.mget(self.a._period("t1").counters)
        return int(day), int(month)


@pytest.fixture
def gateway(redis) -> Instances:
    return Instances(redis)


async def test_what_each_instance_counted_is_counted_once_after_redis_comes_back_empty(gateway):
    await gateway.call(gateway.a, 1)
    gateway.cut_off(gateway.a, gateway.b, gateway.c)
    for quota in (gateway.a, gateway.b, gateway.c):
        await gateway.call(quota, 300)
    await gateway.lose_everything()
    gateway.cut_off()
    for quota in (gateway.a, gateway.b, gateway.c):
        await gateway.call(quota, 0)
        assert await gateway.used() == (901, 901)


async def test_an_instance_cut_off_alone_adds_nothing_another_read_from_the_log(gateway):
    gateway.cut_off(gateway.b)
    await gateway.call(gateway.b, 900)
    await gateway.call(gateway.a, 0)  # a tenant new to this Redis: rebuilt
    gateway.cut_off()
    assert (await gateway.call(gateway.b, 500)).allowed
    assert await gateway.used() == (1400, 1400)


async def test_calls_on_both_sides_of_the_rebuild_are_each_counted_once(gateway):
    gateway.cut_off(gateway.b)
    await gateway.call(gateway.b, 100)
    await gateway.call(gateway.a, 10)  # rebuilds it with the first 100
    await gateway.call(gateway.b, 200)  # after it: in no counter yet
    gateway.cut_off()
    await gateway.call(gateway.b, 0)
    assert await gateway.used() == (310, 310)


async def test_a_call_still_running_when_the_counter_was_rebuilt_is_counted_once(gateway):
    gateway.cut_off(gateway.b)
    _, hold = await gateway.b.reserve("t1", 500, **LIMITS, on_outage="local")
    await gateway.call(gateway.a, 10)
    gateway.cut_off()
    await hold.settle(300)
    gateway.logged += 300
    await gateway.call(gateway.b, 0)
    assert await gateway.used() == (310, 310)


async def test_redis_that_kept_its_counters_gets_every_instances_use(gateway):
    # Not from the log: what a call was charged with no answer from its provider is in the counter alone.
    await gateway.call(gateway.a, 1)
    await gateway.call(gateway.a, 50, logged=False)
    gateway.now += 60
    for name in gateway.a._period("t1").counters:  # rebuilt well before the outage
        await rebuilt_ago(gateway, name, seconds=30)
    gateway.cut_off(gateway.a, gateway.b)
    await gateway.call(gateway.a, 100)
    await gateway.call(gateway.b, 900)
    gateway.now += 10
    gateway.cut_off()
    for quota in (gateway.a, gateway.b):
        await gateway.call(quota, 0)
    assert await gateway.used() == (1051, 1051)


async def rebuilt_ago(gateway, counter: str, *, seconds: int) -> None:
    epoch = "quota:daily:t1:epoch"
    was = int(await gateway.redis.hget(epoch, f"{counter}|rebuilt"))
    await gateway.redis.hset(epoch, f"{counter}|rebuilt", was - seconds * 1000)


async def test_the_uses_age_is_what_says_it_began_before_the_rebuild(gateway):
    gateway.cut_off(gateway.b)
    await gateway.call(gateway.b, 900)
    await gateway.call(gateway.a, 0)
    for counter in gateway.a._period("t1").counters:
        await rebuilt_ago(gateway, counter, seconds=30)
    gateway.now += 40  # 40 s ago for the use, 30 s ago for the rebuild
    gateway.cut_off()
    await gateway.call(gateway.b, 0)
    assert await gateway.used() == (900, 900)


async def test_use_that_arrives_while_another_instance_reads_the_log_is_not_added_to_it(gateway):
    # It would pass for a call that settled meanwhile and whose row is still on its way.
    gateway.cut_off(gateway.b)
    await gateway.call(gateway.b, 900)
    gateway.links[1].refuse = None
    gateway.while_read = lambda: gateway.b._sync_local("t1")
    await gateway.call(gateway.a, 0)
    assert await gateway.used() == (900, 900)


async def test_rows_still_in_an_instances_outbox_are_counted_at_its_own_next_call(gateway):
    gateway.cut_off(gateway.b)
    await gateway.call(gateway.b, 900, logged=False)
    await gateway.call(gateway.a, 100)  # rebuilt without them
    assert await gateway.used() == (100, 100)
    gateway.cut_off()
    gateway.logged += 900  # written before its rebuild reads the log (WaitingRows)
    await gateway.call(gateway.b, 0)
    assert await gateway.used() == (1000, 1000)


async def test_with_no_log_to_read_the_use_is_added_to_what_redis_has(gateway):
    gateway.log_error = ConnectionRefusedError("Postgres is away")
    gateway.cut_off(gateway.a, gateway.b)
    for quota in (gateway.a, gateway.b):
        await gateway.call(quota, 700)
    gateway.cut_off()
    for quota in (gateway.a, gateway.b):
        await gateway.call(quota, 0)
    assert await gateway.used() == (1400, 1400)
    gateway.log_error, gateway.now = None, gateway.now + 30
    await gateway.call(gateway.a, 0)
    assert await gateway.used() == (1400, 1400)


async def test_a_reset_during_an_outage_is_not_added_to_either(gateway):
    # `ledger reset` sets the counter from the log too.
    await gateway.call(gateway.a, 1)
    for counter in gateway.a._period("t1").counters:
        await rebuilt_ago(gateway, counter, seconds=30)  # so that the reset alone says it came from the log
    gateway.cut_off(gateway.b)
    await gateway.call(gateway.b, 900)

    async def no_wait(seconds):
        pass

    counters = [TokenCounter(gateway.redis, counter, gateway.token_log) for counter in quota_counters("t1", None)]
    for plan in await plan_reset(counters, wait_s=0, sleep=no_wait):
        await plan.apply()
    gateway.cut_off()
    await gateway.call(gateway.b, 0)
    assert await gateway.used() == (901, 901)


async def test_the_record_of_a_rebuild_goes_when_its_counter_does(gateway):
    await gateway.call(gateway.a, 1)
    epoch = "quota:daily:t1:epoch"
    record = await gateway.redis.hgetall(epoch)
    for counter in gateway.a._period("t1").counters:
        assert record[f"{counter}|rebuilt"] == record[counter]
    assert await gateway.redis.ttl(epoch) > 0


@pytest.mark.parametrize("seed", range(40))
async def test_however_outages_losses_and_calls_fall_the_count_ends_at_what_was_used(gateway, seed):
    """Calls on three instances, any of them cut off, Redis losing a counter or everything, in any order.

    An instance's rows from an outage wait in its own outbox until it reads
    the log, or until a batch goes out. A call held in Redis settles while
    Redis answers: one that cannot, and whose hold Redis then loses, is in
    usage_log alone (see "Not covered" in CHANGES).
    """
    rnd = random.Random(seed)
    instances = (gateway.a, gateway.b, gateway.c)
    outbox = dict.fromkeys(instances, 0)
    true, cut, running = 0, set(), []

    def reads_the_log_with_its_own_rows_in(quota):
        async def token_log(tenant_id, key_id, since) -> int:
            gateway.logged, outbox[quota] = gateway.logged + outbox[quota], 0
            return gateway.logged
        return token_log

    async def end(quota, hold, used) -> None:
        nonlocal true
        if not hold.local:
            cut.discard(quota)
            gateway.cut_off(*cut)
        await hold.settle(used)
        true += used
        if quota in cut:
            outbox[quota] += used
        else:
            gateway.logged += used

    for quota in instances:
        quota._token_log = reads_the_log_with_its_own_rows_in(quota)
    for _ in range(60):
        gateway.now += rnd.choice((0, 1, 20))
        quota = rnd.choice(instances)
        match rnd.randrange(8):
            case 0:
                cut ^= {quota}
                gateway.cut_off(*cut)
            case 1:
                await gateway.lose_everything()
            case 2:
                await gateway.redis.delete(rnd.choice(gateway.a._period("t1").counters))
            case 3:
                gateway.logged, outbox[quota] = gateway.logged + outbox[quota], 0
            case 4 if running:
                await end(*running.pop(rnd.randrange(len(running))))
            case _:
                tokens = rnd.randrange(1, 50)
                _, hold = await quota.reserve("t1", tokens, daily_limit=10**9, monthly_limit=10**9, on_outage="local")
                running.append((quota, hold, rnd.randrange(tokens + 1)))
                if rnd.random() < 0.7:
                    await end(*running.pop())
    cut.clear()
    gateway.cut_off()
    for call in running:
        await end(*call)
    for quota in instances:
        _, hold = await quota.reserve("t1", 0, daily_limit=10**9, monthly_limit=10**9, on_outage="closed")
        await hold.settle(0)
    assert await gateway.used() == (true, true)
