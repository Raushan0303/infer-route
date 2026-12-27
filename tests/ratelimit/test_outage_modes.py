"""What rate limits and token quotas do while Redis cannot be asked: count in this process, or refuse.

At abdea11 both let every call through uncounted (SEC-G2): probe_hung.py
sent three calls at rpm=1 and three of 100 tokens at a 1-token quota with
Redis down, and all six went through. Now the rate limit counts in the
process (the default) and the token quota refuses with a 503
limits_unavailable and a Retry-After (the default); a plan may choose either
for each (rate_limit_on_outage, quota_on_outage).
"""
from dataclasses import replace

import fakeredis
import pytest

from app.auth.keys import Limits
from app.ratelimit import outage
from app.ratelimit.outage import LimitsUnavailable, LocalQuotaCounters, LocalTokenBuckets, outage_mode
from app.ratelimit.quota import QuotaEnforcer
from app.ratelimit.token_bucket import BucketSize, TokenBucketRateLimiter


class Switchable:
    """A fakeredis whose scripts and pipelines fail while `down`: Redis going away and coming back."""

    def __init__(self):
        self.redis = fakeredis.FakeAsyncRedis(decode_responses=True)
        self.down = False

    def register_script(self, source):
        script = self.redis.register_script(source)

        async def run(**kwargs):
            if self.down:
                raise ConnectionError("Redis is away")
            return await script(**kwargs)
        return run

    def pipeline(self, *args, **kwargs):
        if self.down:
            raise ConnectionError("Redis is away")
        return self.redis.pipeline(*args, **kwargs)

    async def ping(self):
        if self.down:
            raise ConnectionError("Redis is away")

    async def mget(self, keys):
        if self.down:
            raise ConnectionError("Redis is away")
        return await self.redis.mget(keys)


ONE_PER_HOUR = BucketSize(capacity=1, refill_per_s=1 / 3600)


@pytest.mark.asyncio
async def test_a_rate_limit_counts_in_the_process_while_redis_is_away():
    store = Switchable()
    store.down = True
    limiter = TokenBucketRateLimiter(store)
    results = [await limiter.check("t-away", size=ONE_PER_HOUR) for _ in range(3)]
    assert [r.allowed for r in results] == [True, False, False]
    assert results[1].retry_after > 0 and all(r.counted_locally for r in results)


@pytest.mark.asyncio
async def test_a_plan_may_have_its_rate_limit_refuse_instead():
    store = Switchable()
    store.down = True
    with pytest.raises(LimitsUnavailable) as refused:
        await TokenBucketRateLimiter(store).check("t-away", size=ONE_PER_HOUR, on_outage="closed")
    assert refused.value.retry_after_s == 1


@pytest.mark.asyncio
async def test_a_token_quota_refuses_while_redis_is_away_by_default():
    store = Switchable()
    store.down = True
    with pytest.raises(LimitsUnavailable):
        await QuotaEnforcer(store).reserve("t-away", 100, daily_limit=1, monthly_limit=1)


@pytest.mark.asyncio
async def test_a_quota_counted_locally_starts_from_what_redis_last_said_and_hands_its_use_back():
    store = Switchable()
    quota = QuotaEnforcer(store)
    limits = {"daily_limit": 1000, "monthly_limit": 10_000}
    _, hold = await quota.reserve("t-local", 700, **limits)
    await hold.settle(700)  # Redis counts 700 of the day's 1,000

    store.down = True
    result, hold = await quota.reserve("t-local", 200, **limits, on_outage="local")
    assert result.allowed and hold.local  # 900 of 1,000
    result, refused = await quota.reserve("t-local", 200, **limits, on_outage="local")
    assert not result.allowed and refused is None  # 1,100 would pass the day's limit
    assert result.daily_remaining == 100
    await hold.settle(150)  # used less than it held

    store.down = False
    _, hold = await quota.reserve("t-local", 10, **limits)
    await hold.settle(10)
    assert await quota.used("t-local") == (860, 860)  # 700 + 150 + 10, the 150 still this process's own count
    refused, _ = await quota.reserve("t-local", 150, **limits)
    assert not refused.allowed and refused.daily_remaining == 140
    await quota._hand_in_outage_use()
    assert await store.redis.mget(quota._period("t-local").counters) == ["860", "860"]  # now Redis has them
    assert await quota.used("t-local") == (860, 860)


@pytest.mark.asyncio
async def test_use_counted_locally_is_handed_in_by_itself_once_redis_answers():
    # No call of the tenant is needed: its next ones may all go to other instances.
    store = Switchable()
    quota = QuotaEnforcer(store)
    waits = []

    async def sleep(seconds):
        waits.append(seconds)
        store.down = len(waits) < 3

    quota.outage_use._sleep = sleep
    store.down = True
    for used in (100, 50):
        _, hold = await quota.reserve("t-retry", 200, daily_limit=1000, monthly_limit=10_000, on_outage="local")
        await hold.settle(used)
    assert len(quota.outage_use) == 1  # one hand-in, for every scope's use
    await quota.outage_use._worker
    assert waits == [1.0, 1, 1]
    assert await store.redis.mget(quota._period("t-retry").counters) == ["150", "150"]

    store.down = True  # and the next outage's use is handed in as well
    _, hold = await quota.reserve("t-retry", 5, daily_limit=1000, monthly_limit=10_000, on_outage="local")
    await hold.settle(5)
    await quota.outage_use._worker
    assert await store.redis.mget(quota._period("t-retry").counters) == ["155", "155"]


@pytest.mark.asyncio
async def test_a_call_that_used_nothing_during_an_outage_has_nothing_to_hand_in():
    store = Switchable()
    quota = QuotaEnforcer(store)
    store.down = True
    _, hold = await quota.reserve("t-none", 10, daily_limit=1000, monthly_limit=10_000, on_outage="local")
    await hold.release()
    assert len(quota.outage_use) == 0


@pytest.mark.asyncio
async def test_an_outage_across_midnight_hands_the_past_days_use_back_too():
    # The use of a call held before midnight is in that day's counter: it used to stay in the process,
    # as only the counters of the next call's own day and month were synced (SK7-03).
    store = Switchable()
    quota = QuotaEnforcer(store)
    store.down = True
    _, hold = await quota.reserve("t-midnight", 100, daily_limit=1000, monthly_limit=10_000, on_outage="local")
    yesterday = "quota:daily:t-midnight:20000101"
    hold.period = replace(hold.period, daily_key=yesterday)
    await hold.settle(100)
    store.down = False
    await quota._hand_in_outage_use()
    assert await store.redis.get(yesterday) == "100"
    assert 0 < await store.redis.ttl(yesterday) <= 2 * 86_400


def test_use_counted_locally_is_kept_for_the_most_recent_scopes_only(monkeypatch):
    monkeypatch.setattr(outage, "_MAX_LOCAL_ENTRIES", 10)
    counters = LocalQuotaCounters()
    for i in range(50):
        counters.settle(f"t{i}", (f"d{i}", f"m{i}"), 10, 7, builds=("b", "b"))
    kept = dict(counters.unsynced())
    assert set(kept) == {f"t{i}" for i in range(40, 50)}  # the least recent went first: memory stays bounded
    assert {key: use.tokens for key, use in kept["t49"].items()} == {"d49": 7, "m49": 7}


@pytest.mark.asyncio
async def test_a_locally_counted_quota_still_refuses_a_call_larger_than_its_limit_with_a_400_reason():
    store = Switchable()
    store.down = True
    result, hold = await QuotaEnforcer(store).reserve("t-big", 5000, daily_limit=1000, monthly_limit=10_000,
                                                      on_outage="local")
    assert not result.allowed and result.exceeds_limit and hold is None


def test_local_buckets_refill_as_the_script_does():
    clock = [100.0]
    buckets = LocalTokenBuckets(clock=lambda: clock[0])
    assert buckets.take("k", 2, 1.0, 1) == (True, 1, 0)
    assert buckets.take("k", 2, 1.0, 1) == (True, 0, 0)
    assert buckets.take("k", 2, 1.0, 1) == (False, 0, 1)
    clock[0] += 1.0
    assert buckets.take("k", 2, 1.0, 1)[0]


def test_a_local_count_never_drops_below_zero():
    counters = LocalQuotaCounters()
    counters.observe("d", 50, "b")
    assert counters.reserve(("d", "m"), 10, (100, 100)).allowed
    counters.observe("d", 60, "b")  # Redis answered again, its count includes nothing of the hold above
    counters.settle("t", ("d", "m"), 10, 0, builds=("b", "b"))
    assert counters.reserve(("d", "m"), 40, (100, 100)).used == (60, 0)  # not 50: the -10 is not kept


def test_a_keys_choice_comes_before_its_tenants_and_the_setting_last():
    key, tenant = Limits(quota_on_outage="local"), Limits(quota_on_outage="closed")
    assert outage_mode("quota_on_outage", "closed", key, tenant) == "local"
    assert outage_mode("quota_on_outage", "closed", Limits(), tenant) == "closed"
    assert outage_mode("rate_limit_on_outage", None, Limits(), Limits()) is None  # the setting decides


def test_a_plan_names_its_outage_choice_or_is_refused():
    assert Limits.from_dict({"rate_limit_on_outage": "closed", "quota_on_outage": "local"}).to_dict() == {
        "rate_limit_on_outage": "closed", "quota_on_outage": "local"}
    with pytest.raises(ValueError, match='"local" or "closed"'):
        Limits.from_dict({"quota_on_outage": "open"})


# -- through the gateway ----------------------------------------------------------------------------


def _redis_away(harness) -> None:
    store = Switchable()
    store.down = True
    harness.set_state(rate_limiter=TokenBucketRateLimiter(store), quota_enforcer=QuotaEnforcer(store))


@pytest.fixture
def harness(monkeypatch, tmp_path):
    from tests.gateway.app_harness import Harness
    harness = Harness(monkeypatch, tmp_path)
    yield harness
    harness.restore()


@pytest.mark.asyncio
async def test_a_quota_redis_cannot_check_is_a_503_with_a_retry_after_and_no_call(harness):
    adapter = harness.sonnet()
    harness.keys_mode()
    _redis_away(harness)
    key = await harness.issue("acme")
    r = await harness.chat(key)
    assert r.status_code == 503, r.text
    assert r.json()["error"]["code"] == "limits_unavailable" and r.headers["Retry-After"] == "1"
    assert not adapter.requests


@pytest.mark.asyncio
async def test_a_plan_that_counts_locally_is_served_and_its_limits_hold(harness):
    adapter = harness.sonnet()
    harness.keys_mode()
    _redis_away(harness)
    await harness.keys.set_tenant_limits("acme", Limits(requests_per_minute=2, quota_on_outage="local"))
    key = await harness.issue("acme")
    responses = [await harness.chat(key) for _ in range(3)]
    assert [r.status_code for r in responses] == [200, 200, 429]  # rpm=2, counted in this process
    # What this process's bucket has left is not what the tenant has: no X-RateLimit-Remaining.
    assert all("X-RateLimit-Remaining" not in r.headers for r in responses[:2])
    assert len(adapter.requests) == 2


@pytest.mark.asyncio
async def test_a_plan_whose_rate_limit_refuses_gets_a_503(harness):
    adapter = harness.sonnet()
    harness.keys_mode()
    _redis_away(harness)
    await harness.keys.set_tenant_limits("acme", Limits(rate_limit_on_outage="closed", quota_on_outage="local"))
    r = await harness.chat(await harness.issue("acme"))
    assert r.status_code == 503 and r.json()["error"]["code"] == "limits_unavailable"
    assert not adapter.requests


@pytest.mark.asyncio
async def test_a_model_nobody_serves_is_still_a_404_while_the_quota_cannot_be_checked(harness):
    harness.sonnet()
    harness.keys_mode()
    _redis_away(harness)
    r = await harness.chat(await harness.issue("acme"), model="no-such-model")
    assert r.status_code == 404 and r.json()["error"]["code"] == "model_not_found"
