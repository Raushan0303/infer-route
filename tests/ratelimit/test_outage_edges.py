"""The limits a process counts by itself while Redis is away, at their edges (Q-03).

app/ratelimit/outage.py keeps token buckets and quota counts in memory during an outage, bounded, and
hands the quota's use back to Redis when it answers again. ci/mutate.py planted bugs that every other
test let through: a fit off by one, a Retry-After rounded down, a count Redis had already taken counted
again, a settle that lost or invented use, and a bound that dropped the wrong entry.
"""
import pytest

from app.ratelimit import outage
from app.ratelimit.outage import LimitsUnavailable, LocalQuotaCounters, LocalTokenBuckets
from tests.fake_clock import FakeClock

KEYS = ("quota:daily:t1:20260615", "quota:monthly:t1:202606")
LIMITS = (1000, 5000)


def test_a_local_bucket_says_to_wait_the_whole_seconds_until_the_call_fits():
    clock = FakeClock()
    buckets = LocalTokenBuckets(clock)
    assert buckets.take("t1", 1, 0.3, 1) == (True, 0, 0)
    # One token at 0.3 a second: 3.33 s away. Retry-After is 4: at 3 it would be refused again.
    assert buckets.take("t1", 1, 0.3, 1) == (False, 0, 4)
    clock.advance(2)  # 0.6 of a token back: the other 0.4 is 1.33 s away
    assert buckets.take("t1", 1, 0.3, 1) == (False, 0, 2)


def test_a_local_quota_fits_a_call_that_exactly_fills_it_and_nothing_at_its_limit():
    counters = LocalQuotaCounters()
    assert counters.reserve(KEYS, 1000, LIMITS).allowed
    fit = counters.reserve(KEYS, 0, LIMITS)
    assert not fit.allowed and fit.used == (1000, 1000)


def test_once_redis_answers_its_count_replaces_what_this_process_counted():
    counters = LocalQuotaCounters()
    counters.reserve(KEYS, 300, LIMITS)  # counted here during an outage
    counters.observe(KEYS[0], 500)  # Redis answered: 500 today, the 300 included once synced
    counters.observe(KEYS[1], 500)
    assert counters.reserve(KEYS, 500, LIMITS).used == (500, 500)  # not 800: counted once


def test_a_local_settle_counts_what_the_call_used_in_place_of_what_it_held():
    counters = LocalQuotaCounters()
    counters.reserve(KEYS, 100, LIMITS)
    counters.settle("t1", KEYS, held=100, used=150, taken_at=0.0)
    assert counters.reserve(KEYS, 0, LIMITS).used == (150, 150)
    assert counters.next_unsynced("t1").tokens == dict.fromkeys(KEYS, 150)  # for Redis, once it answers


def test_a_call_held_before_redis_answered_again_adds_only_its_use_beyond_the_hold():
    counters = LocalQuotaCounters()
    counters.reserve(KEYS, 100, LIMITS)  # held during the outage
    counters.observe(KEYS[0], 500)  # Redis answered: this process starts again from Redis's count
    counters.observe(KEYS[1], 500)
    counters.settle("t1", KEYS, held=100, used=100, taken_at=0.0)  # the call used what it held: nothing to add
    assert counters.reserve(KEYS, 0, LIMITS).used == (500, 500)


@pytest.mark.parametrize("used, unsynced", [(0, None), (1, dict.fromkeys(KEYS, 1))])
def test_only_use_is_kept_for_redis(used, unsynced):
    counters = LocalQuotaCounters()
    counters.reserve(KEYS, 10, LIMITS)
    counters.settle("t1", KEYS, held=10, used=used, taken_at=0.0)
    use = counters.next_unsynced("t1")
    assert (use and use.tokens) == unsynced


def test_use_on_its_way_to_redis_stays_the_same_until_redis_has_it():
    # Under one ID, so that Redis adds it once: use that comes in meanwhile goes after it, under its own.
    counters = LocalQuotaCounters()
    counters.settle("t1", KEYS, held=10, used=10, taken_at=0.0)
    first = counters.next_unsynced("t1")
    counters.settle("t1", KEYS, held=5, used=5, taken_at=0.0)
    assert counters.next_unsynced("t1") == first and first.tokens == dict.fromkeys(KEYS, 10)
    counters.synced("t1", first)
    second = counters.next_unsynced("t1")
    assert second.tokens == dict.fromkeys(KEYS, 5) and second.id != first.id
    counters.synced("t1", first)  # another call's answer for the first: the second is still on its way
    assert counters.next_unsynced("t1") == second
    counters.synced("t1", second)
    assert counters.next_unsynced("t1") is None


def test_an_outages_use_began_with_the_first_hold_it_counts():
    # Whichever call ended first: a counter rebuilt from usage_log since then may have any of their rows.
    counters = LocalQuotaCounters()
    for taken_at in (20.0, 10.0, 30.0):
        counters.settle("t1", KEYS, held=5, used=5, taken_at=taken_at)
    use = counters.next_unsynced("t1")
    assert use.began_at == 10.0 and use.tokens == dict.fromkeys(KEYS, 15)


def test_the_entries_kept_are_the_most_recently_used(monkeypatch):
    monkeypatch.setattr(outage, "_MAX_LOCAL_ENTRIES", 2)
    clock = FakeClock()
    buckets = LocalTokenBuckets(clock)
    for key in ("a", "b"):
        buckets.take(key, 2, 0.001, 1)  # each bucket: one of two tokens left
    assert buckets.take("a", 2, 0.001, 1)[0]  # "a" used again: now the most recent, and empty
    buckets.take("c", 2, 0.001, 1)  # a third: the least recently used ("b") goes
    assert buckets.take("a", 2, 0.001, 1)[0] is False  # "a" was kept, still empty
    assert buckets.take("b", 2, 0.001, 1) == (True, 1, 0)  # "b" was forgotten: a full bucket again


def test_a_bound_of_two_keeps_two(monkeypatch):
    monkeypatch.setattr(outage, "_MAX_LOCAL_ENTRIES", 2)
    buckets = LocalTokenBuckets(FakeClock())
    buckets.take("a", 1, 0.001, 1)
    buckets.take("b", 1, 0.001, 1)
    assert buckets.take("a", 1, 0.001, 1)[0] is False  # still known: still empty


def test_the_outage_error_names_the_limit_it_could_not_check():
    error = LimitsUnavailable("budget", 3)
    assert (str(error), error.limit, error.retry_after_s) == ("the budget store is unavailable", "budget", 3)
