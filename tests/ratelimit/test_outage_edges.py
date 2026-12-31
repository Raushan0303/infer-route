"""The limits a process counts by itself while Redis is away, at their edges (Q-03).

app/ratelimit/outage.py keeps token buckets and quota counts in memory during an outage, bounded, and
hands the quota's use back to Redis when it answers again. ci/mutate.py planted bugs that every other
test let through: a fit off by one, a Retry-After rounded down, a count Redis had already taken counted
again, a settle that lost or invented use, and a bound that dropped the wrong entry.
"""
import pytest

from app.ratelimit import outage
from app.ratelimit.outage import IN_DOUBT, LimitsUnavailable, LocalQuotaCounters, LocalTokenBuckets, OutageUse
from tests.fake_clock import FakeClock

KEYS = ("quota:daily:t1:20260615", "quota:monthly:t1:202606")
LIMITS = (1000, 5000)
BUILDS = ("day-1", "month-1")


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
    counters.observe(KEYS[0], 500, "b1")  # Redis answered: 500 today, the 300 included
    counters.observe(KEYS[1], 500, "b1")
    assert counters.reserve(KEYS, 500, LIMITS).used == (500, 500)  # not 800: counted once


def tokens(counters: LocalQuotaCounters, scope: str = "t1") -> dict[str, int]:
    """By counter, what `scope` used here that Redis is not known to have."""
    return {key: use.tokens for key, use in dict(counters.unsynced()).get(scope, {}).items()}


def settle(counters: LocalQuotaCounters, used: int, *, held: int = 0, builds=BUILDS, scope: str = "t1") -> None:
    counters.settle(scope, KEYS, held=held, used=used, builds=builds)


def test_a_local_settle_counts_what_the_call_used_in_place_of_what_it_held():
    counters = LocalQuotaCounters()
    counters.reserve(KEYS, 100, LIMITS)
    settle(counters, 150, held=100)
    assert counters.reserve(KEYS, 0, LIMITS).used == (150, 150)
    assert tokens(counters) == dict.fromkeys(KEYS, 150)  # for Redis, once it answers
    assert counters.kept("t1", KEYS) == (150, 150) and counters.kept("t2", KEYS) == (0, 0)


def test_a_call_held_before_redis_answered_again_adds_only_its_use_beyond_the_hold():
    counters = LocalQuotaCounters()
    counters.reserve(KEYS, 100, LIMITS)  # held during the outage
    counters.observe(KEYS[0], 500, "b1")  # Redis answered: this process starts again from Redis's count
    counters.observe(KEYS[1], 500, "b1")
    settle(counters, 100, held=100)  # the call used what it held: nothing to add
    assert counters.reserve(KEYS, 0, LIMITS).used == (500, 500)


@pytest.mark.parametrize("used, unsynced", [(0, {}), (1, dict.fromkeys(KEYS, 1))])
def test_only_use_is_kept_for_redis(used, unsynced):
    counters = LocalQuotaCounters()
    counters.reserve(KEYS, 10, LIMITS)
    settle(counters, used, held=10)
    assert tokens(counters) == unsynced


def test_use_is_kept_until_redis_has_it_and_what_comes_in_meanwhile_after_it():
    counters = LocalQuotaCounters()
    settle(counters, 10)
    [(scope, sent)] = counters.unsynced()
    counters.sending(scope)
    settle(counters, 5)
    counters.synced(scope, sent)
    assert tokens(counters) == dict.fromkeys(KEYS, 5)
    [(scope, sent)] = counters.unsynced()
    counters.synced(scope, sent)
    assert counters.unsynced() == []


def test_a_single_token_used_past_midnight_while_a_use_is_sent_stays():
    counters = LocalQuotaCounters()
    settle(counters, 10)
    [(scope, sent)] = counters.unsynced()
    past_midnight = ("the-day-after", KEYS[1])
    counters.settle(scope, past_midnight, held=1, used=1, builds=("day-2", "month-1"))
    counters.synced(scope, sent)
    assert tokens(counters) == dict.fromkeys(past_midnight, 1)


def test_a_use_is_of_the_build_its_first_call_saw_and_in_doubt_once_two_differ():
    # A counter of any other build may have the rows of some of its calls.
    counters = LocalQuotaCounters()
    settle(counters, 5, builds=("day-1", "month-1"))
    settle(counters, 5, builds=("day-1", "month-2"))
    [(_, uses)] = counters.unsynced()
    assert uses == {KEYS[0]: OutageUse(10, "day-1"), KEYS[1]: OutageUse(10, IN_DOUBT)}


def test_a_use_that_was_sent_is_in_doubt_until_redis_answers():
    # It may have been added, and the answer lost: sent again as it was, it would be added twice.
    counters = LocalQuotaCounters()
    settle(counters, 5)
    counters.sending("t1")
    [(_, uses)] = counters.unsynced()
    assert uses == dict.fromkeys(KEYS, OutageUse(5, IN_DOUBT))


def test_a_scope_that_went_while_its_use_was_sent_is_let_be(monkeypatch):
    # So many others came in meanwhile that it was dropped (_MAX_LOCAL_ENTRIES).
    counters = LocalQuotaCounters()
    counters.synced("t1", {KEYS[0]: OutageUse(5, "b")})
    assert counters.unsynced() == []


def test_a_counter_redis_never_answered_for_is_of_no_build():
    counters = LocalQuotaCounters()
    counters.observe(KEYS[0], 5, "b7")
    assert (counters.build(KEYS[0]), counters.build(KEYS[1])) == ("b7", IN_DOUBT)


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
