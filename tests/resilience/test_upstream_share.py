"""Each tenant's share of a provider account's rate limit, with borrowing (X-UPSTREAM-RATELIMIT)."""
import pytest

from app.auth.keys import Limits
from app.resilience.upstream_share import Place, UpstreamShare, parse_upstream_limits, plan_weight


class Clock:
    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now


def _let_through(share: UpstreamShare, tenant: str, calls: int, weight: float = 1.0) -> int:
    return sum(isinstance(share.take(tenant, weight), Place) for _ in range(calls))


def test_a_lone_tenant_borrows_the_pool_and_a_newcomer_is_still_served():
    share = UpstreamShare(10, clock=Clock())
    assert _let_through(share, "a", 20) == 8  # the pool: four fifths of the account
    assert isinstance(share.take("b", 1.0), Place)  # the fifth kept for a tenant that has not called


def test_a_borrower_may_not_take_an_active_tenants_unused_share():
    share = UpstreamShare(10, clock=Clock())
    assert isinstance(share.take("b", 1.0), Place)
    assert _let_through(share, "a", 20) == 4  # its half of the pool of 8
    assert _let_through(share, "b", 20) == 3  # the rest of its own half
    assert isinstance(share.take("c", 1.0), Place)  # the fifth kept back still serves a newcomer


def test_shares_follow_the_plans_weights():
    share = UpstreamShare(100, clock=Clock())
    assert isinstance(share.take("big", 3.0), Place)
    assert isinstance(share.take("small", 1.0), Place)
    assert _let_through(share, "small", 100) == 19  # a quarter of the pool of 80, one already used
    assert _let_through(share, "big", 100, weight=3.0) == 59  # three quarters, one already used


def test_the_account_is_never_asked_for_more_than_its_limit():
    share = UpstreamShare(10, clock=Clock())
    let = sum(_let_through(share, tenant, 5) for tenant in "abcdefgh")
    assert let == 10


def test_a_refusal_says_when_room_frees_and_the_window_slides():
    clock = Clock()
    share = UpstreamShare(5, clock=clock)
    assert _let_through(share, "a", 4) == 4
    clock.now += 20
    wait = share.take("a", 1.0)
    assert wait == 40  # its first call leaves the window 60 s after it went out
    clock.now += 40
    assert isinstance(share.take("a", 1.0), Place)


def test_a_call_given_back_frees_its_place_at_once():
    """A call that never reached the provider (a full pool, no connection) used none of the account."""
    clock = Clock()
    share = UpstreamShare(5, clock=clock)
    places = [share.take("a", 1.0) for _ in range(4)]
    clock.now += 1
    assert not isinstance(share.take("a", 1.0), Place)
    share.give_back(places[2])
    assert isinstance(share.take("a", 1.0), Place)
    assert not isinstance(share.take("a", 1.0), Place)


def test_giving_back_a_place_that_left_the_window_changes_nothing():
    clock = Clock()
    share = UpstreamShare(5, clock=clock)
    old = share.take("a", 1.0)
    clock.now += 61
    assert _let_through(share, "a", 4) == 4
    share.give_back(old)
    assert _let_through(share, "a", 1) == 0  # still four of its share's four in the window


def test_plan_weight_and_the_setting():
    assert plan_weight(Limits(requests_per_minute=60), 600) == 60
    assert plan_weight(Limits(), 600) == 600
    assert parse_upstream_limits(" anthropic=4000, openai=50 ,") == {"anthropic": 4000, "openai": 50}
    for bad in ("anthropic", "anthropic=0", "=5", "anthropic=lots"):
        with pytest.raises(ValueError):
            parse_upstream_limits(bad)
