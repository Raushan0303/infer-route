"""Each tenant's share of a provider account's own rate limit (X-UPSTREAM-RATELIMIT).

Every tenant's calls go out on one provider account, so they share its
rate limit. Each tenant used to have its own limits and nothing added them
up: a few busy tenants, each inside its own, used up the account, and then
every tenant got the provider's 429.

Here a provider account's requests a minute (as this process may use them)
are shared among the tenants using it, weighted by their plans. Four
fifths of the account (the pool) are split among the tenants active in the
last minute; the last fifth is kept for a tenant that has not called yet, so
one that arrives while another uses all it may is still served at once.

- A tenant under its share of the pool is let through while the account
  has room (each tenant may make at least one call a window).
- A tenant over it may borrow what the pool has free: room no tenant uses
  and no active tenant's unused share holds back. A lone tenant can so use
  the whole pool, and a second one still gets its share as room frees up,
  because the first may not borrow the second's.

The account is never asked for more than its limit. The window slides: a call counts for 60 s after it was let through,
unless it is given back because it never reached the provider (give_back).
"""
import math
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

from app.auth.keys import Limits

WINDOW_S = 60.0
NEWCOMER_RESERVE = 0.2  # of the account, kept for tenants with no call in the window

# The routing input (app/gateway/routes.py _routing_headers, never sent
# upstream) that carries the caller's plan weight to the routing service.
WEIGHT_HEADER = "x-fair-share-weight"


@dataclass(frozen=True)
class Place:
    """One call's place in the window: what give_back hands back."""

    tenant: str
    taken_at: float


@dataclass
class _Tenant:
    weight: float
    calls: deque[float] = field(default_factory=deque)  # when each call in the window was let through


class UpstreamShare:
    """One provider account's requests a minute, shared by weight among the tenants using it."""

    def __init__(self, requests_per_minute: int, *, clock: Callable[[], float] = time.monotonic):
        if requests_per_minute < 1:
            raise ValueError("an upstream rate limit is at least 1 request a minute")
        self.capacity = requests_per_minute
        self._clock = clock
        self._tenants: dict[str, _Tenant] = {}

    def take(self, tenant: str, weight: float) -> Place | float:
        """Let one call through (its Place), or the seconds until this tenant may try again."""
        now = self._clock()
        self._expire(now)
        me = self._tenants.get(tenant)
        if me is None:
            me = self._tenants[tenant] = _Tenant(weight)
        me.weight = weight  # the plan may have changed
        used = sum(len(t.calls) for t in self._tenants.values())
        pool = self.capacity * (1 - NEWCOMER_RESERVE)
        total_weight = sum(t.weight for t in self._tenants.values())
        under_share = len(me.calls) + 1 <= max(1.0, pool * me.weight / total_weight)
        if used < self.capacity and (under_share or self._held(pool, total_weight) + 1 <= pool):
            me.calls.append(now)
            return Place(tenant, now)
        if not me.calls:
            del self._tenants[tenant]  # refused with nothing in the window: not active
        return self._wait(now, me, used)

    def give_back(self, place: Place) -> None:
        """A call let through never reached the provider: it no longer counts against the account or the tenant."""
        me = self._tenants.get(place.tenant)
        if me is None or place.taken_at not in me.calls:
            return  # it has left the window already
        me.calls.remove(place.taken_at)  # one of the tenant's calls taken at that time: any is the same
        if not me.calls:
            del self._tenants[place.tenant]

    def _held(self, pool: float, total_weight: float) -> float:
        """The pool's room taken: what each active tenant uses, or its share when it uses less."""
        return sum(max(len(t.calls), pool * t.weight / total_weight) for t in self._tenants.values())

    def _wait(self, now: float, me: _Tenant, used: int) -> float:
        # The tenant's own oldest call leaving the window gives it room under
        # its share; when the account is full, the oldest call of all does.
        oldest = me.calls[0] if me.calls and used < self.capacity else min(
            t.calls[0] for t in self._tenants.values() if t.calls)
        return max(1.0, math.ceil(oldest + WINDOW_S - now))

    def _expire(self, now: float) -> None:
        for name in list(self._tenants):
            calls = self._tenants[name].calls
            while calls and calls[0] <= now - WINDOW_S:
                calls.popleft()
            if not calls:
                del self._tenants[name]


def plan_weight(limits: Limits, default_rate: float) -> float:
    """A plan's weight in a shared upstream limit: its own rate limit (`default_rate` a minute when it sets none)."""
    return float(limits.requests_per_minute or default_rate)


def parse_upstream_limits(setting: str) -> dict[str, int]:
    """"anthropic=4000,openai=5000" -> {"anthropic": 4000, "openai": 5000}; a malformed entry is a ValueError."""
    limits: dict[str, int] = {}
    for entry in (part.strip() for part in setting.split(",")):
        if not entry:
            continue
        provider, sep, value = entry.partition("=")
        if not sep or not provider.strip() or not value.strip().isdigit() or int(value) < 1:
            raise ValueError(f"INFERROUTE_UPSTREAM_REQUESTS_PER_MINUTE: {entry!r} is not provider=requests_a_minute")
        limits[provider.strip()] = int(value)
    return limits
