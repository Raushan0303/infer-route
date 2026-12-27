"""Calls in flight: each tenant's share of the gateway, and the gateway's own ceiling (SEC-G1, RR-4, PERF-02).

The only cap used to be 50 attempts in flight for the whole process, so one
tenant running 50 slow agent steps got every other tenant a 503 that said
"all circuit breakers open". Now each tenant has its own limit, from its
plan, refused with a 429 that says so; and the process has a much larger
ceiling for every tenant together, refused with a 503 of its own
(gateway_overloaded), which protects the gateway, not one tenant from
another.

Two rules keep one tenant from being the whole of that ceiling (PERF-N2). A
limit scaled from a plan's rate stops at INFERROUTE_TENANT_IN_FLIGHT_SHARE of
it, and the last places (NEWCOMER_PLACES) are for tenants with at most one
call in flight: several large plans together, or one that asks for
everything, leave a quiet tenant its place.

The counts are this process's. Several gateway processes each hold a tenant
to its limit, so a tenant can have that many calls in flight on each.
"""
import math
from collections.abc import Callable, Iterable

from app.auth.keys import Limits
from app.core.config import settings

# One call in flight for every this many requests a minute the plan allows:
# at the plan's full rate, calls lasting 3 s each fill it (in flight = rate
# x duration). The default plan's 600 a minute gets 30; an agent run makes one
# call at a time, so that is 30 agent runs at once.
REQUESTS_PER_MINUTE_PER_CALL_IN_FLIGHT = 20
MIN_TENANT_IN_FLIGHT = 2
# Of the process's ceiling, the part kept for tenants with fewer than QUIET_BELOW calls in flight: 32 of the
# default 512, so 32 quiet tenants at once find a place on a gateway the busy ones have filled. Under 16 it is
# none. Below 2, not none: a call's place comes back a moment after its answer, so a tenant that makes one call
# after another often has the last one's place still when it sends the next, and would get a 503 for it.
NEWCOMER_PLACES = 1 / 16
QUIET_BELOW = 2

GATEWAY = "*"  # the key of the process-wide count in a refusal


class CallPlace:
    """One call's place in the counts, given back once, by the last part of the call still using it.

    The response holds it first. A stream whose client left holds it too,
    until the provider's stream ends (app/gateway/streaming.py): the provider
    is still writing for this tenant, over one of the gateway's connections.
    """

    def __init__(self, give_back: Callable[[], None]):
        self._give_back = give_back
        self._holders = 1

    def hold(self) -> None:
        """One more part of the call needs the place. Call it while another still holds it."""
        self._holders += 1

    def release(self) -> None:
        """This part of the call is over; the last one to say so gives the place back."""
        self._holders -= 1
        if self._holders == 0:
            self._give_back()


def default_requests_per_minute() -> float:
    """The rate a plan without one gets: the default token bucket's refill."""
    return settings.rate_limit_refill_rate * 60


def tenant_in_flight_limit(limits: Limits, default_rate: float) -> int:
    """The plan's own limit, else one scaled from its rate limit (`default_rate` a minute when it sets none).

    The scaled one stops at tenant_share(). The plan's own does not: somebody
    chose it, and large_plan_warning() told them what it means.
    """
    if limits.max_in_flight is not None:
        return limits.max_in_flight
    rate = limits.requests_per_minute or default_rate
    scaled = math.ceil(rate / REQUESTS_PER_MINUTE_PER_CALL_IN_FLIGHT)
    return max(MIN_TENANT_IN_FLIGHT, min(scaled, tenant_share()))


def tenant_share() -> int:
    """The most calls in flight a tenant gets without asking for them."""
    return int(settings.gateway_max_in_flight * settings.tenant_in_flight_share)


def large_plan_warning(limits: Limits) -> str | None:
    """What to tell the operator whose plan asks for more than tenant_share(); None when it does not."""
    asked = limits.max_in_flight
    if asked is None or asked <= max(MIN_TENANT_IN_FLIGHT, tenant_share()):
        return None
    ceiling = settings.gateway_max_in_flight
    held = min(asked, ceiling - newcomer_places(ceiling))
    return (f"max_in_flight {asked} is more than {tenant_share()}, a tenant's share of the {ceiling} calls one gateway "
            f"process lets in: this tenant can hold {held} of them at once, which leaves {ceiling - held} for every "
            "other tenant together. Lower it, or raise INFERROUTE_GATEWAY_MAX_IN_FLIGHT")


def newcomer_places(max_total: int) -> int:
    return int(max_total * NEWCOMER_PLACES)


class InFlight:
    """Calls in flight in this process: per scope (a tenant, a key with a limit of its own) and in all.

    Only scopes with calls in flight are kept, so the table never holds more
    entries than there are calls. No await runs between the check and the
    count, so two calls cannot both take the last place.
    """

    def __init__(self) -> None:
        self._counts: dict[str, int] = {}
        self._total = 0

    @property
    def total(self) -> int:
        return self._total

    def count(self, scope: str) -> int:
        return self._counts.get(scope, 0)

    def enter(self, scopes: Iterable[tuple[str, int]], max_total: int) -> str | None:
        """Count a call in every scope, or name the first that is full (GATEWAY for the process) and count nothing.

        `scopes` pairs each scope with its limit, the tenant's first. A
        tenant's own limit is checked first: a tenant over it gets its own
        429 even while the gateway is full too. Then the ceiling, which is
        newcomer_places() lower for a tenant with QUIET_BELOW calls in
        flight. The operator has no scope, and is held to the whole ceiling.
        """
        scopes = list(scopes)
        for scope, limit in scopes:
            if self.count(scope) >= limit:
                return scope
        busy = bool(scopes) and self.count(scopes[0][0]) >= QUIET_BELOW
        if self._total >= max_total - (newcomer_places(max_total) if busy else 0):
            return GATEWAY
        for scope, _ in scopes:
            self._counts[scope] = self.count(scope) + 1
        self._total += 1
        return None

    def leave(self, scopes: Iterable[tuple[str, int]]) -> None:
        """The call that entered with these scopes has ended."""
        for scope, _ in scopes:
            left = self.count(scope) - 1
            if left > 0:
                self._counts[scope] = left
            else:
                self._counts.pop(scope, None)
        self._total = max(0, self._total - 1)
