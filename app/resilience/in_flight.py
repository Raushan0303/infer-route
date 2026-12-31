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

And one rule keeps what the calls wait for from being the whole of it
(ROUTE-B1, SHARE-N3, SHARE-N6): a chat provider's account, a tool server or
the embeddings API that hangs keeps each call it gets for as long as a call
may wait, and those took every place. No backend may hold more than a share
of the places, INFERROUTE_PROVIDER_IN_FLIGHT_SHARE: three quarters. One that
looks hung may hold that share only of the places no other backend's call
holds, which is 3 times as many as are free. So each that hangs leaves some,
however many do, and those that answer have them all:

    backends that hang          1     2     3     4
    places each of them holds   360   206   144   111
    places left for the others  120   68    48    36

(of 512, whose last 32 are for quiet tenants, on top of these). That is where
it settles. When a second one hangs later, the first still has its 360 until
those calls have ended, and 30 are left until then.

Busy is not hung. Held to 3 times what is free, two healthy providers with
230 calls each were refused calls the gateway had places for. A backend looks
hung once it has taken many calls since it last answered (UNANSWERED_CALLS)
and that was a moment ago (SILENT_FOR_S). Both, because either alone is wrong
of a healthy one: a slow tool with one call out is silent for long, and a
burst is all out before the first of its replies is in. One that never
answered was always silent, so a cold burst counts as a hang until its first
reply. That holds the burst alone. What it has is not taken off the share of
those that answer: a tool idle until then, sent 30 slow calls, looked hung,
and cut a busy provider's calls (the share leaves a quarter of the places
anyway). A backend that answers some calls and hangs the rest does not look
hung: its share of all the places is what holds it.

The counts are this process's. Several gateway processes each hold a tenant
to its limit, so a tenant can have that many calls in flight on each.
"""
import math
import time
from collections import Counter
from collections.abc import Callable, Iterable
from contextvars import ContextVar
from dataclasses import dataclass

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

# When a backend looks hung. It has taken this part of the places since its last answer: 30 of the 480 a busy tenant's
# calls may fill. And the answer is this long ago. The longer, the more calls a backend that stops answering takes
# before the rule holds it: two that stop together, at 100 calls a second between them, take 100 in a second, and
# would have every place in five.
# Default taken 2026-12-28, owner to confirm: 1/16 and 1 s.
UNANSWERED_CALLS = 1 / 16
SILENT_FOR_S = 1.0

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

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._counts: dict[str, int] = {}
        self._total = 0
        self._at_backend: Counter[str] = Counter()  # of them, those that wait for a backend, by which
        self._since_answer: Counter[str] = Counter()  # calls a backend has taken since it last answered
        self._answered_at: dict[str, float] = {}
        self._clock = clock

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
        if self._total >= self.ceiling_for(scopes, max_total):
            return GATEWAY
        for scope, _ in scopes:
            self._counts[scope] = self.count(scope) + 1
        self._total += 1
        return None

    def ceiling_for(self, scopes: list[tuple[str, int]], max_total: int) -> int:
        """How many calls may be in flight once this caller's next one is: fewer for a tenant that has some."""
        busy = bool(scopes) and self.count(scopes[0][0]) >= QUIET_BELOW
        return max_total - (newcomer_places(max_total) if busy else 0)

    def enter_backend(self, backend: str) -> Callable[[], None]:
        """Count a call that goes to `backend`; what comes back says it has left."""
        self._at_backend[backend] += 1
        self._since_answer[backend] += 1

        def leave() -> None:
            self._at_backend[backend] -= 1
            if not self._at_backend[backend]:
                del self._at_backend[backend], self._since_answer[backend]
                self._answered_at.pop(backend, None)

        return leave

    def backend_answered(self, backend: str) -> None:
        """`backend` itself said something: a reply, a part of one, or an error of its own."""
        if backend in self._at_backend:  # nothing is kept of one without calls
            self._since_answer[backend] = 0
            self._answered_at[backend] = self._clock()

    def looks_hung(self, backend: str, ceiling: int) -> bool:
        """Whether `backend` has taken many calls since it last answered, and that was a moment ago or never."""
        if self._since_answer[backend] < ceiling * UNANSWERED_CALLS:
            return False
        return self._clock() - self._answered_at.get(backend, -math.inf) >= SILENT_FOR_S

    def backend_full(self, backend: str, ceiling: int, *, alone: bool) -> bool:
        """Whether `backend` has all the calls it may have: a share of `ceiling` places, or, when it looks hung, of
        those that no other backend's call holds.

        Only calls at a backend count: one on its way there is not what makes
        a gateway full, and a wave of calls that arrive together would refuse
        each other. `alone`: no other backend could take a call, as far as
        the caller of this knows; for one that looks hung, any that has a
        call could.
        """
        share, held = settings.provider_in_flight_share, self._at_backend[backend]
        elsewhere = self._at_backend.total() - held if self.looks_hung(backend, ceiling) else 0
        if share == 1 or (alone and not elsewhere):
            return False
        return held >= share * (ceiling - elsewhere)

    def leave(self, scopes: Iterable[tuple[str, int]]) -> None:
        """The call that entered with these scopes has ended."""
        for scope, _ in scopes:
            left = self.count(scope) - 1
            if left > 0:
                self._counts[scope] = left
            else:
                self._counts.pop(scope, None)
        self._total = max(0, self._total - 1)


@dataclass(frozen=True)
class CallInFlight:
    """The call this task serves: where it is counted, and how many calls there may be with it."""

    in_flight: InFlight
    ceiling: int


_this_call: ContextVar[CallInFlight | None] = ContextVar("inferroute_call_in_flight", default=None)


def serve_as(call: CallInFlight) -> None:
    """From here on, this task and those it starts work for `call` (app/gateway/in_flight.py)."""
    _this_call.set(call)


def backend_full(backend: str, *, alone: bool = False) -> bool:
    """InFlight.backend_full() for the call this task serves. Never outside one: a script holds no place."""
    call = _this_call.get()
    return call is not None and call.in_flight.backend_full(backend, call.ceiling, alone=alone)


def enter_backend(backend: str) -> Callable[[], None]:
    """InFlight.enter_backend() for the call this task serves. Ask backend_full() first, with no await between."""
    call = _this_call.get()
    return call.in_flight.enter_backend(backend) if call is not None else lambda: None


def backend_answered(backend: str) -> None:
    """InFlight.backend_answered() for the call this task serves."""
    call = _this_call.get()
    if call is not None:
        call.in_flight.backend_answered(backend)
