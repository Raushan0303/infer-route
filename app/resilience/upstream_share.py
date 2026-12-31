"""Each tenant's share of a provider account's own rate limit (X-UPSTREAM-RATELIMIT).

Every tenant's calls go out on one provider account, so they share its
rate limit. Each tenant used to have its own limits and nothing added them
up: a few busy tenants, each inside its own, used up the account, and then
every tenant got the provider's 429.

Here a provider account's limit a minute (as this process may use it)
is shared among the tenants using it, weighted by their plans. Four
fifths of the account (the pool) are split among the tenants active in the
last minute; the last fifth is kept for a tenant that has not called yet, so
one that arrives while another uses all it may is still served at once.

- A tenant under its share of the pool is let through while the account
  has room (each tenant may make at least one call a window).
- A tenant over it waits until enough of its own calls have left the window.
  Shares are worked out among the active tenants only, so a lone tenant's is
  the whole pool, and when a second one calls the first's shrinks to make
  room. What an active tenant leaves unused of its share is not lent out.

The account is never asked for more than its limit. The window slides: a call counts for 60 s after it was let through,
unless it is given back because it never reached the provider (give_back).

Provider limits are on tokens as well as requests, and a tenant with large
prompts used up the account's tokens while well inside its share of the
requests (WIRE-R7), as one with long answers does its output tokens. So the
same rules share out the account's input and output tokens a minute
(AccountShare holds all three). A call is counted at the size the budget hold
uses, an upper bound (a token per byte, and the most the answer may have),
while it is out, and at what the provider counted once it has said so (settle).
"""
import logging
import math
import time
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

from app.auth.keys import Limits

logger = logging.getLogger("inferroute")

WINDOW_S = 60.0
NEWCOMER_RESERVE = 0.2  # of the account, kept for tenants with no call in the window

# The routing input (app/gateway/routes.py _routing_headers, never sent
# upstream) that carries the caller's plan weight to the routing service.
WEIGHT_HEADER = "x-fair-share-weight"


@dataclass
class _Call:
    at: float  # when it was let through
    amount: float


@dataclass(frozen=True)
class Place:
    """One call's place in the window: what give_back and settle name it by."""

    tenant: str
    call: _Call


@dataclass
class _Tenant:
    weight: float
    calls: deque[_Call] = field(default_factory=deque)  # in the window, oldest first
    used: float = 0.0  # their amounts together


class UpstreamShare:
    """One limit of a provider account (requests, input or output tokens, a minute), shared by weight among its tenants."""

    def __init__(self, a_minute: int, *, clock: Callable[[], float] = time.monotonic):
        if a_minute < 1:
            raise ValueError("an upstream rate limit is at least 1 a minute")
        self.capacity = a_minute
        self._pool = a_minute * (1 - NEWCOMER_RESERVE)
        self._clock = clock
        self._tenants: dict[str, _Tenant] = {}

    def take(self, tenant: str, weight: float, amount: float = 1) -> Place | float:
        """Let one call of `amount` through (its Place), or the seconds until this tenant may try again.

        A call larger than the pool counts as the whole pool: it waits until
        the account is nearly idle, rather than for ever.
        """
        now = self._clock()
        self._expire(now)
        amount = min(amount, max(1.0, self._pool))
        me = self._tenants.setdefault(tenant, _Tenant(weight))
        me.weight = weight  # the plan may have changed
        over_account = self._used() + amount - self.capacity
        over_share = me.used + amount - self._share(me) if me.calls else 0.0
        if over_account <= 0 and over_share <= 0:
            call = _Call(now, amount)
            me.calls.append(call)
            me.used += amount
            return Place(tenant, call)
        wait = max(self._until_freed([c for t in self._tenants.values() for c in t.calls], over_account, now),
                   self._until_freed(me.calls, over_share, now))
        if not me.calls:
            del self._tenants[tenant]  # refused with nothing in the window: not active
        return wait

    def give_back(self, place: Place) -> None:
        """A call let through never reached the provider: it no longer counts against the account or the tenant."""
        me = self._holding(place)
        if me is None:
            return  # it has left the window already
        me.calls = deque(call for call in me.calls if call is not place.call)
        me.used -= place.call.amount
        if not me.calls:
            del self._tenants[place.tenant]

    def settle(self, place: Place, amount: float) -> None:
        """The provider said what the call came to: that counts from here on, not what it was let through at."""
        me = self._holding(place)
        if me is not None:
            me.used += amount - place.call.amount
            place.call.amount = amount

    def _holding(self, place: Place) -> _Tenant | None:
        """The tenant, while the call is still in its window."""
        me = self._tenants.get(place.tenant)
        return me if me is not None and any(call is place.call for call in me.calls) else None

    def _used(self) -> float:
        return sum(t.used for t in self._tenants.values())

    def _share(self, tenant: _Tenant) -> float:
        return self._pool * tenant.weight / sum(t.weight for t in self._tenants.values())

    @staticmethod
    def _until_freed(calls: Iterable[_Call], needed: float, now: float) -> float:
        """Seconds until enough of `calls` have left the window to free `needed`: whole, and at least 1."""
        leaves_at = now
        for call in sorted(calls, key=lambda c: c.at):
            if needed <= 0:
                break
            needed -= call.amount
            leaves_at = call.at + WINDOW_S
        return float(max(1, math.ceil(leaves_at - now)))

    def _expire(self, now: float) -> None:
        for name in list(self._tenants):
            tenant = self._tenants[name]
            while tenant.calls and tenant.calls[0].at <= now - WINDOW_S:
                tenant.used -= tenant.calls.popleft().amount
            if not tenant.calls:
                del self._tenants[name]


@dataclass(frozen=True)
class AccountPlace:
    """One call's places in each limit its account has."""

    requests: Place | None
    tokens: Place | None  # input tokens
    output_tokens: Place | None = None


@dataclass(frozen=True)
class ShareRefusal:
    limit: str  # which one is used up, for the message
    retry_after_s: float


class AccountShare:
    """A provider account's limits, each shared out: a call needs a place in every one."""

    def __init__(self, requests_per_minute: int | None = None, input_tokens_per_minute: int | None = None,
                 output_tokens_per_minute: int | None = None, *, clock: Callable[[], float] = time.monotonic):
        self._requests, self._tokens, self._output = (
            UpstreamShare(a_minute, clock=clock) if a_minute else None
            for a_minute in (requests_per_minute, input_tokens_per_minute, output_tokens_per_minute))

    def take(self, tenant: str, weight: float, input_tokens: Callable[[], int],
             output_tokens: Callable[[], int] = lambda: 0) -> AccountPlace | ShareRefusal:
        """`input_tokens` is worked out only where the account has a token limit: it reads the whole prompt."""
        taken: list[tuple[UpstreamShare, Place] | None] = []
        for name, share, amount in (("requests", self._requests, lambda: 1),
                                    ("input tokens", self._tokens, input_tokens),
                                    ("output tokens", self._output, output_tokens)):
            place = share.take(tenant, weight, amount()) if share is not None else None
            if isinstance(place, float):
                for given in taken:
                    if given is not None:
                        given[0].give_back(given[1])
                return ShareRefusal(f"{name} a minute", place)
            taken.append(None if share is None or place is None else (share, place))
        return AccountPlace(*(None if given is None else given[1] for given in taken))

    def give_back(self, place: AccountPlace) -> None:
        for share, held in ((self._requests, place.requests), (self._tokens, place.tokens),
                            (self._output, place.output_tokens)):
            if share is not None and held is not None:
                share.give_back(held)

    def settle(self, place: AccountPlace, input_tokens: int | None = None, output_tokens: int | None = None) -> None:
        """What the provider counted; None for what it has not said."""
        for share, held, counted in ((self._tokens, place.tokens, input_tokens),
                                     (self._output, place.output_tokens, output_tokens)):
            if share is not None and held is not None and counted is not None:
                share.settle(held, counted)


def account_shares(requests_setting: str, tokens_setting: str, output_setting: str = "") -> dict[str, AccountShare]:
    """The share of each account any of the settings names."""
    requests = parse_upstream_limits(requests_setting)
    tokens = parse_upstream_limits(tokens_setting, "INFERROUTE_UPSTREAM_INPUT_TOKENS_PER_MINUTE")
    output = parse_upstream_limits(output_setting, "INFERROUTE_UPSTREAM_OUTPUT_TOKENS_PER_MINUTE")
    return {name: AccountShare(requests.get(name), tokens.get(name), output.get(name))
            for name in {*requests, *tokens, *output}}


def warn_of_unshared_accounts(shared: Iterable[str], hosted: Iterable[str], known: Iterable[str]) -> None:
    """At startup: a hosted account no limit is set for, and a limit set for a provider the gateway does not have."""
    for account in sorted(set(hosted) - set(shared)):
        logger.warning("No rate limit is set for the %s account: one busy tenant can use up what the provider allows "
                       "all of them. Set INFERROUTE_UPSTREAM_REQUESTS_PER_MINUTE and "
                       "INFERROUTE_UPSTREAM_INPUT_TOKENS_PER_MINUTE (and _OUTPUT_TOKENS_) to the account's own limits",
                       account)
    for name in sorted(set(shared) - set(known)):
        logger.warning("A rate limit is set for %r, which is no provider of this gateway: it limits nothing", name)


def plan_weight(limits: Limits, default_rate: float) -> float:
    """A plan's weight in a shared upstream limit: its own rate limit (`default_rate` a minute when it sets none)."""
    return float(limits.requests_per_minute or default_rate)


def parse_upstream_limits(setting: str,
                          variable: str = "INFERROUTE_UPSTREAM_REQUESTS_PER_MINUTE") -> dict[str, int]:
    """"anthropic=4000,openai=5000" -> {"anthropic": 4000, "openai": 5000}; a malformed entry is a ValueError."""
    limits: dict[str, int] = {}
    for entry in (part.strip() for part in setting.split(",")):
        if not entry:
            continue
        provider, sep, value = entry.partition("=")
        if not sep or not provider.strip() or not value.isascii() or not value.strip().isdigit() or int(value) < 1:
            raise ValueError(f"{variable}: {entry!r} is not provider=number_a_minute")
        limits[provider.strip()] = int(value)
    return limits
