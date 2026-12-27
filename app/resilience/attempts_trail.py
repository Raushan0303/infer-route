"""What routing tried for one request, in order: the x_routing.attempts list a client reads (RR-9).

A reply said only who answered, and an error only the last failure, so a
client could not tell a request that failed over twice from one that went
straight through, nor which providers a 502 had tried. FailoverChain records
each provider it considers here: an attempt it made, with how the attempt
ended, or a provider it passed over because a breaker refused it or its
Retry-After had not passed.

Each entry is {"provider", "model", "outcome"}, with the outcome from a fixed
list. A provider's error text never goes in: it is the provider's to word,
and can say things about the account that are not the tenant's to read.

The collector is a ContextVar, as for billable attempts
(app/resilience/billable_attempts.py), so an attempt reaches only the request
whose task made it. A coalesced follower and a cache hit made none, and get
an empty list.
"""
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from app.adapters.errors import FailureKind, ProviderError

SUCCESS = "success"
BREAKER_OPEN = "breaker_open"  # passed over: a breaker refused it, so nothing was sent
RETRY_AFTER = "retry_after"  # passed over: it had asked for no more calls yet, so nothing was sent

_trail: ContextVar[list[dict] | None] = ContextVar("inferroute_attempts_trail", default=None)


@contextmanager
def collect_attempts() -> Iterator[list[dict]]:
    """The attempts routing makes inside this block, in the order it made them."""
    attempts: list[dict] = []
    token = _trail.set(attempts)
    try:
        yield attempts
    finally:
        _trail.reset(token)


def record_attempt(provider_id: str, model: str | None, outcome: str) -> None:
    """Add one entry to the request's trail; outside a request (nobody collecting) it goes nowhere."""
    attempts = _trail.get()
    if attempts is not None:
        attempts.append({"provider": provider_id, "model": model or None, "outcome": outcome})


def outcome_of(error: Exception | None) -> str:
    """How an attempt ended, in words a client can act on: never the provider's own text."""
    if error is None:
        return SUCCESS
    if not isinstance(error, ProviderError):
        return "gateway_error"
    if error.kind == FailureKind.HELD_BACK:
        return "held_back"  # the gateway kept it back (a full pool, a used-up share): nothing was sent
    if error.kind == FailureKind.UNSUPPORTED:
        return "unsupported"
    if error.kind == FailureKind.CALLER:
        return "refused"
    if error.kind == FailureKind.RATE_LIMITED:
        return "rate_limited"
    if error.unanswered:
        return "unanswered"
    if error.billed is not None:
        return "unusable_reply"
    if error.overloaded:
        return "overloaded"
    return "provider_error"
