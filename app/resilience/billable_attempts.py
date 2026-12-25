"""Attempts the provider billed, or may have billed, handed to the request that made them.

Two failures come after the provider got the request, so the attempt costs
money although the caller gets an error:

- an answer that must not be used (ProviderError.billed: it broke a strict
  schema the caller sent). The provider billed it and said what for.
- no answer at all (ProviderError.unanswered: a read timeout, or a
  connection that dropped while the reply was awaited). The provider may
  have run the call and billed it, and never says what for.

FailoverChain stops at such an attempt, since another provider would bill
again, and reports it here. The request that made it accounts for it
(app/gateway/routes.py): its budget hold and token quota are charged, and
usage_log gets its row.

The collector is a ContextVar, so an attempt reaches only the request whose
task made it. A coalesced follower (app/cache/coalescer.py) is handed the
leader's error too, but never ran the call, and must not pay for it.
"""
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from app.adapters.errors import ProviderError

_collected: ContextVar[list[ProviderError] | None] = ContextVar("inferroute_billable_attempts", default=None)


@contextmanager
def collect_billable_attempts() -> Iterator[list[ProviderError]]:
    """The billable attempts that calls made inside this block report, in the order they ended."""
    attempts: list[ProviderError] = []
    token = _collected.set(attempts)
    try:
        yield attempts
    finally:
        _collected.reset(token)


def report_billable_attempt(attempt: ProviderError) -> None:
    """Hand `attempt` to the request collecting them; outside one (no request), there is nobody to charge."""
    attempts = _collected.get()
    if attempts is not None:
        attempts.append(attempt)
