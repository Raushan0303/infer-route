"""Whether a call has sent a request to a provider yet: what decides the rule for a client that leaves.

A call whose client goes away before any request went out is cancelled:
nothing was sent, so nothing is billed. Once a request has gone out, the
provider runs it and bills it whether or not anyone reads the answer, so
the call is finished instead, bounded by its deadline, and billed from the
usage the provider reports (app/gateway/call_deadline.py). Cancelling it
then would save nothing and leave the bill unknown, charged at its bound.

The connection's own history says when a request goes out: an Exchange
(app/adapters/exchange.py) records the moment httpcore starts writing it,
and reports it here. A transport that reports nothing (a test's
MockTransport) never marks a call as sent, which is the reading that
matches the adapters' own: such a request, cancelled, is not charged.

A call cut off (its deadline, a client that left) also asks what its
requests may have cost. "Sent" alone says too much there: a request whose
provider answered with an error status (a 503, a 429) did not bill, and a
kept connection the server closed without reading the request ran nothing.
So each request that goes out is in doubt until its answer shows it was not
billed (SentRequest.not_billed); in_doubt counts those still open. A reply
that came back (a 200) stays in doubt: the provider billed it, and it is
the books, not this tracker, that show it was charged.

One attempt at one provider is tracked too, inside its call (tracking_attempt):
an attempt that ends in an error of the gateway's own, not the provider's,
asks whether its request is in doubt, since the exception does not say.

The tracker is a ContextVar, so a request reaches only the call whose task
(or a task it started) made it.
"""
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass


@dataclass
class CallProgress:
    sent: bool = False  # a request of this call has started going out to a provider
    in_doubt: int = 0  # requests that went out and that no answer has yet shown were not billed
    client_left: bool = False  # the client went away before the call ended
    whole_call: "CallProgress | None" = None  # for one attempt's progress: its call's, told the same

    def _went_out(self) -> None:
        self.sent = True
        self.in_doubt += 1
        if self.whole_call is not None:
            self.whole_call._went_out()

    def _cost_nothing(self) -> None:
        self.in_doubt -= 1
        if self.whole_call is not None:
            self.whole_call._cost_nothing()


class SentRequest:
    """One request that went out, in doubt for its call until its answer shows it was not billed."""

    def __init__(self, progress: CallProgress) -> None:
        self._progress: CallProgress | None = progress

    def not_billed(self) -> None:
        """The provider answered with an error status, or closed the connection unread: this request cost nothing.

        Once per request: a second call changes nothing.
        """
        if self._progress is not None:
            self._progress._cost_nothing()
            self._progress = None


_current: ContextVar[CallProgress | None] = ContextVar("inferroute_call_progress", default=None)


@contextmanager
def tracking_progress() -> Iterator[CallProgress]:
    """The progress of the call made inside this block."""
    progress = CallProgress()
    token = _current.set(progress)
    try:
        yield progress
    finally:
        _current.reset(token)


@contextmanager
def tracking_attempt() -> Iterator[CallProgress]:
    """The progress of one attempt made inside this block; its call, when it is tracked, hears of it too."""
    attempt = CallProgress(whole_call=_current.get())
    token = _current.set(attempt)
    try:
        yield attempt
    finally:
        _current.reset(token)


def request_went_out() -> SentRequest | None:
    """A request of the call being made has started going out to a provider: in doubt from here on.

    Returns its handle, for the answer to clear the doubt; None outside a tracked call.
    """
    progress = _current.get()
    if progress is None:
        return None
    progress._went_out()
    return SentRequest(progress)
