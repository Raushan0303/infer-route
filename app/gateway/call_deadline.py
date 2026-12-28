"""One call's deadline, and what happens when its client leaves (package 6: RR-3, PERF-11).

Before, each failover attempt had its own 120 s read timeout and nothing
bounded a call as a whole, and the gateway never noticed a client that went
away. Now:

- The deadline. A call has request_deadline_s (300 s by default) for every
  attempt together: a plain call until its reply, a stream until its reply
  starts (a started stream is bounded by stream_max_s instead). A caller may
  ask for another with X-Request-Timeout (seconds, up to
  request_deadline_max_s): a plain call that takes minutes asks for more.
  When it passes, the attempt in flight is cancelled. An attempt the
  provider already had is charged as one that got no answer (the adapters
  report it), and the caller gets a 504 upstream_timeout_maybe_billed with
  X-InferRoute-Billed: maybe. A cut while a request that went out is still
  in doubt is a maybe even when no attempt was booked for it. Only with
  nothing sent, or every request sent answered with an error status, is it a
  504 request_deadline_exceeded, billed no, which a client may retry.
- The client that leaves. Before any request went out to a provider, the
  call is cancelled: nothing was sent, so nothing is billed. Once one went
  out (app/resilience/call_progress.py), the provider runs it and bills it
  whether anyone reads the answer or not, so the call is finished, still
  bounded by its deadline, and billed from the usage the provider reports:
  the bill is exact, where a cancel would leave it unknown and charge the
  attempt's bound. Nobody reads that answer. A stream whose client leaves
  is finished the same way (app/gateway/streaming.py).

- The gateway that stops. A call still running when a stop's time for them is
  over is cancelled as one whose deadline passed is, and its caller gets a
  504 gateway_stopped_maybe_billed, or a 503 gateway_stopping, billed no,
  when no provider had it (app/core/open_calls.py says why).

The watcher reads the request's receive channel, which carries only
http.disconnect once the body has been read: Starlette's middlewares pass it
on, and an ASGI server sends it when the connection closes.
"""
import asyncio
import logging
import math
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import anyio
from fastapi import Request

from app.core.config import settings
from app.core.open_calls import cancelled_by_stop, stop_has_ended_calls
from app.gateway.billing_signal import Billed, billed_so_far, mark_billed, most
from app.gateway.errors import UPSTREAM_TIMEOUT_MAYBE_BILLED, GatewayError, ended_by_stop
from app.observability.access_log import noted
from app.observability.metrics import client_disconnects_total, request_deadline_exceeded_total
from app.resilience.billable_attempts import collected_attempts
from app.resilience.call_progress import CallProgress, tracking_progress

logger = logging.getLogger("inferroute")

REQUEST_TIMEOUT_HEADER = "X-Request-Timeout"

# nginx's status for a client that closed its request: nobody reads this reply.
CLIENT_CLOSED_STATUS = 499


def requested_deadline_s(request: Request) -> float:
    """The call's deadline in seconds: X-Request-Timeout when the caller sent one, else the setting.

    A value that is not a positive number, or is over request_deadline_max_s,
    is the caller's mistake: a 400 that names the header and the most it may ask.
    """
    raw = request.headers.get(REQUEST_TIMEOUT_HEADER)
    if raw is None:
        return settings.request_deadline_s
    most = settings.request_deadline_max_s
    try:
        seconds = float(raw.strip())
    except ValueError:
        seconds = math.nan
    if not math.isfinite(seconds) or seconds <= 0 or seconds > most:
        raise GatewayError(400, f"{REQUEST_TIMEOUT_HEADER} must be a number of seconds greater than 0 and at most "
                                f"{most:g}", code="invalid_value", param=REQUEST_TIMEOUT_HEADER)
    return seconds


@asynccontextmanager
async def bounded_call(request: Request, seconds: float, *, what: str = "call") -> AsyncIterator[CallProgress]:
    """The call made inside, bounded by `seconds` and cancelled if its client leaves before it sent anything.

    Raises a 504 GatewayError when the deadline passes, and a 499 when the
    client left before anything went out. Put it inside
    collect_billable_attempts (app/gateway/routes.py): an attempt the
    deadline cut off after it went out is reported there by its adapter, so
    the 504 says it may be billed, and the block books it as this raises.
    """
    if stop_has_ended_calls():
        raise ended_by_stop(what, "no")
    with (tracking_progress() as progress, anyio.CancelScope(deadline=anyio.current_time() + seconds) as scope,
          cancelled_by_stop(scope) as stop):
        watcher = asyncio.get_running_loop().create_task(_watch_client(request, progress, scope))
        try:
            yield progress
        except asyncio.CancelledError:
            if not scope.cancel_called:  # the server's own cancel, at the very end of a stop: StopMiddleware replies
                mark_billed(_billed_by_the_cut(progress))
            raise
        finally:
            watcher.cancel()
            with anyio.CancelScope(shield=True):
                await asyncio.gather(watcher, return_exceptions=True)
    if not scope.cancelled_caught:
        return
    if _cancelled_for_the_client(watcher):
        raise _client_left_error(progress)
    if stop.fired:
        raise ended_by_stop(what, _billed_by_the_cut(progress), said=_what_no_call_cost())
    raise _deadline_error(seconds, what, progress)


@asynccontextmanager
async def stoppable(what: str) -> AsyncIterator[None]:
    """A paid call that has no deadline of its own here (an embedding), ended by a stop of the gateway as bounded_call's is."""
    if stop_has_ended_calls():
        raise ended_by_stop(what, "no")
    with tracking_progress() as progress, anyio.CancelScope() as scope, cancelled_by_stop(scope):
        yield
    if scope.cancelled_caught:
        raise ended_by_stop(what, _billed_by_the_cut(progress))


def _cancelled_for_the_client(watcher: asyncio.Task) -> bool:
    """Whether the watcher cancelled the call because its client left (else the deadline did).

    A watcher that failed (the client's channel would not read) cancelled
    nothing: it is logged, and the call was bounded by its deadline alone.
    """
    if watcher.cancelled():
        return False
    error = watcher.exception()
    if error is not None:
        logger.warning("Watching for the client to leave failed: %s: %s", type(error).__name__, error)
        return False
    return watcher.result()


def _billed_by_the_cut(progress: CallProgress) -> Billed:
    """Whether a provider may bill the call that was just cut off.

    An attempt the provider already had, cancelled, was reported by its
    adapter on the way out (report_cancelled_attempt): it may be billed, and
    is charged. A request is still in doubt (progress.in_doubt: it went out,
    and no error status or unread close came back for it) and nothing was
    reported: the gateway cannot prove that no provider billed it (a reply
    that came back and was lost before it was booked, say), so the cut is a
    maybe, never a no that tells the caller to ask again and pay twice
    (SK-P6-1). That floor is logged, since it is a call the books may not
    have charged. A request that a provider answered with a 503 billed
    nothing: a cut while the next provider is still connecting stays a no,
    which a client may retry (RC1-P6-2).
    """
    attempts = collected_attempts()
    recorded = most(billed_so_far(), *("yes" if a.billed is not None else "maybe" for a in attempts))
    if recorded == "no" and progress.in_doubt > 0:
        logger.warning("A call was cut off after a request had gone out to a provider, and no attempt was "
                       "booked for it: X-InferRoute-Billed says maybe")
        return "maybe"
    return recorded


def _what_no_call_cost() -> str:
    """What the bill has of a call no provider ran: nothing, or a chat's retrieval. That is a call of its own, booked by
    now, of which X-InferRoute-Billed does not speak (app/gateway/routes.py _retrieval_failed)."""
    if noted().get("cost_status") is None:
        return "nothing was billed"
    return "only the search of its namespace (one embedding) was billed"


def _client_left_error(progress: CallProgress) -> GatewayError:
    # Nobody reads it: the access line and the metrics do.
    billed = _billed_by_the_cut(progress)
    said = (_what_no_call_cost() if billed == "no"
            else "the provider already had the request and may bill it (finish_after_client_leaves is off)")
    return GatewayError(CLIENT_CLOSED_STATUS, f"The client closed the request, so it was cancelled: {said}",
                        error_type="invalid_request_error", code="client_closed_request", billed=billed)


def _deadline_error(seconds: float, what: str, progress: CallProgress) -> GatewayError:
    billed = _billed_by_the_cut(progress)
    request_deadline_exceeded_total.labels(billed=billed).inc()
    if billed != "no":
        # A request the provider had was cut off: it may be billed (and is charged when its attempt was booked).
        return GatewayError(504, f"The {what} did not finish within its deadline of {seconds:g} s. The provider "
                                 "had the request and may still run it and bill it, so asking again may be "
                                 f"billed again. A longer call can ask for more time with {REQUEST_TIMEOUT_HEADER} "
                                 "(seconds), or stream.", error_type="server_error",
                            code=UPSTREAM_TIMEOUT_MAYBE_BILLED, billed=billed)
    return GatewayError(504, f"The {what} got no reply within its deadline of {seconds:g} s; no provider ran it, "
                             f"so {_what_no_call_cost()}.", error_type="server_error",
                        code="request_deadline_exceeded")


async def _watch_client(request: Request, progress: CallProgress, scope: anyio.CancelScope) -> bool:
    """Wait for the client to go away; then cancel the call if nothing has gone out yet. True: it cancelled."""
    while True:
        message = await request.receive()
        if message["type"] == "http.disconnect":
            break
    progress.client_left = True
    if progress.sent and settings.finish_after_client_leaves:
        # The provider has the request and bills it either way: finish it, and bill what it reports.
        client_disconnects_total.labels(outcome="finished").inc()
        logger.info("The client left after the request went out; finishing the call so its bill is exact")
        return False
    client_disconnects_total.labels(outcome="cancelled").inc()
    logger.info("The client left; cancelling the call (a request had gone out: %s)", progress.sent)
    scope.cancel()
    return True
