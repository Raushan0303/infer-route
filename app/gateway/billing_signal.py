"""X-InferRoute-Billed: on every error reply, whether a provider may have charged for the call.

The billing contract shared with meshloop (package 6, PAY-ONCE):

- no: no provider was charged for this call. Asking again cannot pay twice.
- maybe: a provider may have been charged: the request reached it and no
  answer came back (a timeout, a connection that dropped, a stream cut off
  part-way, the call's deadline passing while the provider had it).
- yes: a provider charged for the call and the reply was lost (it broke the
  caller's strict schema, or the gateway failed after the reply arrived).

The status codes stay what they were (502, 503, 504...), so an older client
keeps working, and the error body's code says the same thing as the header
(upstream_timeout_maybe_billed, say). meshloop never retries a maybe or a yes
by itself: its run pauses or fails by its rules for an unknown side effect.
A reply without the header (any other gateway) keeps meshloop's old rule.

Two sources decide the value, and the reply carries the larger:

- the error itself (GatewayError.billed), for what the failure says: an
  attempt that went unanswered is a maybe, a billed reply that must not be
  used is a yes;
- the request's own record (mark_billed), for what happened before the
  failure: a reply the provider billed, then a crash in the gateway, is a
  yes even though the crash's 500 knows nothing of it.

BilledHeaderMiddleware writes the header on every response of 400 or more,
from any layer: a route's error, a middleware's 401, 413 or 429, a crash's 500.
On a maybe or a yes it also sends x-should-retry: false, which the OpenAI and
Anthropic SDKs (and meshloop's own rule before it read this header) honour:
a client that knows nothing of X-InferRoute-Billed still does not pay twice.
A stream whose status line already said 200 cannot carry a header: its error
event names the same value in the error object's "billed" field instead.
"""
from typing import Literal

from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.observability.logs import current_request_state

BILLED_HEADER = "X-InferRoute-Billed"
# The retry hint OpenAI's and Anthropic's servers send, which their SDKs obey over the status.
SHOULD_RETRY_HEADER = "x-should-retry"

Billed = Literal["no", "maybe", "yes"]
_RANK: dict[str, int] = {"no": 0, "maybe": 1, "yes": 2}

# The request's own record, in its ASGI state (the dict every layer shares).
_STATE_KEY = "inferroute_billed"


def most(*levels: str | None) -> Billed:
    """The strongest of `levels`: yes over maybe over no. An unknown value counts as no."""
    best: Billed = "no"
    for level in levels:
        if level in _RANK and _RANK[level] > _RANK[best]:
            best = level  # type: ignore[assignment]
    return best


def mark_billed(level: Billed) -> None:
    """Record that a provider charged (yes), or may have charged (maybe), for the request being served.

    Never lowers what is recorded. A no-op outside a request.
    """
    state = current_request_state()
    if state is not None:
        state[_STATE_KEY] = most(state.get(_STATE_KEY), level)


def billed_so_far(scope_state: dict | None = None) -> Billed:
    """What the request being served (or the one whose ASGI state is `scope_state`) has recorded."""
    state = scope_state if scope_state is not None else current_request_state()
    return most(state.get(_STATE_KEY)) if state is not None else "no"


class BilledHeaderMiddleware:
    """X-InferRoute-Billed on every response with a status of 400 or more, whichever layer wrote it.

    Pure ASGI, and outside RequestIdMiddleware, so a crash's 500 carries it
    too. The value is the larger of the header a layer inside already set
    (a GatewayError's own) and what the request recorded (mark_billed).
    A maybe or a yes adds x-should-retry: false.
    """

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        state = scope.setdefault("state", {})

        async def send_with_billed(message: Message) -> None:
            if message["type"] == "http.response.start" and message.get("status", 200) >= 400:
                headers = MutableHeaders(scope=message)
                billed = most(headers.get(BILLED_HEADER), billed_so_far(state))
                headers[BILLED_HEADER] = billed
                if billed != "no":
                    headers[SHOULD_RETRY_HEADER] = "false"  # asking again may pay again: the caller decides
            await send(message)

        await self.app(scope, receive, send_with_billed)
