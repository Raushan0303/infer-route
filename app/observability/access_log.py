"""One access line and one count per request, failures included, with what the request came to.

Before, the only line per request was an INFO line that production threw
away, with no id, tenant, provider or cost, and the error counter said
provider="unknown" and counted a tenant's spent budget like a provider
outage (OBS-02, OBS-05). AccessLogMiddleware is the outermost layer, so it
sees every response: the 401s and 429s of auth and rate limiting, the 413
of the body limit, a crash's 500, and a stream to its last byte.

What the request came to is noted while it is served (note()): the provider
and model last tried, by the attempt observer (app/observability/attempts.py),
or the provider a call was held back from, by the error it got;
the model that answered and the cost, by the chat route; how a stream ended.
The error code is read from the error body the gateway wrote, whichever
layer wrote it, or from the stream's own error event.

The metric labels are the route's template, the status code, a cause from a
fixed vocabulary (error_cause), and the provider: never a string a tenant
chooses (package 9's rule). The tenant is on the log line, not on the metric.
"""
import json
import logging
import time
from dataclasses import dataclass, field

import fastapi.routing
from starlette.datastructures import Headers
from starlette.routing import Match, get_route_path
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.observability.log_words import reason
from app.observability.logs import EVENT_FIELDS, bind_request_state, current_request_state, unbind_request_state
from app.observability.metrics import http_request_duration, http_responses_total

logger = logging.getLogger("inferroute.access")

# What the request came to, as the layers inside noted it: in the request's state under this key.
NOTES = "inferroute_outcome"
# An error body is a few hundred bytes; more is not an error body worth reading.
_MAX_ERROR_BODY = 64 * 1024
# nginx's code for a client that went away before the response: no response was sent.
CLIENT_CLOSED = 499
NO_PROVIDER = "none"
# What a load balancer and Prometheus ask, every few seconds and for ever: some 30,000 calls a day of an idle
# instance (RUN-N3). Answered well they are worth a count, not a log line or a span. One that fails has its line.
PROBES_AND_SCRAPES = frozenset({"/v1/health", "/v1/health/live", "/v1/health/ready", "/metrics"})

# Causes named by the gateway's own error codes. Every other response's
# cause follows from its status (error_cause).
_CAUSE_BY_CODE = {
    "quota_exceeded": "quota",
    "request_exceeds_quota": "quota",
    "budget_exceeded": "budget",
    "model_price_unknown": "budget",
    "limits_unavailable": "limits_unavailable",  # package 7: a limit Redis could not check
    "key_registry_unavailable": "key_store_unavailable",
    "no_provider_available": "no_provider",
    "provider_overloaded": "provider_overloaded",  # package 16: every provider tried was overloaded
    "schema_validation_failed": "unusable_reply",
    "schema_enforcement_failed": "unusable_reply",
    "streamed_text_withdrawn": "unusable_reply",
    "too_many_failed_authentications": "authentication",
    "internal_error": "internal",
    "request_deadline_exceeded": "deadline",  # package 6: the call's deadline passed before any provider had it
    "client_closed_request": "client_closed",  # package 6: the client left before the call went out
    "gateway_stopping": "stopping",  # a deploy or a restart ended the call: no provider's failure
    "gateway_stopped_maybe_billed": "stopping",
    "gateway_stopped": "stopping",
}
# A provider failed, whatever status it failed with: the codes that say so (package 6 names whether it may bill).
_PROVIDER_FAILURE_CODES = frozenset({"upstream_error", "upstream_timeout_maybe_billed",
                                     "upstream_disconnected_maybe_billed", "stream_cut_off_maybe_billed"})
# The causes that are a provider's failure, whatever status the caller got for it.
PROVIDER_CAUSES = frozenset({"provider_error", "provider_timeout", "provider_rate_limited", "provider_overloaded"})
# A call held back because its tenant, and no other so far, was told by the provider to wait. The provider's 429 is
# the provider's; what a tenant sends before the wait is over is its own, and paged on-call for one client in a loop.
# With a second tenant told, the wait is everyone's, and the cause the provider's (app/resilience/retry_after.py).
TOLD_TO_WAIT = "told_to_wait"
# The causes that are the caller's own doing. Every other one, bar "none", is a request the gateway or a provider
# failed, and counts in the failure ratio that pages (ops/prometheus/alerts.yml, CallerRequestsFailing).
# A new cause counts as a failure there until it is named in both places: a needless page is seen, a silence is not.
CALLER_CAUSES = frozenset({"authentication", "budget", "client_closed", "invalid_request", "permission", "quota",
                           "rate_limited", TOLD_TO_WAIT})


def error_cause(status: int, code: str | None, *, provider_tried: bool) -> str:
    """Why the request failed, in words an alert can group by: "none" for a success.

    A fixed set of values, so the label cannot grow with what callers send:
    a provider's own error code (passed on with its 4xx) is never a value.
    """
    if status < 400:
        return "none"
    if code in _CAUSE_BY_CODE:
        return _CAUSE_BY_CODE[code]
    if code in _PROVIDER_FAILURE_CODES:  # a provider failed, whatever status it failed with (a stream keeps its own)
        return "provider_timeout" if status == 504 else "provider_error"
    if status == 401:
        return "authentication"
    if status == 402:
        return "budget"
    if status == 403:
        return "permission"
    if status == 429:
        # The gateway's own limiter refuses before any provider is tried. A call held back until a provider's
        # Retry-After is over has the same code, and names that provider, or notes TOLD_TO_WAIT (app/gateway/errors.py).
        return "provider_rate_limited" if provider_tried else "rate_limited"
    if status == CLIENT_CLOSED:
        return "client_closed"
    if status < 500:
        return "invalid_request"
    return {500: "internal", 502: "provider_error", 503: "unavailable", 504: "provider_timeout"}.get(status, "other")


def note(**fields) -> None:
    """Record what the request being served came to, for its access line. A no-op outside a request."""
    state = current_request_state()
    if state is not None:
        state.setdefault(NOTES, {}).update(fields)


def noted() -> dict:
    state = current_request_state()
    return dict(state.get(NOTES, {})) if state is not None else {}


@dataclass
class _Response:
    """What went out: the status, an error body's code, its X-InferRoute-Billed, and whether anyone was left to get it."""

    status: int | None = None
    error_code: str | None = None
    billed: str | None = None
    client_left: bool = False  # before the last byte was handed to the server
    _complete: bool = False
    _body: bytearray | None = None
    _content_type: str = ""

    def observe_received(self, message: Message) -> None:
        # The server says "disconnect" after a whole reply too: only one before its last byte is a client that left.
        if message["type"] == "http.disconnect" and not self._complete:
            self.client_left = True

    def observe(self, message: Message) -> None:
        if message["type"] == "http.response.body" and not message.get("more_body", False):
            self._complete = True
        if message["type"] == "http.response.start":
            self.status = message["status"]
            headers = Headers(raw=message.get("headers", []))
            self._content_type = headers.get("content-type", "")
            self.billed = headers.get("x-inferroute-billed")
            if self.status >= 400 and "json" in self._content_type:
                self._body = bytearray()
        elif message["type"] == "http.response.body" and self._body is not None:
            room = _MAX_ERROR_BODY - len(self._body)
            if room > 0:
                self._body += message.get("body", b"")[:room]
            if not message.get("more_body", False):
                self.error_code = _error_code(bytes(self._body))
                self._body = None


def _error_code(body: bytes) -> str | None:
    """The code of an OpenAI-shaped error body ({"error": {"code": ...}}), or None."""
    try:
        error = json.loads(body).get("error")
    except (ValueError, AttributeError):
        return None
    code = error.get("code") if isinstance(error, dict) else None
    return code if isinstance(code, str) else None


def route_template(scope: Scope) -> str:
    """The route's path template ("/v1/mcp/tools/{tool_name}/invoke"), never the path a caller wrote.

    A request refused before routing (a 401) has no route in its scope yet,
    so the app's routes are matched here, as the router would.
    """
    route = scope.get("route")
    if route is not None and getattr(route, "path", None):
        return route.path
    for candidate in _routes_of(scope.get("app")):
        try:
            match, _ = candidate.matches(scope)
        except Exception:  # a route that cannot judge this scope does not match it
            continue
        if match == Match.FULL and getattr(candidate, "path", None):
            return candidate.path
    return "unmatched"


def _routes_of(app) -> list:
    routes = list(getattr(getattr(app, "router", None), "routes", []))
    # FastAPI 0.120+ keeps an included router as one entry of app.routes, its routes in its
    # contexts; earlier releases copy each included route into app.routes.
    iter_route_contexts = getattr(fastapi.routing, "iter_route_contexts", None)
    return list(iter_route_contexts(routes)) if iter_route_contexts is not None else routes


# No path of the gateway's is as long. One of 60 KB, from a caller without a key too, was a log line of 120 to 240 KB,
# and as much in each span that waits to be sent.
_MAX_SHOWN_PATH = 256


def shown_path(path: str) -> str:
    """A path a caller wrote, cut for a log line or a span."""
    return path if len(path) <= _MAX_SHOWN_PATH else path[:_MAX_SHOWN_PATH] + "..."


@dataclass
class _AccessLine:
    scope: Scope
    state: dict
    response: _Response
    seconds: float
    outcome: dict = field(default_factory=dict)

    def fields(self) -> dict:
        status = self.response.status or CLIENT_CLOSED
        # A stream says 200 before it fails: its error event names the code, and its own status the cause.
        error_code = self.response.error_code or self.outcome.get("error_code")
        cause_status = (self.outcome.get("error_status") or status) if status < 400 else status  # None: it finished
        provider = self.outcome.get("provider") or NO_PROVIDER
        cause = error_cause(cause_status, error_code, provider_tried=provider != NO_PROVIDER)
        if cause != "none":
            cause = self.outcome.get("cause") or cause
        if cause == "none" and self.response.client_left:
            # The call is finished and billed all the same, but nobody got the reply: not one served. A gateway
            # that hangs looked healthy otherwise, since what clients do then is leave (CallersGivingUp).
            cause = "client_closed"
        client = self.scope.get("client")
        return {
            "method": self.scope.get("method"),
            "path": shown_path(get_route_path(self.scope)),
            "route": route_template(self.scope),
            "status": status,
            "duration_ms": round(self.seconds * 1000, 1),
            "error_code": reason(error_code),  # a provider's own code may be here
            "cause": cause,
            "provider": provider,
            "model": self.outcome.get("model"),
            "cost_usd": self.outcome.get("cost_usd"),
            "cost_status": self.outcome.get("cost_status"),
            "cache": self.outcome.get("cache"),
            "stream_outcome": self.outcome.get("stream_outcome"),
            # On a failure: whether a provider may have charged for it (a stream's error event says it in its body).
            "billed": self.response.billed or self.outcome.get("billed"),
            "client": client[0] if client else None,
        }


class AccessLogMiddleware:
    """Binds the request's state for every log line written while it is served, then writes its access line.

    Outermost, so every response passes through it, and so the ids the
    layers inside learn (the request id, the trace, the tenant) are in the
    state it bound by the time any line is written.
    """

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        state = scope.setdefault("state", {})
        token = bind_request_state(state)
        response = _Response()
        started = time.monotonic()

        async def watched_receive() -> Message:
            message = await receive()
            response.observe_received(message)
            return message

        async def watched_send(message: Message) -> None:
            response.observe(message)
            try:
                await send(message)
            except OSError:  # how a server of ASGI spec 2.4 says that the client has gone
                response.client_left = True
                raise

        try:
            await self.app(scope, watched_receive, watched_send)
        finally:
            try:
                self._record(_AccessLine(scope, state, response, time.monotonic() - started,
                                         dict(state.get(NOTES, {}))))
            except Exception:  # the access line must never cost the caller its response
                logger.exception("Writing the access line failed")
            unbind_request_state(token)

    @staticmethod
    def _record(line: _AccessLine) -> None:
        fields = line.fields()
        labels = {"route": fields["route"], "cause": fields["cause"]}
        http_responses_total.labels(status_code=str(fields["status"]), provider=fields["provider"], **labels).inc()
        http_request_duration.labels(**labels).observe(line.seconds)
        level = logging.INFO
        if fields["status"] >= 500 or fields["cause"] in _WARNING_CAUSES:
            level = logging.WARNING
        elif fields["path"] in PROBES_AND_SCRAPES and fields["cause"] == "none":
            level = logging.DEBUG
        logger.log(level, "%s %s %s %.1fms", fields["method"], fields["path"], fields["status"],
                   fields["duration_ms"], extra={EVENT_FIELDS: {"event": "access", **fields}})


# The access line's WARNING causes, whatever the status: every provider failure (a provider's
# rate limit is a 429, and Langfuse's ERROR, R2-N1), and what can break a stream under its 200:
# a reply that must not be used, or a failure inside the gateway.
_WARNING_CAUSES = PROVIDER_CAUSES | {"unusable_reply", "internal"}
