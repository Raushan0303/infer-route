"""Hold each call to a model or a tool to its tenant's in-flight limit, and the process to its ceiling.

Pure ASGI, just inside authentication: it needs the caller, and it runs
before the route reads the body, so a refused call costs no parsing (PERF-13).
A call holds its place until its response has been sent in full: a stream
counts for its whole life, not only until its first event (PERF-02). A
stream whose client left counts until the provider's stream ends: it is read
to its end in the background (app/gateway/streaming.py), over a provider
connection. Given back at the hang-up, the place let a tenant limited to 2
calls hold all 100 of a provider's connections, and other tenants got a 503.

A call to any other route takes no place. It is refused only while its tenant's
calls hold all the memory they may: 1,000 groups of /v1/usage are up to 3 MB
of reply, and a tenant could ask for 10 a second and read none (SEC-R6-1).
"""
import re

from starlette.responses import JSONResponse
from starlette.routing import get_route_path
from starlette.types import ASGIApp, Receive, Scope, Send

from app.adapters.errors import OPEN_FILES
from app.auth.authenticator import Principal
from app.core import open_files
from app.core.config import settings
from app.gateway.body import BODY_HOLD_STATE_KEY, BodiesInFlight, BodyHold
from app.gateway.errors import GatewayError
from app.observability.metrics import (
    gateway_calls_in_flight,
    gateway_overloaded_total,
    tenant_concurrency_rejected_total,
)
from app.resilience.in_flight import (
    GATEWAY,
    CallInFlight,
    CallPlace,
    InFlight,
    default_requests_per_minute,
    serve_as,
    tenant_in_flight_limit,
)

# The routes that call a model, and so hold the provider's and the gateway's capacity.
MODEL_ROUTES = frozenset({"/v1/chat/completions", "/v1/embeddings", "/v1/rag/query", "/v1/rag/upsert"})
# A tool call waits on a tool server as a chat waits on a provider, for as long, and holds a connection to it.
_TOOL_CALL = re.compile(r"/v1/mcp/tools/[^/]+/invoke")

# The call's CallPlace, in its request's state: a stream finishing after its client left holds it on.
PLACE_STATE_KEY = "in_flight_place"

# A call in flight ends within seconds, so a second is a fair first wait.
RETRY_AFTER_S = 1


def counts_in_flight(path: str) -> bool:
    """Whether a call to `path` takes a place among its tenant's calls in flight."""
    return path in MODEL_ROUTES or _TOOL_CALL.fullmatch(path) is not None


def _scopes(principal: Principal) -> list[tuple[str, int]]:
    """The counts this caller's call takes a place in: its tenant's, and its key's when the key has a limit."""
    if principal.is_admin:
        return []  # the operator, not a tenant: held only to the gateway's ceiling
    scopes = [(principal.tenant_id, tenant_in_flight_limit(principal.tenant_limits, default_requests_per_minute()))]
    if principal.key_id and principal.key_limits.max_in_flight is not None:
        scopes.append((f"{principal.tenant_id}:key:{principal.key_id}", principal.key_limits.max_in_flight))
    return scopes


def _no_file_left() -> JSONResponse:
    """Nothing of the call was done. The connection closes with the answer: it is a file, and one is what is missing."""
    gateway_overloaded_total.labels(cause=OPEN_FILES).inc()
    error = GatewayError(503, "The gateway has as many files and connections open as it may; try again shortly",
                         error_type="server_error", code="gateway_overloaded",
                         headers={"Retry-After": str(RETRY_AFTER_S), "Connection": "close"})
    return JSONResponse(status_code=error.status, content=error.body(), headers=error.headers)


def _refusal(principal: Principal, full: str, scopes: list[tuple[str, int]]) -> JSONResponse:
    headers = {"Retry-After": str(RETRY_AFTER_S)}
    if full == GATEWAY:
        gateway_overloaded_total.labels(cause="calls_in_flight").inc()
        error = GatewayError(503, "The gateway is at its limit of calls in flight; try again shortly",
                             error_type="server_error", code="gateway_overloaded", headers=headers)
    else:
        limit = dict(scopes)[full]
        tenant_concurrency_rejected_total.labels(tenant_id=principal.tenant_id).inc()
        whose = "this key" if ":key:" in full else "this tenant"
        error = GatewayError(429, f"{whose.capitalize()} already has {limit} calls in flight, its plan's limit; "
                                  "send the next when one ends", error_type="rate_limit_error",
                             code="tenant_concurrency_limit", headers=headers, extra={"limit": limit})
    return _answer(error)


def _answer(error: GatewayError) -> JSONResponse:
    return JSONResponse(status_code=error.status, content=error.body(), headers=error.headers)


class InFlightLimitMiddleware:

    def __init__(self, app: ASGIApp, in_flight: InFlight | None = None, bodies: BodiesInFlight | None = None):
        self.app = app
        self.in_flight = in_flight or InFlight()
        self.bodies = bodies or BodiesInFlight()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        principal: Principal | None = scope.get("state", {}).get("principal") if scope["type"] == "http" else None
        if principal is None:
            await self.app(scope, receive, send)
            return
        if not counts_in_flight(get_route_path(scope)):
            refused = self.bodies.refusal_for(principal)
            await (_answer(refused) if refused is not None else self.app)(scope, receive, send)
            return
        if not open_files.room_for_a_call():
            await _no_file_left()(scope, receive, send)
            return
        scopes = _scopes(principal)
        call = CallInFlight(self.in_flight, self.in_flight.ceiling_for(scopes, settings.gateway_max_in_flight))
        full = self.in_flight.enter(scopes, settings.gateway_max_in_flight)
        if full is not None:
            await _refusal(principal, full, scopes)(scope, receive, send)
            return
        gateway_calls_in_flight.inc()
        serve_as(call)
        place = CallPlace(lambda: self._leave(scopes, scope["state"].get(BODY_HOLD_STATE_KEY)))
        scope["state"][PLACE_STATE_KEY] = place
        try:
            await self.app(scope, receive, send)
        finally:
            # Also on a cancel (the client went away): a place never given
            # back would shrink the tenant's limit until a restart. The body's bytes stay counted as long
            # as the place does: a stream finishing after its client left still holds the request.
            body: BodyHold | None = scope["state"].get(BODY_HOLD_STATE_KEY)
            if body is not None:
                body.hold()
            place.release()

    def _leave(self, scopes: list[tuple[str, int]], body: BodyHold | None) -> None:
        if body is not None:
            body.release()
        self.in_flight.leave(scopes)
        gateway_calls_in_flight.dec()
