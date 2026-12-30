import asyncio
import ipaddress
import logging
from collections.abc import Callable
from fastapi import Request
from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse
from starlette.routing import get_route_path
from starlette.types import ASGIApp, Message, Receive, Scope, Send
from app.auth.authenticator import Authenticator, Principal, bearer_token, is_loopback_host
from app.core.config import settings
from app.core.open_calls import OpenCalls
from app.gateway.attribution import REQUEST_ID_HEADER, new_request_id
from app.gateway.body import (
    BODY_HOLD_STATE_KEY,
    JSON_SCAN_STATE_KEY,
    SCAN_STEP_BYTES,
    BodiesInFlight,
    BodyHold,
    JsonScan,
)
from app.gateway.errors import GatewayError, cut_by_the_server, limits_unavailable
from app.gateway.in_flight import RETRY_AFTER_S
from app.gateway.reply import PIECE_BYTES, ReplyInPieces, announced_length
from app.observability import genai
from app.observability.access_log import PROBES_AND_SCRAPES, error_cause, noted, route_template, shown_path
from app.gateway.write_deadline import mark_admitted
from app.observability.log_words import reason
from app.observability.metrics import rate_limit_rejected_total
from app.observability.trace_context import TraceContext
from app.ratelimit.outage import LimitsUnavailable, outage_mode
from app.ratelimit.token_bucket import BucketSize

logger = logging.getLogger("inferroute")

# Reachable without a key: liveness and readiness, for a load balancer. They
# answer anyone with their status only; the details are for the operator
# (app/gateway/routes.py health()).
PUBLIC_PATHS = frozenset({"/v1/health", "/v1/health/live", "/v1/health/ready"})
# The Prometheus scrape: every tenant's spend, so in keys mode it needs the
# metrics token or the admin token, never a tenant's key.
METRICS_PATH = "/metrics"
# A model call: its span is a Langfuse "generation" (TracingMiddleware).
CHAT_PATH = "/v1/chat/completions"
# Headers a reverse proxy or a tunnel (nginx, ngrok, cloudflared) adds: a
# request carrying one did not start on this machine.
_PROXY_HEADERS = ("forwarded", "x-forwarded-for", "x-forwarded-host", "x-real-ip", "cf-connecting-ip",
                  "true-client-ip")

TRACE_ID_HEADER = "X-Trace-Id"
SPAN_ID_HEADER = "X-Span-Id"

# Response headers a browser client may read.
CORS_EXPOSED_HEADERS = ("X-Request-Id", TRACE_ID_HEADER, SPAN_ID_HEADER, "X-RateLimit-Remaining", "Retry-After",
                        "X-InferRoute-Billed", "x-should-retry")


def cors_options(allow_origins: str) -> dict:
    """CORSMiddleware options from the comma-separated origins setting.

    Empty (the default): no web page may call the gateway; agents call it
    server to server. "*" lets any page call it, never with credentials:
    with both, any site a user visits could make calls as that user.
    """
    origins = [origin.strip() for origin in allow_origins.split(",") if origin.strip()]
    return {
        "allow_origins": origins,
        "allow_credentials": bool(origins) and "*" not in origins,
        "allow_methods": ["*"],
        "allow_headers": ["*"],
        "expose_headers": list(CORS_EXPOSED_HEADERS),
    }


class RequestIdMiddleware:
    """X-Request-Id on every response: errors, 401s, 429s and crashes included.

    Pure ASGI and outermost, so a response no other layer produced (an
    unhandled exception) still carries the id, as an OpenAI-shaped 500.
    The same id is the usage row's request_id.
    """

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request_id = new_request_id()
        scope.setdefault("state", {})["request_id"] = request_id
        started = False

        async def send_with_id(message: Message) -> None:
            nonlocal started
            if message["type"] == "http.response.start":
                started = True
                MutableHeaders(scope=message)[REQUEST_ID_HEADER] = request_id
            await send(message)

        try:
            await self.app(scope, receive, send_with_id)
        except Exception:
            if started:
                raise
            logger.exception("Unhandled error serving request %s", request_id)
            error = GatewayError(500, "The gateway failed to serve this request", error_type="server_error",
                                 code="internal_error")
            response = JSONResponse(status_code=500, content=error.body(),
                                    headers={REQUEST_ID_HEADER: request_id, **_trace_headers(scope)})
            await response(scope, receive, send)


def _trace_headers(scope: Scope) -> dict[str, str]:
    """The trace TraceContextMiddleware placed the request in, for a response it never saw (a crash)."""
    trace: TraceContext | None = scope.get("state", {}).get("trace")
    if trace is None:
        return {}
    return {TRACE_ID_HEADER: trace.trace_id, SPAN_ID_HEADER: trace.span_id}


class StopMiddleware:
    """Counts the calls being served, for a stop to end and to wait for (app/core/open_calls.py).

    A call it could not end where it waits is cancelled by the server a few
    seconds later: that call's reply is written here, inside the layers that
    add the request id and what was billed, and not by the server, whose bare
    500 has neither.
    """

    def __init__(self, app: ASGIApp, open_calls: OpenCalls):
        self.app = app
        self.open_calls = open_calls

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        started = False

        async def watched_send(message: Message) -> None:
            nonlocal started
            started = started or message["type"] == "http.response.start"
            await send(message)

        with self.open_calls.serving():
            try:
                await self.app(scope, receive, watched_send)
            except asyncio.CancelledError:
                if started or not self.open_calls.ended:
                    raise
                logger.warning("The server cancelled request %s at the end of a stop",
                               scope.get("state", {}).get("request_id"))
                await _answer(cut_by_the_server())(scope, receive, send)


def body_limit_for(path: str) -> int:
    """The largest request body `path` takes, in bytes."""
    if path == "/v1/chat/completions":
        return settings.max_body_bytes_chat
    if path == "/v1/embeddings" or path.startswith("/v1/rag/"):
        return settings.max_body_bytes_embeddings
    return settings.max_body_bytes_default


def json_values_limit_for(path: str) -> int:
    """The most JSON keys and values a body to `path` may hold."""
    if path == "/v1/embeddings" or path.startswith("/v1/rag/"):
        return settings.max_json_values_embeddings
    return settings.max_json_values


class BodySizeLimitMiddleware:
    """Refuses a request body that costs too much, before it fills the gateway's memory or holds its event loop.

    A body is read whole, then parsed and validated into several copies, so
    without limits one caller can exhaust the gateway with a few requests.
    Four limits, each checked as the body arrives:

    - its bytes, by endpoint: a 413. A declared Content-Length over the limit
      is refused before a byte of the body is read; a body sent without one
      (chunked) is counted and refused at the chunk that passes it;
    - its JSON values and nesting: a 400 (app/gateway/body.py, JsonScan);
    - the memory of all the bodies held at once: a 429 for the caller's own
      share, a 503 for the whole process. Counted until the client has read
      the response, which counts too (ReplyInPieces), or until the body is
      refused;
    - the time it takes to arrive: a 408. A body that never ends would hold
      its bytes, and its call's place among the calls in flight, for good.

    Pure ASGI: every route reads its body through the counted receive(), which
    raises the refusal. Nothing is counted for a request refused earlier (a
    bad key, a rate limit): its body is never read.
    """

    def __init__(self, app: ASGIApp, limit_for: Callable[[str], int] = body_limit_for,
                 bodies: BodiesInFlight | None = None):
        self.app = app
        self._limit_for = limit_for
        self.bodies = bodies or BodiesInFlight()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path = get_route_path(scope)
        limit = self._limit_for(path)
        header = Headers(scope=scope).get("content-length", "")
        declared = int(header) if header.isdigit() else 0
        body = _ArrivingBody(self.bodies, scope, declared=declared, limit=limit, max_values=json_values_limit_for(path))
        reply = ReplyInPieces(send, body.hold_reply)
        if declared > limit:
            await _answer(_too_large(limit))(scope, receive, reply)
            return

        started = False
        refusal: GatewayError | None = None

        async def counted_receive() -> Message:
            message = await body.next_message(receive)
            if message["type"] == "http.request":
                await body.take(message.get("body", b""))
            return message

        async def watched_send(message: Message) -> None:
            nonlocal started, refusal
            if message["type"] == "http.response.start":
                refusal = body.refusal_of_reply(announced_length(message))
                if refusal is not None:
                    raise _ReplyRefused(refusal)
                started = True
            await reply(message)

        try:
            try:
                await self.app(scope, counted_receive, watched_send)
            except Exception:
                # A layer or a route that reads the body in a task group wraps the refusal in an exception
                # group, and one that does not unwrap it (body.py does) ends up here.
                refusal = refusal or body.refusal
                if started or refusal is None:
                    raise
            # Once the exception is gone, and with it the app's hold on the reply that is not sent: the answer may
            # have to wait for earlier replies to be read.
            if refusal is not None:
                await _answer(refusal)(scope, receive, reply)
        finally:
            body.done()


class _ReplyRefused(Exception):
    """Ends the app's call at the start of a reply that finds no room, and says inside what the caller gets instead."""

    def __init__(self, refusal: GatewayError):
        self.refusal = refusal


class _ArrivingBody:
    """One request's body as its chunks come in, held to the limits: each raises the GatewayError for the one it breaks."""

    def __init__(self, bodies: BodiesInFlight, scope: Scope, *, declared: int, limit: int, max_values: int):
        self._bodies = bodies
        self._scope = scope
        self._declared = declared
        self._limit = limit
        self._received = 0
        self._arrive_by: float | None = None  # set when the body is first asked for
        self._arrived = False
        self._scan = JsonScan(max_values=max_values, max_depth=settings.max_json_depth)
        scope.setdefault("state", {})[JSON_SCAN_STATE_KEY] = self._scan
        self._hold: BodyHold | None = None
        self.refusal: GatewayError | None = None

    async def next_message(self, receive: Receive) -> Message:
        """`receive()`'s message, within the time the whole body has to arrive."""
        if self.refusal is not None:
            raise self.refusal
        if self._arrived:
            return await receive()  # the client leaving, which may be waited for as long as the call lasts
        if self._arrive_by is None:
            self._arrive_by = asyncio.get_running_loop().time() + settings.body_read_timeout_s
        timeout = asyncio.timeout_at(self._arrive_by)
        try:
            async with timeout:
                message = await receive()
        except TimeoutError:
            if not timeout.expired():
                raise  # the server's own, not this limit's
            raise self._refuse(_too_slow()) from None
        self._arrived = not message.get("more_body", False)
        return message

    async def take(self, chunk: bytes) -> None:
        if self.refusal is not None:
            raise self.refusal  # read on after the refusal: the same answer, and nothing more is counted
        try:
            await self._take(chunk)
        except GatewayError as error:
            self._refuse(error)
            raise

    async def _take(self, chunk: bytes) -> None:
        self._received += len(chunk)
        if self._received > self._limit:
            raise _too_large(self._limit)
        self._hold_bytes()  # what was declared, at the first chunk: refused before the rest is read
        for start in range(0, len(chunk), SCAN_STEP_BYTES):
            if start:
                await asyncio.sleep(0)
            self._scan.feed(chunk[start:start + SCAN_STEP_BYTES])
        self._hold_bytes()

    def _hold_bytes(self) -> None:
        """Count what the body takes in memory, for the caller auth named; a 429 or 503 when that is too much."""
        # Its texts once in Python, and its bytes: as they came, then as the provider's client writes them.
        arrived = self._received + self._scan.held_bytes
        self._holding().grow_to(announced=max(2 * self._declared, arrived), arrived=arrived)

    def _holding(self) -> BodyHold:
        state = self._scope.setdefault("state", {})
        if self._hold is None:
            self._hold = state[BODY_HOLD_STATE_KEY] = BodyHold(self._bodies, state.get("principal"))
        return self._hold

    def refusal_of_reply(self, size: int) -> GatewayError | None:
        """The answer in place of a reply too large for what is left. Only to a GET, which did nothing and costs nothing
        to send again, and only now: before the reply begins nobody knows its size."""
        if size <= PIECE_BYTES or self._scope["method"] not in ("GET", "HEAD"):
            return None
        return self._holding().refusal_of_reply(size)

    def hold_reply(self, size: int) -> None:
        """Of a call without a body too: a GET's reply can be as large."""
        self._holding().hold_reply(size)

    def _refuse(self, error: GatewayError) -> GatewayError:
        """The answer from now on. What came in is not kept, so it counts no more: while it still did, bodies that
        arrived together refused each other, where all but one fitted."""
        self.refusal = error
        if self._hold is not None:
            self._hold.give_back()
        return error

    def done(self) -> None:
        if self._hold is not None:
            self._hold.release()


def _answer(error: GatewayError) -> JSONResponse:
    return JSONResponse(status_code=error.status, content=error.body(), headers=error.headers)


def _too_slow() -> GatewayError:
    return GatewayError(408, f"The request body did not arrive within {settings.body_read_timeout_s:g} s. Send the "
                             "request again", code="request_timeout", headers={"Retry-After": str(RETRY_AFTER_S)})


def _too_large(limit: int) -> GatewayError:
    return GatewayError(413, f"The request body is larger than this endpoint takes ({limit} bytes)",
                        code="request_too_large")


class TraceContextMiddleware:
    """Every request joins a W3C trace, and every response says which one (X-Trace-Id, X-Span-Id).

    The caller's traceparent is honoured when valid; otherwise the request
    starts a new trace (app/observability/trace_context.py). Pure ASGI, and
    outside auth and rate limiting, so their 401s and 429s carry the trace id
    too, with tracing on or off: the id is also the usage row's trace_id.
    TracingMiddleware adds the span when tracing is on.
    """

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        app_state = getattr(scope.get("app"), "state", None)
        trace = TraceContext.from_headers(
            headers.get("traceparent"), headers.get("tracestate"),
            sampled=getattr(app_state, "tracing_ctx", None) is not None,
        )
        state = scope.setdefault("state", {})
        state["trace"] = trace
        state["trace_id"] = trace.trace_id

        async def send_with_trace(message: Message) -> None:
            if message["type"] == "http.response.start":
                response_headers = MutableHeaders(scope=message)
                response_headers[TRACE_ID_HEADER] = trace.trace_id
                response_headers[SPAN_ID_HEADER] = trace.span_id  # the span TracingMiddleware recorded, if any
            await send(message)

        await self.app(scope, receive, send_with_trace)


def get_authenticator(app) -> Authenticator:
    """The app's authenticator (built at startup), or one built from settings on first use."""
    authenticator = getattr(app.state, "auth", None)
    if authenticator is None:
        from app.auth.setup import build_authenticator
        authenticator = app.state.auth = build_authenticator()
    return authenticator


def _arrived_on_loopback(request: Request) -> bool:
    """False only when the connection provably reached a non-loopback interface.

    scope["server"] is the local address the socket accepted on: 0.0.0.0
    binding shows the real interface (a LAN address for a LAN client). Test
    transports put a hostname there, which proves nothing either way.
    """
    server = request.scope.get("server")
    host = server[0] if server else None
    if not host or not _is_ip(host):
        return True
    return is_loopback_host(host)


def _is_ip(host: str) -> bool:
    try:
        ipaddress.ip_address(host.strip("[]").split("%")[0])
    except ValueError:
        return False
    return True


def client_address(request: Request) -> str | None:
    """The caller's address, as the server saw it (behind a trusted proxy, uvicorn's --proxy-headers)."""
    client = request.scope.get("client")
    return client[0] if client else None


class UntrustedProxyNotice:
    """Says in the log, once per peer, that a proxy's X-Forwarded-For is being ignored (SEC-N2).

    Behind a load balancer the gateway was not told of, every caller has the
    balancer's address and shares its limits on failed authentications, and
    nothing said so. Any client can send the header, so few peers are named.
    """

    MOST_PEERS = 10

    def __init__(self) -> None:
        self._named: set[str] = set()

    def look_at(self, request: Request) -> None:
        forwarded = ",".join(request.headers.getlist("x-forwarded-for"))
        peer = client_address(request)
        if not forwarded or not peer or peer in self._named or len(self._named) >= self.MOST_PEERS:
            return
        # From a trusted proxy, uvicorn has already put one of the header's addresses in the peer's place.
        if peer.lower() in {_host_name(address) for address in forwarded.split(",")}:
            return
        self._named.add(peer)
        logger.warning("Requests from %s carry X-Forwarded-For, which is ignored: that address is not a trusted "
                       "proxy, so every caller behind it counts as one for the limits on failed authentications. If "
                       "it is your load balancer, name it in INFERROUTE_TRUSTED_PROXIES", peer)


_untrusted_proxies = UntrustedProxyNotice()


def open_mode_refusal(request: Request) -> str | None:
    """Why open mode may not trust this request, or None when it provably comes from this machine.

    Open mode spends the provider keys for anyone it serves, so each way a
    caller elsewhere could reach a loopback socket is closed: a LAN interface,
    a proxy or tunnel on this host, a DNS-rebinding page (its Host is its own
    name), and a web page the developer has open (its Origin is the page's).
    """
    if not _arrived_on_loopback(request):
        return "it reached a network interface, not loopback"
    client = client_address(request)
    if client and _is_ip(client) and not is_loopback_host(client):
        return f"it came from {client}, not from this machine"
    proxied = next((name for name in _PROXY_HEADERS if name in request.headers), None)
    if proxied:
        return f"it came through a proxy or tunnel (it carries {proxied})"
    host = _host_name(request.headers.get("host", ""))
    if host not in _names(settings.open_mode_allowed_hosts):
        return f"its Host header names {host!r}, which INFERROUTE_OPEN_MODE_ALLOWED_HOSTS does not list"
    origin = request.headers.get("origin")
    if origin is not None and origin.rstrip("/").lower() not in _names(settings.cors_allow_origins):
        return f"it came from the web page {origin!r}, which INFERROUTE_CORS_ALLOW_ORIGINS does not list"
    return None


def _host_name(host_header: str) -> str:
    """The name in a Host header, without its port: "[::1]:8070" -> "::1", "localhost:8070" -> "localhost"."""
    host = host_header.strip().lower()
    if host.startswith("["):
        return host[1:host.index("]")] if "]" in host else host
    return host.rsplit(":", 1)[0] if host.count(":") == 1 else host


def _names(setting: str) -> set[str]:
    return {name.strip().rstrip("/").lower() for name in setting.split(",") if name.strip()}


def _refuse_untrusted_open_mode_caller(request: Request) -> None:
    reason = open_mode_refusal(request)
    if reason:
        raise GatewayError(
            403, f'auth_mode "open" serves only callers on this machine, and this request is not one: {reason}. '
                 "Set INFERROUTE_AUTH_MODE=keys to serve other callers",
            error_type="permission_error", code="open_mode_loopback_only")


def route_path(request: Request) -> str:
    """The path the router matches: the request's path without the prefix of uvicorn --root-path.

    Behind --root-path /api, uvicorn hands the app "/api/metrics" (request.url.path)
    with root_path "/api", and the router strips the prefix to serve /metrics.
    Every access check compares this path, so the route served and the rule
    applied are always the same one.
    """
    return get_route_path(request.scope)


# The calls a key may make on what the registry last said of it, while the registry cannot be asked: they
# store nothing for the tenant, so what a deletion promises (tenant_deletion.repeat_deletion_after_s, built on
# key_cache_ttl_s) holds. Every other route needs Postgres itself.
STALE_KEY_PATHS = frozenset({CHAT_PATH, "/v1/embeddings", "/v1/models"})


async def _authorize(request: Request) -> Principal | None:
    """The caller of a keyed route, or None for the metrics scrape. Raises GatewayError (401/403/429/503)."""
    authenticator = get_authenticator(request.app)
    authorization = request.headers.get("authorization")
    address = client_address(request)
    _untrusted_proxies.look_at(request)
    if route_path(request) == METRICS_PATH:
        if not (authenticator.mode == "open" and open_mode_refusal(request) is None):
            authenticator.authorize_scrape(authorization, address=address)
        return None
    if authenticator.mode == "open" and not authenticator.is_admin_token(bearer_token(authorization)):
        _refuse_untrusted_open_mode_caller(request)
    principal = await authenticator.authenticate(authorization, on_loopback=_arrived_on_loopback(request),
                                                 address=address, stale_ok=route_path(request) in STALE_KEY_PATHS)
    if authenticator.mode == "keys" and not principal.is_admin and route_path(request) in _api_doc_paths(request.app):
        raise GatewayError(403, "The API schema and docs need the admin token", error_type="permission_error",
                           code="admin_required")
    if not principal.may_reach(request.method, route_path(request)):
        raise GatewayError(403, f"A {principal.role} token may not call this endpoint", error_type="permission_error",
                           code="insufficient_scope")
    return principal


def _api_doc_paths(app) -> set[str]:
    """FastAPI's schema and its viewers (/openapi.json, /docs, /redoc): a map of every route, the admin ones too.

    In keys mode they are the operator's; in open mode every caller is the
    developer on this machine, so they stay open.
    """
    paths = {app.openapi_url, app.docs_url, app.redoc_url}
    if app.docs_url:
        paths.add(app.swagger_ui_oauth2_redirect_url)
    return paths - {None}


class AuthMiddleware:
    """Sets request.state.principal and request.state.tenant_id, or answers 401/403/429/503 here.

    Pure ASGI, as every layer here is: Starlette's BaseHTTPMiddleware runs the app in a task of its own and
    hands each chunk of a stream over between the two. Three layers of it were a third to a half of what a
    streamed chunk cost the gateway (PERF-R3-STREAMS).
    """

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        request = Request(scope)
        if request.method != "OPTIONS" and route_path(request) not in PUBLIC_PATHS:
            mark_admitted(request)  # before the key is checked: a write's deadline counts from here
            try:
                principal = await _authorize(request)
            except GatewayError as error:
                await _answer(error)(scope, receive, send)
                return
            if principal is not None:
                request.state.principal = principal
                request.state.tenant_id = principal.tenant_id
        await self.app(scope, receive, send)


def _buckets(principal: Principal) -> list[tuple[str, BucketSize | None]]:
    """The tenant's bucket (sized by its plan, else the default) and the key's own, if it has one."""
    rpm = principal.tenant_limits.requests_per_minute
    buckets = [(principal.tenant_id, BucketSize.per_minute(rpm) if rpm else None)]
    if principal.key_id and principal.key_limits.requests_per_minute:
        buckets.append((f"{principal.tenant_id}:key:{principal.key_id}",
                        BucketSize.per_minute(principal.key_limits.requests_per_minute)))
    return buckets


def _rate_limited(principal: Principal, result) -> JSONResponse:
    rate_limit_rejected_total.labels(tenant_id=principal.tenant_id).inc()
    error = GatewayError(429, "Rate limit exceeded", error_type="rate_limit_error", code="rate_limit_exceeded",
                         extra={"retry_after": result.retry_after})
    body = error.body()
    body["retry_after"] = result.retry_after  # the old top-level field, for existing clients
    return JSONResponse(
        status_code=429, content=body,
        headers={"X-RateLimit-Remaining": str(result.remaining), "Retry-After": str(result.retry_after)},
    )


class RateLimitMiddleware:
    """Takes a token from the tenant's bucket and its key's, or answers 429 (or 503) here."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        state = scope.get("state") or {}
        principal = state.get("principal")
        rate_limiter = getattr(scope["app"].state, "rate_limiter", None) if scope["type"] == "http" else None
        # No principal: a public path. The admin is the operator, not a tenant.
        if rate_limiter is None or principal is None or principal.is_admin:
            await self.app(scope, receive, send)
            return
        refusal, remaining = await _take_token(rate_limiter, principal)
        if refusal is not None:
            await refusal(scope, receive, send)
            return

        async def send_with_remaining(message: Message) -> None:
            if message["type"] == "http.response.start" and remaining is not None:
                MutableHeaders(scope=message)["X-RateLimit-Remaining"] = str(remaining)
            await send(message)

        await self.app(scope, receive, send_with_remaining)


async def _take_token(rate_limiter, principal: Principal) -> tuple[JSONResponse | None, int | None]:
    """(the refusal, or None; what the tenant has left, or None when the limiter does not know)."""
    remaining, known = None, True
    # The plan's choice for a Redis outage, if it made one; None leaves it to the setting.
    on_outage = outage_mode("rate_limit_on_outage", None, principal.key_limits, principal.tenant_limits)
    for bucket, size in _buckets(principal):
        # A default-sized call by a plan without a choice keeps its old shape: check(tenant_id).
        options = {name: value for name, value in (("size", size), ("on_outage", on_outage)) if value}
        try:
            result = await rate_limiter.check(bucket, **options)
        except LimitsUnavailable as e:
            return _answer(limits_unavailable(e)), None
        if not result.allowed:
            return _rate_limited(principal, result), None
        # A limiter that could not reach Redis does not know what the tenant has left.
        known = known and not getattr(result, "failed_open", False) and not getattr(result, "counted_locally", False)
        remaining = result.remaining if remaining is None else min(remaining, result.remaining)
    return None, remaining if known else None


class TracingMiddleware:
    """Records the request as a span in the trace TraceContextMiddleware placed it in.

    The span ends when the response starts. A streamed reply's cost is known
    only at its end, so a stream ends its span itself (after it has
    recorded its usage) through request.state.end_trace_span.

    A probe or a scrape gets none: nobody looks one up, and its failure is on its access line.
    """

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        tracing_ctx = getattr(scope["app"].state, "tracing_ctx", None) if scope["type"] == "http" else None
        trace: TraceContext | None = (scope.get("state") or {}).get("trace")
        if tracing_ctx is None or trace is None or get_route_path(scope) in PROBES_AND_SCRAPES:
            await self.app(scope, receive, send)
            return
        request = Request(scope)
        span = _start_span(tracing_ctx, trace, request)
        ended = started = False

        def end_span() -> None:
            nonlocal ended
            if not ended:
                ended = True
                tracing_ctx.end_span(span)

        def end_unless_the_stream_does() -> None:
            if not getattr(request.state, "stream_ends_trace_span", False):
                end_span()

        async def watched_send(message: Message) -> None:
            nonlocal started
            if message["type"] != "http.response.start":
                await send(message)
                return
            started, status = True, message["status"]
            try:
                await send(message)
            except _ReplyRefused as refused:
                status, request.state.error_code = refused.refusal.status, reason(refused.refusal.code)
                raise
            finally:
                _record_response(tracing_ctx, span, request, status)
                end_unless_the_stream_does()

        request.state.end_trace_span = end_span
        try:
            with tracing_ctx.active(span):  # each provider attempt is a child span of this one
                await self.app(scope, receive, watched_send)
        except Exception:
            if not started:
                tracing_ctx.set_llm_attributes(span, status_code=500, error_type="internal_error",
                                               error_cause="internal")
            raise
        finally:
            end_unless_the_stream_does()


def _start_span(tracing_ctx, trace: TraceContext, request: Request):
    span = tracing_ctx.start_span(
        name=f"{request.method} {shown_path(request.url.path)}",
        trace_id=trace.trace_id,
        parent_id=trace.parent_id,
        attributes={
            genai.HTTP_REQUEST_METHOD: request.method,
            # The path, without the query string: it is the caller's text, and the trace store is shared.
            genai.URL_PATH: shown_path(request.url.path),
            genai.URL_SCHEME: request.url.scheme,
            genai.TENANT_ID: getattr(request.state, "tenant_id", "anonymous"),
            genai.REQUEST_ID: getattr(request.state, "request_id", None) or "",
        },
        # A model call is a Langfuse "generation", the one type that keeps a model, usage and cost.
        observation_type="generation" if route_path(request) == CHAT_PATH else "span",
    )
    # Upstream calls are children of this span, and X-Span-Id names it.
    trace.span_id = span.span_id
    request.state.trace_span = span
    return span


def _record_response(tracing_ctx, span, request: Request, status: int) -> None:
    """The status the caller got, and for a failure what failed (OBS-03).

    A failed request carries error.type, the gateway's error code
    (gateway_error_handler notes it) or else the status, and error_cause,
    the access line's cause. Whether that makes the span an ERROR is
    is_failure's call: a 4xx is not (app/observability/tracing_backend.py).
    The provider and model last tried, which the route records only for a
    reply, come from the attempts' notes (app/observability/attempts.py).
    """
    fields: dict = {"status_code": status, "http_route": route_template(request.scope)}
    tried = noted()
    if status >= 400:
        code = getattr(request.state, "error_code", None)
        fields["error_type"] = code or str(status)
        fields["error_cause"] = tried.get("cause") or error_cause(status, code,
                                                                  provider_tried=bool(tried.get("provider")))
    if not span.provider and tried.get("provider"):
        fields["provider"] = tried["provider"]
    if not span.request_model and tried.get("model"):
        fields["request_model"] = tried["model"]
    tracing_ctx.set_llm_attributes(span, **fields)
