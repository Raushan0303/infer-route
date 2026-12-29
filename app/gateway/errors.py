"""OpenAI-shaped errors for /v1/chat/completions, with the status a client can act on.

Clients (meshloop among them) retry 408, 409, 429 and 5xx and give up on
anything else, so the status must say whose fault it was:

- the caller's request is wrong (validation, an upstream 400/404/413/422)
  -> that 4xx, never a 502, so the client does not retry a request that
  cannot succeed;
- every provider is rate-limited -> 429 with Retry-After in seconds;
- every provider is overloaded (Claude's 529, a 503), or overloaded and
  rate-limited -> 503 with Retry-After: Claude's 529 is a status clients
  do not retry, and a 502 tells them nothing about waiting;
- no provider could be tried -> 503; providers tried and failed -> 502;
- the tenant's USD budget cannot fit the call -> 402 insufficient_quota,
  which clients do not retry: nothing changes before the period resets.

Every error reply also says whether a provider may have charged for the call
(X-InferRoute-Billed: no, maybe or yes; app/gateway/billing_signal.py), and
the code of one that may have says so too (upstream_timeout_maybe_billed), so
a client never pays twice by retrying on the status alone.

The body is {"error": {"message", "type", "param", "code"}}, plus a top-level
"detail" with the same message for callers written against FastAPI errors.
Every endpoint answers in that shape: FastAPI's own errors (an HTTPException
in a route, an unknown path or method) go through http_error_handler().
"""
import logging
import math
import types
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Annotated, Any, Literal, Union, get_args, get_origin

from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ValidationError
from pydantic.fields import FieldInfo
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.adapters.errors import CONTEXT_LENGTH_EXCEEDED, FailureKind, ProviderError, redact
from app.budget.estimate import UnpricedModel, UnpricedSearch
from app.budget.ledger import BudgetExceeded, BudgetStoreUnavailable
from app.core.config import settings
from app.core.connection_share import PoolBusy
from app.core.foreign_text import repeatable, shortened
from app.core.tenant_storage import DataRefused, StorageFull, WrittenTooMuch
from app.gateway import models as gateway_models
from app.gateway.billing_signal import BILLED_HEADER, SHOULD_RETRY_HEADER, Billed, most
from app.gateway.models import UnsupportedValue
from app.observability.access_log import TOLD_TO_WAIT, note
from app.observability.log_words import place, provider_said, reason, told
from app.observability.logs import current_request_state, request_fields
from app.observability.metrics import gateway_overloaded_total, storage_refused_total
from app.ratelimit.outage import LimitsUnavailable
from app.resilience.failover import NoProviderAvailable, ProvidersExhausted
from app.routing.config_registry import ConfigLookupFailed, RoutingConfigNotFound, RoutingConfigUnusable
from app.routing.model_pinning import ModelNotServed, UnsupportedInput

logger = logging.getLogger("inferroute")


# The longest message a caller reads. The gateway's own words fit; what they repeat of a request, or of a
# provider's answer, may not.
MAX_MESSAGE_CHARS = 800


class GatewayError(Exception):
    """An error reply. Every one is built here, so this is where what it repeats is bounded (EDGE-U1).

    Any field may hold the caller's own text (a misspelt field's name) or a
    provider's (its code), of any length, and may hold half of a letter,
    which no reply can carry.
    """

    def __init__(
        self,
        status: int,
        message: str,
        *,
        error_type: str = "invalid_request_error",
        code: str | None = None,
        param: str | None = None,
        headers: dict[str, str] | None = None,
        extra: dict | None = None,
        billed: Billed = "no",
    ):
        message = repeatable(message, MAX_MESSAGE_CHARS)
        super().__init__(message)
        self.status = status
        self.message = message
        self.error_type = repeatable(error_type)
        self.code = repeatable(code) if code else code
        self.param = repeatable(param) if param else param
        self.headers = headers or {}
        self.extra = extra or {}
        # The request's x_routing (its attempts trail), on an error routing reached: set by the route.
        self.routing: dict | None = None
        # Whether a provider may have charged for the call (app/gateway/billing_signal.py).
        self.billed: Billed = billed

    def body(self) -> dict:
        error = {"message": self.message, "type": self.error_type, "param": self.param, "code": self.code}
        error.update(self.extra)
        if self.billed != "no":
            # Said in the body too: a stream's error event has no header to carry it.
            error["billed"] = self.billed
        body = {"error": error, "detail": self.message}
        if self.routing:
            body["x_routing"] = self.routing
        return body


async def gateway_error_handler(request: Request, exc: GatewayError) -> JSONResponse:
    request.state.error_code = reason(exc.code)  # the span's error.type (app/gateway/middleware.py TracingMiddleware)
    # BilledHeaderMiddleware keeps the larger of this and what the request recorded.
    return JSONResponse(status_code=exc.status, content=exc.body(), headers={**exc.headers, BILLED_HEADER: exc.billed})


# The OpenAI error type and code for an HTTP status FastAPI raised with only a text.
_TYPE_AND_CODE = {
    400: ("invalid_request_error", "invalid_value"),
    401: ("authentication_error", "unauthorized"),
    403: ("permission_error", "forbidden"),
    404: ("invalid_request_error", "not_found"),
    405: ("invalid_request_error", "method_not_allowed"),
    409: ("invalid_request_error", "conflict"),
    413: ("invalid_request_error", "request_too_large"),
    422: ("invalid_request_error", "invalid_value"),
    429: ("rate_limit_error", "rate_limit_exceeded"),
    500: ("server_error", "internal_error"),
    502: ("server_error", "upstream_error"),
    503: ("server_error", "service_unavailable"),
    504: ("server_error", "timeout"),
}


def from_http_exception(exc: StarletteHTTPException) -> GatewayError:
    """An HTTPException (a route's, or Starlette's 404 and 405) as OpenAI's error, its status and headers kept."""
    default = ("server_error", "internal_error") if exc.status_code >= 500 else ("invalid_request_error", None)
    error_type, code = _TYPE_AND_CODE.get(exc.status_code, default)
    message = exc.detail if isinstance(exc.detail, str) and exc.detail else f"HTTP {exc.status_code}"
    return GatewayError(exc.status_code, message, error_type=error_type, code=code, headers=dict(exc.headers or {}))


async def http_error_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    return await gateway_error_handler(request, from_http_exception(exc))


def add_framework_error_handlers(app) -> None:
    """Answer FastAPI's and Starlette's own errors (HTTPException, 404, 405, parameter validation) in OpenAI's shape."""
    app.add_exception_handler(StarletteHTTPException, http_error_handler)
    app.add_exception_handler(RequestValidationError, request_validation_handler)
    app.add_exception_handler(PoolBusy, pool_busy_handler)
    app.add_exception_handler(DataRefused, data_refused_handler)
    app.add_exception_handler(StorageFull, storage_refused_handler)
    app.add_exception_handler(WrittenTooMuch, storage_refused_handler)


async def pool_busy_handler(request: Request, exc: PoolBusy) -> JSONResponse:
    """No Postgres connection came free for a read or write of the caller's: nothing was stored, and a retry may do."""
    logger.warning("Refused, for want of a Postgres connection: %s", exc)
    gateway_overloaded_total.labels(cause="postgres_connections").inc()
    return await gateway_error_handler(request, GatewayError(
        503, "The gateway's Postgres connections are all in use, and nothing of this request was stored. Try again "
             "shortly", error_type="server_error", code="gateway_overloaded", headers={"Retry-After": "1"}))


async def data_refused_handler(request: Request, exc: DataRefused) -> JSONResponse:
    """Postgres itself refused what the caller sent, which the checks before it let through: no retry can store it."""
    logger.error("Postgres refused a caller's data that the gateway's own checks had let through: %s", exc)
    return await gateway_error_handler(request, GatewayError(
        400, f"{exc}. Nothing was stored, and it would be refused again", code="invalid_value"))


async def storage_refused_handler(request: Request, exc: StorageFull | WrittenTooMuch) -> JSONResponse:
    """The tenant is at a limit of its own (app/core/tenant_storage.py), and nothing of the request was stored.

    Full is a 403, which clients do not retry: only a deletion, or a larger
    plan, changes it. Too much written lately is a 429, and passes.
    """
    storage_refused_total.labels(store=exc.store.name, tenant_id=request_fields().get("tenant_id", "none")).inc()
    if isinstance(exc, WrittenTooMuch):
        error = GatewayError(429, f"{exc}. Nothing was stored; try again in {exc.retry_after_s} s",
                             error_type="rate_limit_error", code="storage_write_limit",
                             headers={"Retry-After": str(exc.retry_after_s)},
                             extra={"limit_bytes": exc.limit, "retry_after": exc.retry_after_s})
    else:
        error = GatewayError(403, f"{exc}. Nothing was stored. {exc.store.how_to_make_room}",
                             error_type="permission_error", code="storage_full",
                             extra={"limit_bytes": exc.limit, "used_bytes": exc.used, "needed_bytes": exc.needed})
    return await gateway_error_handler(request, error)


async def request_validation_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    """A route parameter FastAPI could not read: the caller's 400, named, as chat's own validation is."""
    errors = exc.errors()
    first = _deepest(errors) if errors else {}
    loc = _format_loc(tuple(part for part in first.get("loc", ()) if part not in ("body", "query", "path")))
    error = GatewayError(400, f"Invalid value for {loc or 'request'}: {first.get('msg', 'invalid')}",
                         code="invalid_value", param=loc or None)
    return await gateway_error_handler(request, error)


_SECRET_SETTING_SUFFIXES = ("_key", "_token", "_secret")


def _configured_keys() -> tuple[str, ...]:
    """Every secret in the settings, found by its name, so one added later is redacted too (SEC-G18).

    It was the three provider keys; the semantic cache's embedding key and
    the gateway's own tokens and secrets were not.
    """
    return tuple(value for name, value in vars(settings).items()
                 if name.endswith(_SECRET_SETTING_SUFFIXES) and isinstance(value, str) and len(value) >= 8)


def _safe(text: str) -> str:
    # Belt and braces: adapters already redact their own key.
    return redact(text, *_configured_keys())


def _format_loc(loc: tuple, root: Any = None) -> str:
    """("messages", 0, "content") -> "messages[0].content": the path the caller wrote, without pydantic's labels.

    Where a union picks a member, pydantic adds a label to the location: a
    model member's class name (tool_choice's "NamedToolChoice"), a type for
    any other member ("str", "list[tagged-union[TextPart,ImagePart]]"), or a
    discriminated union's tag (a content part's "text"). The same strings can
    be keys the caller sent (logit_bias {"Message": 1}), so the walk follows
    `root`'s annotations and drops a part only where the type is a union.
    Without a root (a route parameter FastAPI read) only a part shaped like a
    type label is dropped, and a key that spells a class name is always kept.
    """
    out = ""
    here = root  # the annotation of the value at this point of the path; None when not known
    for part in loc:
        if isinstance(part, int):
            out += f"[{part}]"
            here = _item_type(here)
            continue
        is_label, member = _union_label(here, part)
        if is_label or (here is None and _looks_like_type_label(part)):
            here = member
            continue
        out += f".{part}" if out else part
        here = _child_type(here, part)
    return out


def _looks_like_type_label(part: str) -> bool:
    # Wire names and the keys callers send are never these in practice.
    return "[" in part or "(" in part or part in ("str", "int", "float", "bool", "dict")


def _bare(annotation: Any) -> tuple[Any, str | None]:
    """`annotation` without Annotated or Optional, and the discriminator an Annotated gave it."""
    discriminator = None
    while True:
        origin = get_origin(annotation)
        if origin is Annotated:
            discriminator = next((item.discriminator for item in annotation.__metadata__
                                  if isinstance(item, FieldInfo) and isinstance(item.discriminator, str)),
                                 discriminator)
            annotation = get_args(annotation)[0]
        elif _is_union(origin) and len(members := _non_null(annotation)) == 1:
            annotation = members[0]
        else:
            return annotation, discriminator


def _is_union(origin: Any) -> bool:
    # `A | B` (PEP 604) has its own origin, types.UnionType, before Python 3.14;
    # only 3.14 makes it typing.Union. The models write their unions that way.
    return origin is Union or origin is types.UnionType


def _non_null(union: Any) -> tuple[Any, ...]:
    return tuple(member for member in get_args(union) if member is not type(None))


def _is_model(annotation: Any) -> bool:
    return isinstance(annotation, type) and issubclass(annotation, BaseModel)


def _union_label(here: Any, part: str) -> tuple[bool, Any]:
    """Whether `part` is the label a union at `here` gives its member, and that member (None when not known)."""
    union, discriminator = _bare(here)
    if not _is_union(get_origin(union)):
        return False, None
    members = _non_null(union)
    if discriminator:
        return True, next((member for member in members if _has_tag(member, discriminator, part)), None)
    member = next((member for member in members if _labels(member, part)), None)
    return (True, member) if member is not None else (_looks_like_type_label(part), None)


def _labels(member: Any, part: str) -> bool:
    """Whether pydantic labels this union member `part`: a model by its class name, any other type by its kind."""
    bare, _ = _bare(member)
    if _is_model(bare):
        return part == bare.__name__
    origin = get_origin(bare) or bare
    kind = "literal" if origin is Literal else getattr(origin, "__name__", "")
    return bool(kind) and (part == kind or part.startswith(f"{kind}["))


def _has_tag(member: Any, discriminator: str, tag: str) -> bool:
    bare, _ = _bare(member)
    field = bare.model_fields.get(discriminator) if _is_model(bare) else None
    return field is not None and tag in get_args(field.annotation)


def _child_type(here: Any, part: str) -> Any:
    """The annotation of a model's field `part` (by name or alias); None under anything else, such as a dict's key."""
    bare, _ = _bare(here)
    if not _is_model(bare):
        return None
    for name, field in bare.model_fields.items():
        if part in (name, field.alias):
            # A discriminator on the field itself is kept on FieldInfo, not in the annotation.
            return Annotated[field.annotation, field] if field.discriminator else field.annotation
    return None


def _item_type(here: Any) -> Any:
    bare, _ = _bare(here)
    return get_args(bare)[0] if get_origin(bare) is list and get_args(bare) else None


def _validated_model(exc: ValidationError) -> type[BaseModel] | None:
    """The request model that raised `exc`: pydantic titles the error after it."""
    candidate = getattr(gateway_models, exc.title, None)
    return candidate if _is_model(candidate) else None


def _deepest(errors: Sequence[Any]) -> dict:
    """The error to report: the one deepest in the body, the first among equals.

    A value that fits no branch of a union gets one error per branch. For
    content given as a list with a bad key in a part, the string branch's
    error ("Input should be a valid string") comes first and names no key;
    the list branch's names the very key, deeper in.
    """
    return max(errors, key=lambda error: len(error.get("loc", ())))


def from_validation_error(exc: ValidationError) -> GatewayError:
    first = _deepest(exc.errors(include_url=False))
    loc = _format_loc(tuple(first.get("loc", ())), _validated_model(exc))
    original = (first.get("ctx") or {}).get("error")
    if isinstance(original, UnsupportedValue):
        param = f"{loc}.{original.param}" if loc and original.param else (loc or original.param)
        return GatewayError(400, str(original), code=original.code, param=param)
    if first.get("type") == "extra_forbidden":
        return GatewayError(400, f"Unrecognized request argument supplied: {loc}",
                            code="unsupported_parameter", param=loc)
    if first.get("type") == "missing":
        return GatewayError(400, f"Missing required parameter: {loc}", code="missing_required_parameter",
                            param=loc)
    return GatewayError(400, f"Invalid value for {loc or 'request'}: {first.get('msg', 'invalid')}",
                        code="invalid_value", param=loc or None)


# The most of a provider's own words the log keeps, for a tenant whose text may stand there (log_words.py).
_MAX_LOGGED_CHARS = 4000

# What a caller reads in place of a provider's own error text (SEC-G18), by
# the provider's status. What may be logged of the text itself is, under the request's id.
_PROVIDER_STATUS_WORDS = {
    400: "refused the request as invalid",
    401: "refused the gateway's credentials",
    402: "refused the call for the gateway's account (billing)",
    403: "refused the call for the gateway's account (permission)",
    404: "does not know the model or resource the request names",
    408: "timed out reading the request",
    409: "refused the request as conflicting",
    413: "refused the request as too large",
    422: "could not process the request",
    429: "is rate-limiting the gateway",
    529: "is overloaded",
}


def _caller():
    """Whose request is being served, for what the log may say (app/observability/log_words.py)."""
    return (current_request_state() or {}).get("principal")


def _provider_words(e: ProviderError) -> str:
    """The message a caller reads for `e`: the gateway's own words, or a fixed text where the provider wrote it.

    A provider's error text can name internal hosts, org or project ids and
    keys the gateway does not know to redact (a vLLM server's, a proxy's).
    The fixed text keeps what a caller acts on: the status, and the code and
    param, which the error carries in its own fields. A hosted provider's words
    about the request itself (a 400, 413 or 422) do go to the caller, redacted:
    nobody else can correct the request, and the log is not the caller's to
    read (WIRE-P6).
    """
    if not e.provider_text:
        return _safe(e.message)
    logger.warning("Provider %s answered %s (type %s, code %s, param %s): %s", e.provider_id, e.status,
                   reason(e.error_type), reason(e.code), place(e.param),
                   shortened(_safe(provider_said(e, _caller())), _MAX_LOGGED_CHARS))
    if e.code == CONTEXT_LENGTH_EXCEEDED:
        return "the prompt is longer than the model's context window"
    if e.caller_text:
        return f"{e.provider_id} refused the request: {_safe(e.caller_text)}"
    words = _PROVIDER_STATUS_WORDS.get(e.status) or (
        "is unavailable" if e.status in (502, 503, 504) else f"failed (HTTP {e.status})")
    return (f"the provider {words}. The gateway's log says more under this response's X-Request-Id")


def _from_provider_error(e: ProviderError) -> GatewayError:
    return GatewayError(
        e.status, _provider_words(e),
        error_type=e.error_type or "invalid_request_error",
        code=e.code, param=e.param,
        extra={"provider": e.provider_id},
    )


def _retry_after(errors: list[Exception]) -> int:
    # The soonest any provider said it would take requests again; 1 s when none said.
    waits = [e.retry_after_s for e in errors if isinstance(e, ProviderError) and e.retry_after_s is not None]
    return max(1, math.ceil(min(waits))) if waits else 1


def _from_unusable(e: ProviderError) -> GatewayError:
    # A 502, as before: the model, asked again, can answer properly. The
    # provider billed the reply (X-InferRoute-Billed: yes), so the caller,
    # not its client library, decides whether to pay for another. The
    # reply's own code says why it was discarded (schema_validation_failed,
    # schema_enforcement_failed), so a client can tell it from an outage.
    return GatewayError(
        e.status, f"{e.provider_id} answered, but {_safe(e.message)}. The provider billed the reply, so the "
                  "request was not sent to another provider, which would bill again.",
        error_type="server_error", code=e.code or "upstream_error", extra={"provider": e.provider_id},
        billed="yes",
    )


# The codes of an attempt that reached the provider and got no answer: it may
# still run the call and bill it (X-InferRoute-Billed: maybe).
UPSTREAM_TIMEOUT_MAYBE_BILLED = "upstream_timeout_maybe_billed"  # 504: no answer in time
UPSTREAM_DISCONNECTED_MAYBE_BILLED = "upstream_disconnected_maybe_billed"  # 502: the connection dropped
# A stream that broke off after its 200: the provider was writing the reply, and bills what it wrote.
STREAM_CUT_OFF_MAYBE_BILLED = "stream_cut_off_maybe_billed"


# A call the gateway ended because it was stopping (a deploy, a restart), so clients and alerts do not read it as the
# provider's failure.
GATEWAY_STOPPING = "gateway_stopping"  # 503: nothing ran, so it may be sent again at once
GATEWAY_STOPPED_MAYBE_BILLED = "gateway_stopped_maybe_billed"  # 504: a provider had it
GATEWAY_STOPPED = "gateway_stopped"  # 504: part of it may have been done


def ended_by_stop(what: str, billed: Billed, *, said: str = "nothing was billed") -> GatewayError:
    """The reply of a call the gateway ended to stop. Another instance, or this one once it is back, can take it again.
    `said`: what a call that no provider had cost all the same."""
    if billed == "no":
        return GatewayError(503, f"The gateway is stopping (a deploy or a restart) and ended the {what} before anything "
                                 f"ran it, so {said}. Send it again", error_type="server_error",
                            code=GATEWAY_STOPPING, headers={"Retry-After": "1"})
    return GatewayError(504, f"The gateway stopped (a deploy or a restart) before the {what} was finished. The provider "
                             "had the request and may still run it and bill it, so asking again may be billed again",
                        error_type="server_error", code=GATEWAY_STOPPED_MAYBE_BILLED, billed=billed)


def cut_by_the_server() -> GatewayError:
    """The reply of a call the server itself cancelled, once the time after ended_by_stop's was over too: it was not
    waiting for a provider (a slow store, say), so nothing says how far it got."""
    return GatewayError(504, "The gateway stopped (a deploy or a restart) before the request was finished, and part of "
                             "it may have been done", error_type="server_error", code=GATEWAY_STOPPED,
                        headers={SHOULD_RETRY_HEADER: "false"})


def _from_unanswered(e: ProviderError) -> GatewayError:
    # The status stays a 504 (a timeout) or a 502 (a dropped connection), so
    # an older client works as before; the code and X-InferRoute-Billed say
    # the call may be billed, and meshloop does not retry it on its own.
    code = UPSTREAM_TIMEOUT_MAYBE_BILLED if e.status == 504 else UPSTREAM_DISCONNECTED_MAYBE_BILLED
    # provider_answered: the reply came, and the gateway itself failed on it (app/routing/routing_service.py).
    what = "'s reply could not be used" if e.provider_answered else " did not answer"
    return GatewayError(
        e.status, f"{e.provider_id}{what}: {_safe(e.message)}. The request had reached it, and it may "
                  "still run it and bill it, so it was not sent to another provider. Asking again may be "
                  "billed again.",
        error_type="server_error", code=code, extra={"provider": e.provider_id}, billed="maybe",
    )


def _only_busy(errors: list[Exception]) -> bool:
    """True when at least one provider is overloaded and every other is overloaded or rate-limited.

    Each will take requests again soon, so the caller should wait and retry:
    a 503 with Retry-After, rather than a 502 that says nothing about waiting.
    """
    busy = [e for e in errors if isinstance(e, ProviderError) and (e.overloaded or e.kind == FailureKind.RATE_LIMITED)]
    return len(busy) == len(errors) and any(e.overloaded for e in busy)


def _describe(e: Exception) -> str:
    if isinstance(e, ProviderError):
        return f"{e.provider_id} returned {e.status}: {_provider_words(e)}"
    # Not a provider's answer: its text may name internal hosts and ports.
    return "an error inside the gateway"


def internal_error(exc: Exception) -> GatewayError:
    """A failure of the gateway itself (a component it depends on, or a bug).

    The caller gets a generic 500: the exception's text can name internal
    hosts, ports and library details, and none of it helps the caller. The
    log keeps the detail, under the request id the response carries.
    """
    logger.error("Request failed inside the gateway: %s: %s", type(exc).__name__, _safe(told(exc, _caller())),
                 exc_info=exc)
    return GatewayError(500, "The gateway failed to serve this request", error_type="server_error",
                        code="internal_error")


def budget_exceeded(exc: BudgetExceeded) -> GatewayError:
    scope = exc.scope
    remaining = max(0.0, scope.cap_usd - exc.spent_usd - exc.reserved_usd)
    resets = datetime.fromtimestamp(scope.resets_at, timezone.utc).isoformat()
    return GatewayError(
        402,
        f"Budget exceeded: this request can cost up to ${exc.requested_usd:.6f}, and the {scope.level}'s "
        f"{scope.period_word} budget of ${scope.cap_usd:.2f} has ${remaining:.6f} left "
        f"(${exc.spent_usd:.6f} spent, ${exc.reserved_usd:.6f} held by calls in flight). It resets at {resets}.",
        error_type="insufficient_quota", code="budget_exceeded",
        extra={
            "scope": scope.level, "period": scope.period, "cap_usd": scope.cap_usd,
            "spent_usd": exc.spent_usd, "reserved_usd": exc.reserved_usd,
            "requested_usd": exc.requested_usd, "resets_at": scope.resets_at,
        },
    )


def limits_unavailable(exc: LimitsUnavailable) -> GatewayError:
    """A 503 for a limit that could not be checked, with when to ask again (meshloop retries a 503 after it)."""
    return GatewayError(503, f"The {exc.limit} for this request could not be checked (its store is unavailable), "
                             "so the request is refused rather than run unmetered. Retry after the Retry-After "
                             "seconds.", error_type="server_error", code="limits_unavailable",
                        headers={"Retry-After": str(exc.retry_after_s)})


def _from_budget_failure(exc: Exception) -> GatewayError | None:
    if isinstance(exc, BudgetExceeded):
        return budget_exceeded(exc)
    if isinstance(exc, BudgetStoreUnavailable):
        # Only capped tenants reach this: an uncapped one never waits on the store.
        return limits_unavailable(LimitsUnavailable("USD budget", exc.retry_after_s))
    if isinstance(exc, UnpricedSearch):
        return GatewayError(400, f"This tenant has a USD budget, and {exc}, so the budget cannot be enforced. "
                                 "Leave out web_search_options.", code="model_price_unknown",
                            param="web_search_options")
    if isinstance(exc, UnpricedModel):
        return GatewayError(400, f"This tenant has a USD budget, and {exc}, so the budget cannot be enforced. "
                                 "Request a model with a known price.", code="model_price_unknown", param="model")
    return None


# The refusals that follow from what the caller's own key and plan have left.
_OWN_LIMIT_CODES = frozenset({"budget_exceeded", "model_price_unknown", "quota_exceeded", "request_exceeds_quota",
                              "limits_unavailable"})


def refused_by_own_limits(exc: Exception) -> bool:
    """Whether the call was refused by its caller's own budget or quota: another key with the same request may pass."""
    error = exc if isinstance(exc, GatewayError) else _from_budget_failure(exc)
    return error is not None and error.code in _OWN_LIMIT_CODES


def _from_held_back(held: list[ProviderError]) -> GatewayError:
    """The refusal of a call the gateway kept back everywhere: the one the caller may retry soonest."""
    soonest = min(held, key=lambda e: e.retry_after_s or 0)
    if soonest.code != "gateway_overloaded":  # that one is the gateway's own
        note(provider=soonest.provider_id)
    if all(e.tenants_own_wait for e in held):
        note(cause=TOLD_TO_WAIT)
    seconds = max(1, math.ceil(soonest.retry_after_s or 1))
    return GatewayError(soonest.status, f"{soonest.message} ({soonest.provider_id})",
                        error_type=soonest.error_type or "server_error", code=soonest.code,
                        headers={"Retry-After": str(seconds)})


def from_routing_failure(exc: Exception) -> GatewayError:
    """The client-facing error for a request no provider answered, with a Retry-After wherever there is a wait to give."""
    return _with_retry_after(_routing_error(exc), exc)


def _with_retry_after(error: GatewayError, exc: Exception) -> GatewayError:
    """A 503 always says when to try again; a 502 does when an upstream said (RR-9).

    A 503 means nothing could take the call now: the wait is the soonest
    breaker test, or 1 s when nothing says. A 502
    means providers were tried and failed: a client is told to wait only
    when one of them gave a wait. A 502 with nothing to say keeps the
    client's own backoff, with its jitter, rather than a made-up second:
    an account out of credit is a 502 that waiting does not fix.
    """
    if "Retry-After" in error.headers or error.status not in (502, 503):
        return error
    seconds = _wait_from(exc)
    if seconds is None and error.status == 503:
        seconds = 1.0
    if seconds is not None:
        error.headers["Retry-After"] = str(max(1, math.ceil(seconds)))
    return error


def _wait_from(exc: Exception) -> float | None:
    """The wait the failure itself carries, if any: a breaker's, or an upstream's own."""
    if isinstance(exc, (NoProviderAvailable, ConfigLookupFailed)):
        return exc.retry_after_s
    errors = exc.errors if isinstance(exc, ProvidersExhausted) else [exc]
    waits = [e.retry_after_s for e in errors if isinstance(e, ProviderError) and e.retry_after_s is not None]
    return min(waits) if waits else None


def _routing_error(exc: Exception) -> GatewayError:
    if isinstance(exc, GatewayError):
        return exc
    budget_error = _from_budget_failure(exc)
    if budget_error is not None:
        return budget_error
    if isinstance(exc, ProviderError):
        if exc.kind in (FailureKind.CALLER, FailureKind.UNSUPPORTED):
            return _from_provider_error(exc)
        if exc.unanswered:
            return _from_unanswered(exc)
        if exc.billed is not None:
            return _from_unusable(exc)
        exc = ProvidersExhausted([exc.provider_id], [exc])
    if isinstance(exc, ModelNotServed):
        return GatewayError(404, str(exc), code="model_not_found", param="model")
    if isinstance(exc, RoutingConfigNotFound):
        return GatewayError(404, str(exc), code="routing_config_not_found")
    if isinstance(exc, RoutingConfigUnusable):
        return GatewayError(422, str(exc), code="routing_config_unusable")
    if isinstance(exc, ConfigLookupFailed):
        return GatewayError(503, "The tenant's routing config (X-Config-Id) could not be read, so the request was "
                                 "not routed without it. Retry after the Retry-After seconds.",
                            error_type="server_error", code="routing_config_unavailable")
    if isinstance(exc, UnsupportedInput):
        return GatewayError(400, str(exc), code="unsupported_content", param=exc.param)
    if isinstance(exc, ProvidersExhausted):
        made = exc.upstream_errors
        if not made and exc.held_back:
            # Nothing was sent, and some provider could take it later: the gateway was busy, or the tenant's share was used.
            return _from_held_back(exc.held_back)
        if not made:
            # No provider could take the request as written: the caller's 400.
            return _from_provider_error(exc.errors[-1])
        if exc.caller_error is not None:
            # Every provider tried for an auto request refused it: its 4xx, never a 502.
            return _from_provider_error(exc.caller_error)
        last = _describe(made[-1])
        if exc.all_rate_limited:
            # A call that shared another's answer made no attempt, which is what names the provider.
            note(provider=exc.tried[-1])
            seconds = _retry_after(made)
            return GatewayError(429, f"Every provider for this request is rate-limited. Last: {last}",
                                error_type="rate_limit_error", code="rate_limit_exceeded",
                                headers={"Retry-After": str(seconds)})
        if _only_busy(made):
            seconds = _retry_after(made)
            return GatewayError(503, f"Every provider for this request is overloaded. Last: {last}",
                                error_type="server_error", code="provider_overloaded",
                                headers={"Retry-After": str(seconds)})
        # A failure that is not a provider's answer (a bug while an attempt
        # ran) does not say whether the request went out: it may be billed.
        unknown = any(not isinstance(e, ProviderError) for e in made)
        return GatewayError(502, f"All providers failed. Last: {last}", error_type="server_error",
                            code="upstream_error", billed="maybe" if unknown else "no")
    if isinstance(exc, NoProviderAvailable):
        return GatewayError(503, str(exc), error_type="server_error", code="no_provider_available")
    return internal_error(exc)


def from_stream_failure(exc: Exception) -> GatewayError:
    """The error event for a stream that failed after its reply started.

    The status line already said 200, so the body is all the client gets:
    it names the provider and says the reply broke off part-way, rather than
    claiming every provider failed (failover is over once a stream starts).
    """
    if isinstance(exc, ProviderError) and exc.code == GATEWAY_STOPPED_MAYBE_BILLED:
        return ended_by_stop("reply", "maybe")
    if isinstance(exc, ProviderError) and exc.kind in (FailureKind.PROVIDER, FailureKind.RATE_LIMITED):
        # A reply that arrived but must not be used has a code saying why
        # (streamed_text_withdrawn, schema_validation_failed): a client can act
        # on it, and the provider billed it. Any other break came while the
        # provider was writing the reply, which it bills: maybe billed.
        unusable = exc.provider_answered and exc.code
        return GatewayError(
            exc.status, f"The reply stopped part-way: {_describe(exc)}",
            error_type="rate_limit_error" if exc.kind == FailureKind.RATE_LIMITED else "server_error",
            code=exc.code if unusable else STREAM_CUT_OFF_MAYBE_BILLED, extra={"provider": exc.provider_id},
            billed="yes" if exc.billed is not None else "maybe",
        )
    if isinstance(exc, GatewayError):
        return exc
    if isinstance(exc, ProviderError):
        error = from_routing_failure(exc)
        # The reply had started, so the provider was writing it. The code says so too, in place of its own
        # (context_length_exceeded, or none): a client that reads only codes must not take this for a free refusal.
        error.billed = most(error.billed, "maybe")
        error.code = STREAM_CUT_OFF_MAYBE_BILLED
        return error
    # Not a provider's failure: a gateway bug, which must not leak its details. The reply had started.
    return GatewayError(500, "The gateway failed while streaming the reply", error_type="server_error",
                        code="internal_error", billed="maybe")
