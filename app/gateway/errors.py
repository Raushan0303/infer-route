"""OpenAI-shaped errors for /v1/chat/completions, with the status a client can act on.

Clients (meshloop among them) retry 408, 409, 429 and 5xx and give up on
anything else, so the status must say whose fault it was:

- the caller's request is wrong (validation, an upstream 400/404/413/422)
  -> that 4xx, never a 502, so the client does not retry a request that
  cannot succeed;
- every provider is rate-limited -> 429 with Retry-After in seconds;
- no provider could be tried -> 503; providers tried and failed -> 502;
- the tenant's USD budget cannot fit the call -> 402 insufficient_quota,
  which clients do not retry: nothing changes before the period resets.

The body is {"error": {"message", "type", "param", "code"}}, plus a top-level
"detail" with the same message for callers written against FastAPI errors.
"""
import logging
import math
from datetime import datetime, timezone

from fastapi import Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from app.adapters.errors import FailureKind, ProviderError, redact
from app.budget.estimate import UnpricedModel
from app.budget.ledger import BudgetExceeded, BudgetStoreUnavailable
from app.core.config import settings
from app.gateway.models import UnsupportedValue
from app.ratelimit.outage import LimitsUnavailable
from app.resilience.failover import NoProviderAvailable, ProvidersExhausted
from app.routing.model_pinning import ModelNotServed, UnsupportedInput

logger = logging.getLogger("inferroute")


class GatewayError(Exception):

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
    ):
        super().__init__(message)
        self.status = status
        self.message = message
        self.error_type = error_type
        self.code = code
        self.param = param
        self.headers = headers or {}
        self.extra = extra or {}

    def body(self) -> dict:
        error = {"message": self.message, "type": self.error_type, "param": self.param, "code": self.code}
        error.update(self.extra)
        return {"error": error, "detail": self.message}


async def gateway_error_handler(request: Request, exc: GatewayError) -> JSONResponse:
    request.state.error_code = exc.code  # the span's error.type (app/gateway/middleware.py tracing_middleware)
    return JSONResponse(status_code=exc.status, content=exc.body(), headers=exc.headers)


def _configured_keys() -> tuple[str, ...]:
    return (settings.openai_api_key, settings.anthropic_api_key, settings.groq_api_key)


def _safe(text: str) -> str:
    # Belt and braces: adapters already redact their own key.
    return redact(text, *_configured_keys())


def _format_loc(loc: tuple) -> str:
    """("messages", 0, "content") -> "messages[0].content", without pydantic's union tags."""
    out = ""
    for part in loc:
        if isinstance(part, int):
            out += f"[{part}]"
        elif "[" in part or "(" in part or part in ("str", "int", "float", "bool", "dict"):
            continue  # a union-member tag pydantic adds, not a field name
        else:
            out += f".{part}" if out else part
    return out


def from_validation_error(exc: ValidationError) -> GatewayError:
    first = exc.errors()[0]
    loc = _format_loc(tuple(first.get("loc", ())))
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


def _from_provider_error(e: ProviderError) -> GatewayError:
    return GatewayError(
        e.status, _safe(e.message),
        error_type=e.error_type or "invalid_request_error",
        code=e.code, param=e.param,
        extra={"provider": e.provider_id},
    )


def _retry_after(errors: list[Exception]) -> int:
    # The soonest any provider said it would take requests again; 1 s when none said.
    waits = [e.retry_after_s for e in errors if isinstance(e, ProviderError) and e.retry_after_s is not None]
    return max(1, math.ceil(min(waits))) if waits else 1


def _from_unusable(e: ProviderError) -> GatewayError:
    # Retryable (502): the model, asked again, can answer properly. Each
    # attempt is billed, so the caller decides whether to pay for another.
    # The reply's own code says why it was discarded (schema_validation_failed,
    # schema_enforcement_failed), so a client can tell it from an outage.
    return GatewayError(
        e.status, f"{e.provider_id} answered, but {_safe(e.message)}. The provider billed the reply, so the "
                  "request was not sent to another provider, which would bill again.",
        error_type="server_error", code=e.code or "upstream_error", extra={"provider": e.provider_id},
    )


def _from_unanswered(e: ProviderError) -> GatewayError:
    # Retryable (504 or 502): the caller decides whether to pay for asking again.
    return GatewayError(
        e.status, f"{e.provider_id} did not answer: {_safe(e.message)}. The request had reached it, and it may "
                  "still run it and bill it, so it was not sent to another provider.",
        error_type="server_error", code="upstream_error", extra={"provider": e.provider_id},
    )


def _describe(e: Exception) -> str:
    if isinstance(e, ProviderError):
        return f"{e.provider_id} returned {e.status}: {_safe(e.message)}"
    # Not a provider's answer: its text may name internal hosts and ports.
    return "an error inside the gateway"


def internal_error(exc: Exception) -> GatewayError:
    """A failure of the gateway itself (a component it depends on, or a bug).

    The caller gets a generic 500: the exception's text can name internal
    hosts, ports and library details, and none of it helps the caller. The
    log keeps the detail, under the request id the response carries.
    """
    logger.error("Request failed inside the gateway: %s: %s", type(exc).__name__, _safe(str(exc)), exc_info=exc)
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
    if isinstance(exc, UnpricedModel):
        return GatewayError(400, f"This tenant has a USD budget, and {exc}, so the budget cannot be enforced. "
                                 "Request a model with a known price.", code="model_price_unknown", param="model")
    return None


def _from_held_back(held: list[ProviderError]) -> GatewayError:
    """The refusal of a call the gateway kept back everywhere: the one the caller may retry soonest."""
    soonest = min(held, key=lambda e: e.retry_after_s or 0)
    seconds = max(1, math.ceil(soonest.retry_after_s or 1))
    return GatewayError(soonest.status, f"{soonest.message} ({soonest.provider_id})",
                        error_type=soonest.error_type or "server_error", code=soonest.code,
                        headers={"Retry-After": str(seconds)})


def from_routing_failure(exc: Exception) -> GatewayError:
    """The client-facing error for a request no provider answered."""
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
            seconds = _retry_after(made)
            return GatewayError(429, f"Every provider for this request is rate-limited. Last: {last}",
                                error_type="rate_limit_error", code="rate_limit_exceeded",
                                headers={"Retry-After": str(seconds)})
        return GatewayError(502, f"All providers failed. Last: {last}", error_type="server_error",
                            code="upstream_error")
    if isinstance(exc, NoProviderAvailable):
        return GatewayError(503, str(exc), error_type="server_error", code="no_provider_available")
    return internal_error(exc)


def from_stream_failure(exc: Exception) -> GatewayError:
    """The error event for a stream that failed after its reply started.

    The status line already said 200, so the body is all the client gets:
    it names the provider and says the reply broke off part-way, rather than
    claiming every provider failed (failover is over once a stream starts).
    """
    if isinstance(exc, ProviderError) and exc.kind in (FailureKind.PROVIDER, FailureKind.RATE_LIMITED):
        # A reply that arrived but must not be used has a code saying why
        # (streamed_text_withdrawn, schema_validation_failed): a client can act on it.
        code = exc.code if exc.provider_answered and exc.code else "upstream_error"
        return GatewayError(
            exc.status, f"The reply stopped part-way: {_describe(exc)}",
            error_type="rate_limit_error" if exc.kind == FailureKind.RATE_LIMITED else "server_error",
            code=code, extra={"provider": exc.provider_id},
        )
    if isinstance(exc, (ProviderError, GatewayError)):
        return from_routing_failure(exc)
    # Not a provider's failure: a gateway bug, which must not leak its details.
    return GatewayError(500, "The gateway failed while streaming the reply", error_type="server_error",
                        code="internal_error")
