"""Each call to a provider, seen: a child span, a count, a duration, and a WARNING line when it fails.

Failover hid failed attempts. A request that "auto" moved from a provider
that failed to one that answered was one span, from the second provider, and
a pinned model's provider 5xx wrote no log line at all (OBS-02, OBS-03,
OBS-05). observed() wraps the action FailoverChain runs for each provider,
so every attempt is recorded once, whatever the chain then decides.

The span is a CLIENT span named "chat {model}", a child of the request's
span, with the OpenTelemetry GenAI names (app/observability/genai.py). It is
made only while the request's span is recording, so a gateway with tracing
off makes none. Labels are the provider (the operator's list), the model's
family from the catalog ("other" for a name the catalog lacks: a pinned name
is the caller's) and the outcome, from a fixed list.
"""
import logging
import time
from collections.abc import Awaitable, Callable
from typing import Any

from opentelemetry import trace
from opentelemetry.trace import SpanKind, Status, StatusCode

from app.adapters.errors import FailureKind, ProviderError
from app.observability import genai
from app.observability.access_log import note
from app.observability.log_words import provider_said, reason
from app.observability.logs import EVENT_FIELDS, current_request_state, request_fields
from app.observability.metrics import (
    provider_attempt_duration,
    provider_attempts_total,
    provider_caller_errors_total,
    provider_held_back_total,
)

logger = logging.getLogger("inferroute")

SUCCESS = "success"
CALLER_ERROR = "caller_error"
CANCELLED = "cancelled"
HELD_BACK = "held_back"
# Why the gateway kept a call back, by the code its caller gets. Any other code is the gateway's own load.
_HELD_BACK_CAUSES = {"rate_limit_exceeded": "rate_limited", "provider_overloaded": "overloaded",
                     "upstream_share_exhausted": "share_used_up", "no_provider_available": "unhealthy"}
_MAX_DETAIL = 300  # the start of an error says what went wrong


def attempt_outcome(error: BaseException | None) -> str:
    """How one attempt ended, from a fixed list (the metric label and the span's error.type)."""
    if error is None:
        return SUCCESS
    if not isinstance(error, Exception):
        return CANCELLED
    if not isinstance(error, ProviderError):
        return "gateway_error"  # an adapter bug: counts against the provider, as FailoverChain counts it
    if error.kind == FailureKind.HELD_BACK:
        return HELD_BACK
    if error.kind == FailureKind.UNSUPPORTED:
        return "unsupported"
    if error.kind == FailureKind.CALLER:
        return CALLER_ERROR
    if error.kind == FailureKind.RATE_LIMITED:
        return "rate_limited"
    if error.unanswered:
        return "unanswered"
    if error.billed is not None:
        return "unusable_reply"
    return "provider_error"


def count_held_back(error: ProviderError) -> None:
    """A call the gateway kept from the provider: nothing was sent, so it is no attempt of the provider's."""
    provider_held_back_total.labels(provider=error.provider_id,
                                    cause=_HELD_BACK_CAUSES.get(error.code or "", "gateway_busy")).inc()


def model_family(model: str | None) -> str:
    """The catalog's name for `model` (a dated snapshot as its family), or "other": never a caller's string."""
    from app.routing.model_catalog import MODEL_SPECS
    from app.routing.pricing import EMBEDDING_PRICES, MODEL_PRICES, family_of

    family = family_of(model or "")
    known = family in MODEL_PRICES or family in MODEL_SPECS or family in EMBEDDING_PRICES
    return family if known else "other"


def observed(action: Callable[[Any], Awaitable[Any]], *,
             model_for: Callable[[Any], str], operation: str = genai.CHAT) -> Callable[[Any], Awaitable[Any]]:
    """`action`, recorded per provider. `model_for(provider)` is the model the call asks that provider for.

    `operation`: what the call is, as its span names it (genai.CHAT, genai.EMBEDDINGS).
    """

    async def attempt(provider) -> Any:
        provider_id, model = provider.provider_id, model_for(provider)
        note(provider=provider_id, model=model)  # the access line names the last provider tried
        span = _start_span(provider_id, model, operation)
        started = time.monotonic()
        try:
            result = await action(provider)
        except BaseException as error:
            _record(provider_id, model, error, None, time.monotonic() - started, span)
            raise
        _record(provider_id, model, None, result, time.monotonic() - started, span)
        return result

    return attempt


def _start_span(provider_id: str, model: str, operation: str):
    """A CLIENT span under the request's span, or None when the request is not being traced."""
    parent = trace.get_current_span()
    if not parent.is_recording():
        return None
    return trace.get_tracer("infer-route").start_span(
        f"{operation} {model}", kind=SpanKind.CLIENT,
        attributes={**genai.call_attributes(provider_id, model, operation)},
    )


def _record(provider_id: str, model: str, error: BaseException | None, result: Any, seconds: float, span) -> None:
    outcome = attempt_outcome(error)
    if outcome == HELD_BACK and isinstance(error, ProviderError):
        count_held_back(error)
    else:
        provider_attempts_total.labels(provider=provider_id, model_family=model_family(model), outcome=outcome).inc()
        provider_attempt_duration.labels(provider=provider_id, outcome=outcome).observe(seconds)
    if outcome == CALLER_ERROR:
        provider_caller_errors_total.labels(provider=provider_id,
                                            tenant_id=request_fields().get("tenant_id", "none")).inc()
    if span is not None:
        _end_span(span, outcome, error, result)
    if error is None or outcome == CANCELLED:
        return
    status = getattr(error, "status", None)
    fields = {
        "event": "provider_attempt", "provider": provider_id, "model": model, "outcome": outcome,
        "status": status, "code": reason(getattr(error, "code", None)),
        "type": reason(getattr(error, "error_type", None)), "duration_ms": round(seconds * 1000, 1),
        "detail": _detail(error),
    }
    # An UNSUPPORTED refusal never left the gateway: the next provider is simply tried.
    level = logging.INFO if outcome == "unsupported" else logging.WARNING
    logger.log(level, "Provider attempt failed: %s %s %s (%s)", provider_id, model, outcome, status,
               extra={EVENT_FIELDS: fields})


def _detail(error: BaseException) -> str:
    if isinstance(error, ProviderError):
        text = provider_said(error, (current_request_state() or {}).get("principal"))
    else:
        text = type(error).__name__  # not a provider's answer: its text may name internal hosts
    return text[:_MAX_DETAIL]


def _end_span(span, outcome: str, error: BaseException | None, result: Any) -> None:
    try:
        if error is None:  # status left unset on success, as the conventions ask of a CLIENT span
            span.set_attributes(genai.reply_attributes(result))
        else:
            span.set_attribute(genai.ERROR_TYPE, outcome)
            status = getattr(error, "status", None)
            if isinstance(status, int):
                span.set_attribute(genai.HTTP_STATUS_CODE, status)
            span.set_status(Status(StatusCode.ERROR, outcome))
    finally:
        span.end()
