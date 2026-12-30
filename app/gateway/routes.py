import asyncio
import json
import math
import re
import time
import logging
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

import anyio
from contextlib import asynccontextmanager, nullcontext
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import ValidationError
from app.adapters.errors import ProviderError
from app.auth.authenticator import Principal, default_tenant_limits
from app.auth.keys import Limits
from app.budget.estimate import (
    UnpricedModel,
    attempt_bound_usd,
    bound_counts_a_fallback,
    token_bound,
)
from app.budget.hold import BoundSettings, BudgetHold, open_hold, open_spend_hold
from app.budget.ledger import BudgetStoreUnavailable, budget_scopes
from app.cache.policy import CachePolicy
from app.gateway.access import (
    admin_named_tenant_id,
    current_principal,
    readable_tenant_id,
    require_admin,
    require_admin_reader,
    require_key_scope,
    require_tenant,
    tenant_with_scope,
)
from app.gateway.attribution import METADATA_HEADER, TooMuchMetadata, merged_metadata, metadata_allowance
from app.gateway.billing_signal import SHOULD_RETRY_HEADER, mark_billed
from app.gateway.call_deadline import REQUEST_TIMEOUT_HEADER, bounded_call, requested_deadline_s, stoppable
from app.gateway.bodies import (
    McpRegisterBody,
    PromoteBody,
    RagQueryBody,
    parse_body,
    refuse_unknown_fields,
    tool_arguments,
)
from app.gateway.embeddings import (
    EMBEDDING_MODELS,
    EmbeddingInput,
    EMBEDDING_PROVIDER,
    answered_embeddings,
    check_embedding_model_allowed,
    embeddings_reply,
    input_tokens_bound,
    read_embedding_request,
    token_inputs,
)
from app.gateway.errors import (
    GatewayError,
    ended_by_stop,
    from_routing_failure,
    from_stream_failure,
    from_validation_error,
    limits_unavailable,
)
from app.gateway.in_flight import PLACE_STATE_KEY
from app.gateway.input_estimate import estimated_input_tokens
from app.gateway.middleware import client_address, get_authenticator, open_mode_refusal
from app.gateway.models import (
    InferRouteRequest,
    InferRouteResponse,
    InferRouteUsage,
    TextPart,
    UnsupportedValue,
    check_namespace,
    message_text,
)
from app.gateway.openai_format import chat_completion, routing_block
from app.gateway.body import (
    BODY_HOLD_STATE_KEY,
    BodyHold,
    hold_vectors,
    let_others_run,
    read_chat_body,
    read_json_object,
)
from app.gateway.request_caps import check_chat_counts
from app.gateway.streaming import ChatCompletionStream, EventStreamResponse, StreamResult
from app.gateway.tenancy import upstream_id_for
from app.gateway.text_check import refuse_lone_surrogates, refuse_unstorable
from app.gateway.billing_context import (
    GATEWAY_INTERNAL,
    BillingContext,
    GatewayCall,
    billing_scope,
    current_billing,
    set_billing,
)
from app.mcp.grants import tool_granted
from app.observability.access_log import error_cause, note, noted
from app.observability.build import build_details
from app.gateway import usage_writer
from app.gateway.usage_writer import _kept_in_one_write, _log_usage
from app.gateway.write_deadline import WriteDeadline
from app.observability.log_words import may_quote, told
from app.observability.metrics import (
    gateway_overloaded_total,
    quota_exceeded_total,
    request_total,
    request_duration,
    storage_refused_total,
    rag_augmented_total,
    rag_context_tokens,
    time_to_first_token,
    unanswered_attempts_total,
    unusable_replies_total,
)
from app.observability.trace_context import TraceContext
from app.observability.usage_metrics import record_billed_usage
from app.core.connection_share import PoolBusy
from app.core.tenant_storage import DataRefused
from app.core.database import db
from app.core.config import settings
from app.rag.counted import counting_documents
from app.rag.embeddings import EmbeddingCall, held_bytes
from app.rag.fencing import context_prefix, fenced_documents
from app.rag.store import DocumentIdTaken
from app.ratelimit.outage import LimitsUnavailable, outage_mode
from app.ratelimit.quota import UNLIMITED, QuotaHold, QuotaResult
from app.resilience.attempts_trail import collect_attempts
from app.resilience.billable_attempts import (
    collect_billable_attempts,
    report_billable_attempt,
    report_cancelled_attempt,
)
from app.resilience.in_flight import default_requests_per_minute
from app.resilience.upstream_share import WEIGHT_HEADER, plan_weight
from app.routing.config_registry import (
    ConfigLookupFailed,
    InvalidRoutingConfig,
    RoutingConfig,
    config_from_body,
)
from app.routing.model_pinning import is_auto_model, parse_model, serving_providers
from app.routing.pricing import (
    PRICE_VERSION,
    CallCost,
    PricedPart,
    embedding_cost,
    embedding_unit_prices,
    price_for,
    priced_parts,
    total_cost,
)
from app.routing.routing_service import RouteInputs
from app.routing.strategies import ProviderHealth

logger = logging.getLogger("inferroute")
router = APIRouter()


def _get_tracing_ctx(request: Request):
    return getattr(request.app.state, "tracing_ctx", None)


def _get_trace_span(request: Request):
    return getattr(request.state, "trace_span", None)


def _record_llm_trace(request: Request, response, provider: str, cache_hit: bool = False,
                      routing_decision: str = "", complexity: str = "", rag_metadata: dict = None,
                      cost: CallCost | None = None, usage: InferRouteUsage | None = None):
    """Record LLM-specific attributes on the current trace span.

    `usage` overrides the reply's (a stream that broke off has no reply).
    """
    tracing_ctx = _get_tracing_ctx(request)
    span = _get_trace_span(request)
    if tracing_ctx is None or span is None:
        return

    usage = usage or getattr(response, "usage", None) or InferRouteUsage(input_tokens=0, output_tokens=0)

    attributes = dict(
        model=getattr(response, "model", "") or "",
        provider=provider,
        finish_reason=getattr(response, "finish_reason", None) or "",
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        cache_read_tokens=usage.cache_read_tokens,
        cache_write_tokens=usage.cache_write_tokens,
        cache_hit=cache_hit,
        routing_decision=routing_decision,
        complexity=complexity or "",
        tenant_id=getattr(request.state, "tenant_id", "anonymous"),
    )
    if cost is not None:
        attributes["cost"] = cost.usd  # None when the price is unknown
        attributes["cost_status"] = cost.status

    if rag_metadata:
        attributes["rag_namespace"] = rag_metadata.get("namespace", "")
        attributes["rag_retrieved"] = rag_metadata.get("retrieved", 0)
        attributes["rag_context_tokens"] = rag_metadata.get("context_tokens", 0)

    if may_quote(current_principal(request)):
        internal_request = getattr(request.state, "internal_request", None)
        prompt_text = " ".join(message_text(m) for m in internal_request.messages) if internal_request else ""
        attributes["prompt"] = prompt_text[:2000]
        attributes["completion"] = (getattr(response, "content", None) or "")[:2000]

    tracing_ctx.set_llm_attributes(span, **attributes)


def _build_trace_headers(request: Request) -> dict | None:
    """traceparent (and tracestate) for upstream calls: children of this request's span (W3C)."""
    trace: TraceContext | None = getattr(request.state, "trace", None)
    return trace.upstream_headers() if trace is not None else None


def _quota_scopes(principal: Principal) -> list[tuple[str, str, dict]]:
    """(label, counter scope, check() limits): the tenant's, and the key's when its record caps tokens.

    A plan that sets no token limit passes none, so the enforcer applies the
    gateway-wide default.
    """
    plan = principal.tenant_limits
    tenant_limits = {name: value for name, value in
                     (("daily_limit", plan.daily_tokens), ("monthly_limit", plan.monthly_tokens))
                     if value is not None}
    scopes = [("tenant", principal.tenant_id, tenant_limits)]
    key = principal.key_limits
    if principal.key_id and (key.daily_tokens or key.monthly_tokens):
        scopes.append(("API key", f"{principal.tenant_id}:key:{principal.key_id}",
                       {"daily_limit": key.daily_tokens or UNLIMITED,
                        "monthly_limit": key.monthly_tokens or UNLIMITED}))
    return scopes


class QuotaHolds:
    """The tokens one call holds against its token quotas (the tenant's, and its key's), until it settles."""

    def __init__(self, holds: list[QuotaHold]):
        self._holds = holds

    async def settle(self, usage: InferRouteUsage) -> None:
        """Count what a served reply used. Never raises: the reply goes back regardless.

        A reply whose usage nobody can read counts every held token, as money does: its zeros are not counts.
        """
        if not usage.reported:
            await self.settle_held()
            return
        await self._each(lambda hold: hold.settle(usage.input_tokens + usage.output_tokens))

    async def settle_held(self) -> None:
        """Count every held token as used: an attempt the provider got and never answered may have used them all.

        The same rule _unanswered_charge applies to money. Without
        it, a tenant limited by token quotas alone could run any number of
        paid calls that time out, and each would give its tokens back.
        """
        await self._each(lambda hold: hold.settle(hold.tokens))

    async def release(self) -> None:
        """Nothing reached a provider (an error before any call, a cache hit): give every held token back."""
        await self._each(lambda hold: hold.release())

    async def _each(self, step) -> None:
        for hold in self._holds:
            with anyio.CancelScope(shield=True):  # a client that hangs up must not strand its hold
                try:
                    await step(hold)
                except Exception as e:  # a quota store outage must not lose a reply
                    logger.warning("Quota settle failed (non-fatal): %s", e)


async def _reserve_quota(request: Request, principal: Principal, tokens: int, *,
                         fallback_counted: bool = False, served: bool = True) -> QuotaHolds:
    """The quota's hard stop, BEFORE any provider is called: let the call in and hold `tokens`.

    Checking after the call (as before) threw away replies that were already
    billed; checking without holding let concurrent calls all see the same
    room. Raises the 429 when a scope is used up, and the 503 when Redis
    cannot be asked and the plan refuses then. `fallback_counted`: `tokens`
    includes a refusal fallback's attempt (the 400 for a call too large says
    so). `served` False: no provider serves the model, so nothing can run and
    an outage is no reason to refuse: the router's 404 tells the caller its mistake.
    """
    quota_enforcer = getattr(request.app.state, "quota_enforcer", None)
    if quota_enforcer is None:
        return QuotaHolds([])
    held: list[QuotaHold] = []
    # The plan's choice for a Redis outage, if it made one; None leaves it to the setting.
    on_outage = outage_mode("quota_on_outage", None, principal.key_limits, principal.tenant_limits)
    for label, scope, limits in _quota_scopes(principal):
        try:
            result, hold = await quota_enforcer.reserve(scope, tokens, **limits, on_outage=on_outage)
        except LimitsUnavailable as e:
            await QuotaHolds(held).release()
            if not served:
                return QuotaHolds([])
            raise limits_unavailable(e) from None
        except BaseException:  # cancelled while the key's hold was taken: the tenant's would stay counted
            await QuotaHolds(held).release()
            raise
        if hold is not None:
            held.append(hold)
        if not result.allowed:
            await QuotaHolds(held).release()
            quota_exceeded_total.labels(tenant_id=principal.tenant_id).inc()
            if result.exceeds_limit:
                raise _larger_than_quota(label, tokens, fallback_counted=fallback_counted)
            raise GatewayError(
                429, _quota_refusal_message(label, result),
                error_type="rate_limit_error", code="quota_exceeded",
                headers={"Retry-After": str(result.retry_after_s)},
                extra={
                    "daily_remaining": result.daily_remaining,
                    "monthly_remaining": result.monthly_remaining,
                    "reset_at": result.reset_at,
                    "retry_at": result.retry_at,
                    "held_by_calls_in_flight": result.held_by_calls_in_flight,
                },
            )
    return QuotaHolds(held)


def _quota_refusal_message(label: str, result: QuotaResult) -> str:
    if result.held_by_calls_in_flight:
        return (f"Token quota for this {label} is held by calls still in flight; it fits once they finish. "
                "Retry after the Retry-After seconds.")
    return f"Token quota exceeded for this {label}"


def _larger_than_quota(label: str, tokens: int, *, fallback_counted: bool = False) -> GatewayError:
    """A call whose token bound is more than a whole quota window: a 400, since no reset makes room for it.

    A 429 would have meshloop wait and retry a call that can never fit. When
    the bound counts a refusal fallback's attempt, the input and the output
    cap both count twice, so either can be what fills it: the message says so,
    and what else helps.
    """
    if fallback_counted:
        advice = ("That includes a second attempt by a server-side refusal fallback model, which runs if the "
                  "first model declines, so the input and the output cap both count twice. Send less input or "
                  "a lower max_tokens (without one, the output cap is the provider's default), or ask the "
                  "gateway's operator to raise the quota or to turn refusal fallbacks off "
                  "(INFERROUTE_ANTHROPIC_REFUSAL_FALLBACKS).")
    else:
        advice = "Send less input, or (on a chat call) a lower max_tokens."
    return GatewayError(
        400, f"This call can count up to {tokens} tokens against this {label}'s token quota, more than its "
             f"whole daily or monthly limit. {advice}",
        code="request_exceeds_quota", extra={"requested_tokens": tokens})


def _bound_candidates(request: Request) -> list[ProviderHealth]:
    """The providers a chat call's budget and quota bounds cover: its routing config's targets, else every one.

    A config target asks for its own model, which can cost more than any
    provider's default, so the bound over the defaults alone would not
    cover it (set by _resolve_routing_config).
    """
    targets = getattr(request.state, "config_targets", None)
    if targets is not None:
        return targets
    registry = getattr(request.app.state, "registry", None)
    return registry.get_all() if registry else []


def _chat_bound_counts_a_fallback(request: Request, internal_request: InferRouteRequest) -> bool:
    return bound_counts_a_fallback(internal_request, _bound_candidates(request))


def _chat_model_served(request: Request, internal_request: InferRouteRequest) -> bool:
    providers = _bound_candidates(request)
    return bool(serving_providers(parse_model(internal_request.model, providers), providers))


def _chat_token_bound(request: Request, internal_request: InferRouteRequest) -> int:
    return token_bound(
        internal_request, _bound_candidates(request),
        bytes_per_token=settings.budget_bytes_per_token,
        tokens_per_image=settings.budget_tokens_per_image,
        assumed_output_tokens=settings.budget_assumed_output_tokens,
    )


def _billing_context(request: Request, principal: Principal, requested_model: str | None,
                     metadata: dict[str, str]) -> BillingContext:
    """Who pays for the provider calls this request makes, and where their attempt lines go."""
    return BillingContext(
        tenant_id=principal.tenant_id, key_id=principal.key_id,
        request_id=getattr(request.state, "request_id", None), trace_id=getattr(request.state, "trace_id", ""),
        requested_model=requested_model, metadata=metadata, journal=usage_writer._outbox.attempts, bound_for=_attempt_bound,
        record_internal=lambda call: _record_gateway_call(request, principal, call),
    )


def _attempt_bound(route_request, provider, model: str | None) -> float | None:
    """What one attempt can cost (its attempt line's bound, billed if its process dies); None when unpriced."""
    if not isinstance(route_request, InferRouteRequest):
        return None
    bounds = _bound_settings()
    try:
        return attempt_bound_usd(route_request, provider, model or provider.default_model,
                                 bytes_per_token=bounds.bytes_per_token, tokens_per_image=bounds.tokens_per_image,
                                 assumed_output_tokens=bounds.assumed_output_tokens)
    except UnpricedModel:
        return None


def _priced_as(part: PricedPart | None, usage: InferRouteUsage) -> dict:
    """How a row was priced: its unit prices, the price table's version, and where the call ran."""
    return {"unit_prices": part.unit_prices if part else None, "price_version": PRICE_VERSION if part else None,
            "region": usage.inference_geo, "cache_write_1h_tokens": usage.cache_write_1h_tokens}


async def _log_call(parts: list[PricedPart], usage: InferRouteUsage, cost: CallCost, *, tenant_id: str,
                    provider: str, model: str, row_id: str | None, charged_usd: float | None,
                    finish_reason: str | None = None, **fields) -> None:
    """The usage rows for one billed call: one, or one per model that billed for it (MON-05).

    A server-side fallback (one model declined, another answered) used to be
    one row under the answering model with every model's tokens and cost
    added up: an invoice could not say what each model billed, at which
    rates. Each part is a row now, `part` 0 first; finish_reason goes on the
    last, the model that answered. Part 0 carries the call's row id (its
    attempt line's); each later part has an id of its own, made with it and
    kept with it in the outbox. All of them are kept in one write (_kept_in_one_write).
    charged_usd (what the ledger was charged for the call) is split so that
    its rows add up to it (_charged_by_part).
    """
    if len(parts) <= 1:
        await _log_usage(tenant_id, provider, model, usage.input_tokens, usage.output_tokens, cost_usd=cost.usd,
                         cost_status=cost.status, cache_read_tokens=usage.cache_read_tokens,
                         cache_write_tokens=usage.cache_write_tokens, finish_reason=finish_reason, row_id=row_id,
                         charged_usd=charged_usd, **_priced_as(parts[0] if parts else None, usage), **fields)
        return
    async with _kept_in_one_write():
        for index, (part, charged) in enumerate(zip(parts, _charged_by_part(parts, charged_usd), strict=True)):
            await _log_usage(tenant_id, provider, part.model, part.usage.input_tokens, part.usage.output_tokens,
                             cost_usd=part.usd, cost_status="priced" if part.usd is not None else "unknown",
                             cache_read_tokens=part.usage.cache_read_tokens,
                             cache_write_tokens=part.usage.cache_write_tokens,
                             finish_reason=finish_reason if index == len(parts) - 1 else None,
                             row_id=row_id if index == 0 else None, part=index, charged_usd=charged,
                             **_priced_as(part, part.usage), **fields)


def _charged_by_part(parts: list[PricedPart], charged_usd: float | None) -> list[float | None]:
    """What the ledger was charged for a call, over the rows of the models that billed for it.

    Each its own cost, when those add up to the charge. Otherwise the charge
    is one no part explains (a whole hold, or nothing for the gateway's own
    call that counts against no cap), so the last row carries all of it.
    """
    if charged_usd is None:
        return [None for _ in parts]
    costs = [part.usd for part in parts if part.usd is not None]
    # A charge is the parts' sum rounded to 8 decimals (total_cost).
    if len(costs) == len(parts) and math.isclose(sum(costs), charged_usd, abs_tol=1e-8):
        return list(costs)
    return [*(0.0 for _ in parts[1:]), charged_usd]


def _charge(hold: BudgetHold, cost: CallCost) -> float | None:
    """What settling `hold` for a call that cost `cost` charges the ledger.

    The whole hold where a capped tenant's cost is unknown or a floor (the
    cap must hold), else the cost. None: nothing known was charged.
    """
    if hold.capped and (cost.usd is None or cost.status == "estimated"):
        return hold.reserved_usd
    return cost.usd


async def _record_gateway_call(request: Request, principal: Principal, call: GatewayCall) -> None:
    """A paid call the gateway made for itself, because of this request: its rows, purpose gateway_internal (MON-08).

    Charged to the tenant's budget only when the gateway's own calls count
    against caps (INFERROUTE_GATEWAY_INTERNAL_COUNTS_AGAINST_CAPS, off).
    """
    counted = settings.gateway_internal_counts_against_caps
    await _log_call(call.parts, call.usage, call.cost, tenant_id=principal.tenant_id, provider=call.provider,
                    model=call.model, row_id=None, charged_usd=call.cost.usd if counted else 0.0, routing_decision=f"system:{call.kind}", purpose=GATEWAY_INTERNAL,
                    trace_id=getattr(request.state, "trace_id", ""),
                    request_id=getattr(request.state, "request_id", None), key_id=principal.key_id,
                    requested_model=call.model)
    if counted and call.cost.usd:
        await _charge_budget(request, principal, call.cost.usd)


async def _charge_budget(request: Request, principal: Principal, usd: float) -> None:
    """Add `usd` to the tenant's (and key's) spend, with no reservation: a cost found after the call."""
    ledger = getattr(request.app.state, "budget_ledger", None)
    if ledger is None:
        return
    caps = _tenant_caps(principal)
    scopes = budget_scopes(principal.tenant_id, principal.key_id, tenant_monthly_usd=caps.monthly_usd,
                           tenant_daily_usd=caps.daily_usd, key_monthly_usd=principal.key_limits.monthly_usd,
                           key_daily_usd=principal.key_limits.daily_usd)
    try:
        await ledger.settle(scopes, None, usd)
    except BudgetStoreUnavailable as e:
        logger.warning("Budget store unavailable: the gateway's own $%.6f for tenant %s is in usage_log but not "
                       "in its ledger (%s)", usd, principal.tenant_id, e)


def _bound_settings() -> BoundSettings:
    return BoundSettings(
        bytes_per_token=settings.budget_bytes_per_token,
        tokens_per_image=settings.budget_tokens_per_image,
        assumed_output_tokens=settings.budget_assumed_output_tokens,
    )


def _tenant_caps(principal: Principal) -> Limits:
    """The tenant's plan, with the gateway-wide default caps where it sets none."""
    return principal.tenant_limits.over(default_tenant_limits())


async def _open_budget(request: Request, principal: Principal, internal_request: InferRouteRequest) -> BudgetHold:
    """Reserve the call's upper bound in the tenant's (and key's) budgets. 402/503/400 are raised here."""
    hold = await open_hold(
        getattr(request.app.state, "budget_ledger", None),
        tenant_id=principal.tenant_id, key_id=principal.key_id,
        tenant_limits=_tenant_caps(principal), key_limits=principal.key_limits,
        request=internal_request, providers=_bound_candidates(request),
        bound_settings=_bound_settings(),
    )
    billing = current_billing()
    if billing is not None:  # read at each attempt: retrieval may add to the hold (BudgetHold.cover)
        billing.held_usd = lambda: _held_usd(hold)
    return hold


def _held_usd(hold: BudgetHold) -> float | None:
    return hold.reserved_usd if hold.capped else None


def _check_model_allowed(request: Request, principal: Principal, requested: str) -> None:
    """A key with an allowlist may name only those models. "auto" lets the router pick, so it must be listed."""
    if not principal.allowed_models:
        return
    registry = getattr(request.app.state, "registry", None)
    model = parse_model(requested, registry.get_all()).model if registry else requested
    if not (principal.may_use_model(requested) or principal.may_use_model(model)):
        raise GatewayError(403, f"This API key may not use the model {requested!r}. It may use: "
                                f"{', '.join(principal.allowed_models)}",
                           error_type="permission_error", code="model_not_allowed", param="model")


def _call_metadata(request: Request, principal: Principal, internal_request: InferRouteRequest) -> dict[str, str]:
    try:
        metadata = merged_metadata(internal_request.metadata, request.headers.get(METADATA_HEADER))
        rate = principal.tenant_limits.requests_per_minute
        if rate or settings.rate_limit_enabled:  # else no rate was ever named for the tenant to stay under
            metadata_allowance.take(principal.tenant_id, metadata, rate or default_requests_per_minute())
    except UnsupportedValue as e:
        raise GatewayError(400, str(e), code=e.code, param=e.param) from None
    except TooMuchMetadata as e:
        storage_refused_total.labels(store="usage_metadata", tenant_id=principal.tenant_id).inc()
        raise GatewayError(429, f"{e}. Try again in {e.retry_after_s} s, or send this call with less",
                           error_type="rate_limit_error", code="metadata_limit", param="metadata",
                           headers={"Retry-After": str(e.retry_after_s)},
                           extra={"limit_bytes": e.a_day, "retry_after": e.retry_after_s}) from None
    return metadata


def _augment(message, context: str):
    """The last user message with the fenced documents in front (app/rag/fencing.py); images and other fields kept."""
    prefix = context_prefix(context)
    if isinstance(message.content, list):
        return message.model_copy(update={"content": [TextPart(type="text", text=prefix), *message.content]})
    return message.model_copy(update={"content": prefix + message.content})


def _last_user_message(messages) -> int | None:
    """The index of the last user message, or None when there is none."""
    return next((i for i in range(len(messages) - 1, -1, -1) if messages[i].role == "user"), None)


def _build_rag_transform(rag_service, tenant_id: str, namespace: str, top_k: int = 3):
    """Build a transform callback that augments the prompt with RAG context.

    A chat request passes a _MeteredRetrieval: embedding the query is a paid
    call. Returns (transform_callback, rag_metadata_holder).
    rag_metadata_holder is a dict that will be populated with retrieval info
    after the transform runs (on cache miss).
    """
    rag_metadata = {"namespace": namespace, "retrieved": 0, "sources": [], "context_tokens": 0, "cache_hit": False}

    async def transform(original_request: InferRouteRequest) -> InferRouteRequest:
        # The question is the last user message, wherever it sits: in a tool
        # loop, turns after the first end with tool results. The same message
        # retrieves the same documents (from the RAG cache when it is warm),
        # so every turn sends it with the same context, byte for byte. When
        # it does not (the documents changed, the cache expired), or an
        # earlier question now goes bare, the Claude adapter leaves out the
        # thinking written after the question as it was sent before
        # (_leave_out_stale_thinking): Claude would refuse it.
        question = _last_user_message(original_request.messages)
        if question is None:
            return original_request
        user_message = message_text(original_request.messages[question])
        if not user_message:
            return original_request

        # Retrieve relevant documents
        results = await rag_service.query(tenant_id, namespace, user_message, top_k=top_k)
        if not results:
            return original_request

        # Build context block
        sources = []
        for r in results:
            sources.append({
                "doc_id": r["doc_id"],
                "score": r["score"],
                "source": r["source"],
            })

        context = fenced_documents([(r["doc_id"], r["content"]) for r in results], settings.rag_max_context_bytes)
        context_tokens = len(context) // 4  # rough estimate

        # A copy, not a mutation: the original keys the cache. Every other
        # message and field (tool turns, tools, sampling) is kept as it was.
        messages = list(original_request.messages)
        messages[question] = _augment(messages[question], context)

        # Reported (x_rag) only now that the context is in the request sent.
        rag_metadata["retrieved"] = len(results)
        rag_metadata["sources"] = sources
        rag_metadata["context_tokens"] = context_tokens
        rag_augmented_total.labels(tenant_id=tenant_id).inc()
        rag_context_tokens.observe(context_tokens)
        return original_request.model_copy(update={"messages": messages})

    return transform, rag_metadata


def _provider(request: Request, provider_id: str):
    registry = getattr(request.app.state, "registry", None)
    if registry is None:
        return None
    return next((p for p in registry.get_all() if p.provider_id == provider_id), None)


def _priced_parts(request: Request, response: InferRouteResponse) -> list[PricedPart]:
    """Each model that billed for one upstream call, priced at its own rates."""
    if response.model in EMBEDDING_MODELS and response.usage.reported:  # an unusable answer: priced as a good one is
        return [PricedPart(response.model, response.usage,
                           embedding_cost(response.model, response.usage.input_tokens).usd,
                           embedding_unit_prices(response.model))]
    provider = _provider(request, response.provider)
    sent = getattr(request.state, "internal_request", None)
    return priced_parts(response.model or "", response.usage, provider, billed_usage=response.billed_usage,
                        web_search=isinstance(sent, InferRouteRequest) and sent.searches_the_web)


def _call_cost(request: Request, response: InferRouteResponse) -> CallCost:
    """What one billed upstream call cost, priced by the model(s) that served it."""
    return total_cost(_priced_parts(request, response))


async def _parse_chat_request(request: Request) -> InferRouteRequest:
    body = await read_chat_body(request)  # within its JSON limits, and parsed off the loop when it is large
    check_chat_counts(body)  # before any walk over the body: what it costs grows with the counts
    # metadata has its own check, whose 400 says everything metadata may not hold.
    await refuse_lone_surrogates(body, skip=("metadata",))
    await let_others_run(request)
    try:
        return InferRouteRequest.model_validate(body)
    except ValidationError as e:
        raise from_validation_error(e) from None


def _named_upstream(internal_request: InferRouteRequest, tenant_id: str) -> InferRouteRequest:
    """The request as providers get it: the tenant named by its opaque upstream ID (SEC-G12).

    Every call went out on the gateway's one provider account, with the
    caller's `user` as it was given, or none: the provider could act only on
    the whole account, so one tenant breaking its usage rules could get every
    tenant cut off. `user` is what OpenAI-compatible providers read and what
    the Claude adapter sends as metadata.user_id; a caller's own `user` and
    `safety_identifier` are not sent, so no tenant can pass for another.
    Neither is part of a cache key, so cached replies stay valid.
    """
    return internal_request.model_copy(update={"user": upstream_id_for(tenant_id), "safety_identifier": None})


def _routing_headers(request: Request, tenant_id: str) -> dict:
    # Trace context plus InferRoute's own routing inputs. Adapters forward
    # only the trace headers upstream (app/adapters/base.py).
    extra_headers = _build_trace_headers(request) or {}
    extra_headers["x-tenant-id"] = tenant_id
    principal = getattr(request.state, "principal", None)
    if principal is not None:  # its plan's weight in a provider account's shared rate limit
        extra_headers[WEIGHT_HEADER] = str(plan_weight(principal.tenant_limits, default_requests_per_minute()))
    return extra_headers


# Cache-Control: an SSE body is never stored. X-Accel-Buffering: nginx
# would otherwise hold the chunks back and deliver the reply all at once.
_STREAM_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}

# On a reply whose cost the gateway cannot know: a client that reads headers
# only, or a proxy, sees it without parsing the body, whose cost_usd is null.
# Either the model, or a web search, has no price, which only an uncapped tenant is served
# (a capped one is refused it: 400 model_price_unknown), or the provider sent no
# usage that can be read: there a capped tenant is charged its whole hold.
COST_STATUS_HEADER = "X-InferRoute-Cost-Status"


def _cost_unknown_headers(unknown: bool) -> dict[str, str]:
    return {COST_STATUS_HEADER: "unknown"} if unknown else {}


def _stream_cost_unknown(request: Request, opened, *, web_search: bool) -> bool:
    """Whether a stream has no price, known before its first byte goes out: its model has none, or it searches."""
    return web_search or price_for(opened.start.model or "", _provider(request, opened.provider_id)) is None


# Sizes the text a broken-off stream already sent, for its estimated cost. An
# estimate, not a bound: the budget bound counts one token per byte instead.
_RELAYED_BYTES_PER_TOKEN = 2.0


class _StreamAccounting:
    """The books for one streamed call, kept as for a plain call, however the stream ended.

    The budget hold is settled, quotas consumed, usage_log written, and the
    metrics and trace span recorded, with what was known when the stream
    ended. A stream that broke off before the provider reported its usage
    (the client went away, the provider failed part-way) has an unknown
    cost: output tokens, thinking included, are counted only at the end. So
    a capped tenant is charged its whole reservation (_charge
    keeps the cap), and the usage row has an estimate, marked so (_usage),
    and routing_decision "stream:client_closed" or "stream:upstream_error".
    A reply the provider finished that must not reach the client (it broke a
    strict schema, or left out text already sent: StreamResult.unusable) ends
    the stream with an error too, but is priced from its own usage.
    """

    def __init__(self, request: Request, principal: Principal, internal_request: InferRouteRequest,
                 hold: BudgetHold, metadata: dict[str, str], quota: QuotaHolds, *, sent: InferRouteRequest,
                 complexity: str | None = None, attempts: list[dict] | None = None,
                 served_tier: str | None = None):
        self._request = request
        self._principal = principal
        self._internal_request = internal_request
        self._hold = hold
        self._metadata = metadata
        self._quota = quota
        self._sent = sent  # what the provider got: the caller's request, with the context retrieval added
        self._complexity = complexity  # the classifier's verdict, for "auto" without a routing config only
        self._served_tier = served_tier  # the streaming provider's and model's tier, for "auto" only
        self._attempts = attempts if attempts is not None else []
        self._cost: CallCost | None = None
        self._input_estimate: InferRouteUsage | None = None
        self._parts: list[PricedPart] = []
        self._billing = current_billing()  # the stream's books are written after the route returned

    def summary(self, result: StreamResult) -> tuple[CallCost, dict]:
        cost = self._price(result)
        auto = is_auto_model(self._internal_request.model)
        routing = routing_block(
            self._internal_request, result.reply, cost=cost, cache_status="bypass",  # streams skip the cache
            strategy=getattr(self._request.app.state, "strategy_name", "intelligence_aware"),
            latency_ms=(time.monotonic() - result.started_at) * 1000, complexity=self._complexity,
            tier=_served_tier(self._request, result.provider_id, self._served_tier) if auto else None,
            ab_variant=None,
        )
        ttft = result.time_to_first_token_s
        routing["time_to_first_token_ms"] = round(ttft * 1000, 1) if ttft is not None else None
        routing["attempts"] = self._attempts
        return cost, routing

    async def settle(self, result: StreamResult) -> None:
        cost = self._price(result)
        charged_usd = _charge(self._hold, cost)
        await self._hold.settle(charged_usd)  # first: the money; never raises
        usage = self._usage(result)
        await self._settle_quota(result, usage)
        routing_decision = "stream" if result.outcome == "finished" else f"stream:{result.outcome}"
        for record in (self._record_metrics, self._record_trace):
            try:  # a metrics or tracing bug must not cost the usage row
                record(result, cost, routing_decision)
            except Exception:
                logger.exception("Recording a stream's %s failed", record.__name__)
        await _log_call(
            self._parts, usage, cost, tenant_id=self._principal.tenant_id, provider=result.provider_id,
            model=self._model(result), row_id=self._billing.row_id_for_reply() if self._billing else None,
            charged_usd=charged_usd,
            finish_reason=result.finish_reason, cache_hit=False, routing_decision=routing_decision,
            trace_id=getattr(self._request.state, "trace_id", ""),
            request_id=getattr(self._request.state, "request_id", None), key_id=self._principal.key_id,
            requested_model=self._internal_request.model, metadata=self._metadata,
        )

    async def _settle_quota(self, result: StreamResult, usage: InferRouteUsage) -> None:
        """Count the stream's tokens. A finished reply whose usage nobody can read counts what it held, as a plain
        one does and as money does (SK3-3): `usage` is then an estimate from the text sent, a few tokens of a reply
        that may have used thousands. A stream that broke off counts its estimate."""
        if result.billed is not None and not result.usage_reported:
            await self._quota.settle_held()
        else:
            await self._quota.settle(usage)

    @staticmethod
    def _model(result: StreamResult) -> str:
        return result.billed.model if result.billed is not None else result.start.model

    @staticmethod
    def _reported(result: StreamResult) -> bool:
        """The provider finished the reply and said what it used: the one sent, or one that must not be."""
        return result.billed is not None and result.usage_reported

    def _usage(self, result: StreamResult) -> InferRouteUsage:
        """The provider's usage; for a stream that broke off, an estimate of it.

        The input is what the provider had counted when the reply started
        (Claude says so then), or else an estimate from the request it got.
        The output is at least what reached the client, at two bytes a token.
        It is a floor: thinking and unsent tokens are billed too but cannot
        be seen.
        """
        if self._reported(result):
            return result.usage
        usage = result.start.usage or self._estimated_input(result)
        relayed = math.ceil(result.relayed_bytes / _RELAYED_BYTES_PER_TOKEN)
        return usage.model_copy(update={"output_tokens": max(usage.output_tokens, relayed)})

    def _estimated_input(self, result: StreamResult) -> InferRouteUsage:
        """The prompt's tokens when the provider never counted them: an OpenAI-compatible stream that ended early.

        Booked as 0, such a stream was all but free for an uncapped tenant,
        and its quota never heard of the prompt, though the provider bills it.
        """
        if self._input_estimate is None:
            tokens = estimated_input_tokens(self._sent, self._model(result))
            self._input_estimate = InferRouteUsage(input_tokens=tokens, output_tokens=0)
        return self._input_estimate

    def _price(self, result: StreamResult) -> CallCost:
        # Once: the usage chunk and the settlement must show the same cost.
        if self._cost is None:
            if self._reported(result):
                self._parts = _priced_parts(self._request, result.billed)
                self._cost = total_cost(self._parts)
            else:
                # Never free: a stream the client left was still billed for
                # its input and for what was written before it left.
                provider = _provider(self._request, result.provider_id)
                usage = self._usage(result)
                self._parts = priced_parts(self._model(result), usage, provider,
                                           web_search=self._sent.searches_the_web)
                estimate = total_cost(self._parts)
                self._cost = CallCost(usd=estimate.usd, status="estimated" if estimate.usd is not None else "unknown")
        return self._cost

    def _record_metrics(self, result: StreamResult, cost: CallCost, routing_decision: str) -> None:
        tenant_id = self._principal.tenant_id
        record_billed_usage(tenant_id, self._parts)
        status = {"finished": "success", "upstream_error": "error"}.get(result.outcome, result.outcome)
        request_total.labels(provider=result.provider_id, status=status, tenant_id=tenant_id).inc()
        if result.unusable is not None:
            code = getattr(result.error, "code", None) or ""
            unusable_replies_total.labels(provider=result.provider_id, code=code).inc()
        if result.outcome == "finished":
            request_duration.labels(provider=result.provider_id).observe(time.monotonic() - result.started_at)
        if result.time_to_first_token_s is not None:
            time_to_first_token.labels(provider=result.provider_id).observe(result.time_to_first_token_s)

    def _record_trace(self, result: StreamResult, cost: CallCost, routing_decision: str) -> None:
        reply = result.billed or InferRouteResponse(id=result.start.response_id, model=result.start.model,
                                                    usage=result.usage, provider=result.provider_id)
        _record_llm_trace(self._request, reply, provider=result.provider_id, routing_decision=routing_decision,
                          cost=cost, usage=self._usage(result))
        # The status line said 200; the error event the client got says what failed.
        failed = result.error if result.outcome == "upstream_error" else None
        error = from_stream_failure(failed) if failed is not None else None
        note(provider=result.provider_id, model=reply.model, cost_usd=cost.usd, cost_status=cost.status,
             stream_outcome=result.outcome, error_code=error.code if error else None,
             error_status=error.status if error else None, billed=error.billed if error else None)
        tracing_ctx, span = _get_tracing_ctx(self._request), _get_trace_span(self._request)
        if error is not None and tracing_ctx is not None and span is not None:
            # The access line's cause too: the span's status said 200, so the middleware names none (R2-N3).
            tracing_ctx.set_llm_attributes(span, error_type=error.code or str(error.status),
                                           error_cause=error_cause(error.status, error.code,
                                                                   provider_tried=bool(result.provider_id)))
        end_span = getattr(self._request.state, "end_trace_span", None)
        if end_span is not None:
            end_span()


@asynccontextmanager
async def _billable_attempts_paid_for(request: Request, principal: Principal, requested_model: str,
                                      hold: BudgetHold, quota: QuotaHolds, metadata: dict[str, str], *,
                                      in_billed_header: bool = True):
    """The call inside, with an attempt the provider billed, or may have billed, paid for, not dropped.

    FailoverChain stops at such an attempt and reports it
    (app/resilience/billable_attempts.py), and its error goes on to the
    caller: a reply that must not be used (_account_unusable), or a request
    that went out and got no answer (_account_unanswered). Shielded: a
    cancellation landing here must not lose the charge or the row.
    `in_billed_header` False: booked, but not what X-InferRoute-Billed is
    about (a chat's retrieval: the header speaks of the model call).
    """
    with collect_billable_attempts() as attempts:
        try:
            yield
        finally:
            for attempt in attempts:
                account = _account_unusable if attempt.billed is not None else _account_unanswered
                if in_billed_header:  # X-InferRoute-Billed on the error
                    mark_billed("yes" if attempt.billed is not None else "maybe")
                with anyio.CancelScope(shield=True):
                    await account(request, principal, requested_model, hold, quota, metadata, attempt)
            billing = current_billing()
            if billing is not None:
                billing.end_unbilled_failures()


async def _account_unusable(request: Request, principal: Principal, requested_model: str,
                            hold: BudgetHold, quota: QuotaHolds, metadata: dict[str, str],
                            attempt: ProviderError) -> None:
    """A reply the provider billed and the caller never got (it broke a strict schema) is booked as the call it was.

    Priced from the usage the provider reported, as a served reply is: the
    budget hold settles to that cost, the quota counts its tokens, and
    usage_log gets a row with routing_decision "attempt:unusable" and no
    finish_reason (the caller got an error, not this reply).
    """
    reply = attempt.billed
    parts = _priced_parts(request, reply)
    cost = total_cost(parts)
    charged_usd = _charge(hold, cost)
    await hold.settle(charged_usd)  # first: the money; never raises
    await quota.settle(reply.usage)
    record_billed_usage(principal.tenant_id, parts)
    _note_attempt_cost(cost)
    unusable_replies_total.labels(provider=reply.provider, code=attempt.code or "").inc()
    await _log_call(
        parts, reply.usage, cost, tenant_id=principal.tenant_id, provider=reply.provider, model=reply.model,
        row_id=_failure_row_id(attempt), charged_usd=charged_usd, routing_decision="attempt:unusable",
        trace_id=getattr(request.state, "trace_id", ""), request_id=getattr(request.state, "request_id", None),
        key_id=principal.key_id, requested_model=requested_model, metadata=metadata,
    )


async def _account_unanswered(request: Request, principal: Principal, requested_model: str,
                              hold: BudgetHold, quota: QuotaHolds, metadata: dict[str, str],
                              attempt: ProviderError) -> None:
    """A capped tenant is charged the attempt's bound, its token quota counts every held token, and usage_log gets its row.

    The row has no tokens (the provider reported none), a NULL cost and
    cost_status "unknown", so /v1/usage counts it as an unpriced request.
    """
    model = attempt.model or requested_model
    charged_usd = _unanswered_charge(hold, attempt)
    await hold.settle(charged_usd)  # first: the money; never raises
    await quota.settle_held()
    _note_attempt_cost(CallCost(usd=None, status="unknown"))  # as its usage row: billed, amount unknown
    unanswered_attempts_total.labels(provider=attempt.provider_id).inc()
    # As its usage row says: billed, amount unknown (OBS-07: spend dashboards saw nothing of it).
    record_billed_usage(principal.tenant_id, [PricedPart(model, InferRouteUsage(input_tokens=0, output_tokens=0),
                                                         None)])
    await _log_usage(
        principal.tenant_id, attempt.provider_id, model, 0, 0,
        routing_decision="attempt:unanswered", trace_id=getattr(request.state, "trace_id", ""), cost_usd=None,
        request_id=getattr(request.state, "request_id", None), key_id=principal.key_id,
        requested_model=requested_model, metadata=metadata, cost_status="unknown",
        row_id=_failure_row_id(attempt), price_version=PRICE_VERSION, charged_usd=charged_usd,
    )


def _unanswered_charge(hold: BudgetHold, failure: ProviderError) -> float | None:
    """What an attempt that reached a provider and got no answer charges the ledger.

    The provider may have run it and billed it, and never said what for: a
    capped tenant is charged the attempt's bound (the one on its attempt
    line), never more than the hold, which is all the cap allowed, or the
    whole hold when the attempt has no price. An uncapped one has nothing
    honest to add (None): its usage row records the attempt.
    """
    if not hold.capped:
        return None
    billing = current_billing()
    attempt = billing.failed_attempt(failure, failure.provider_id) if billing is not None else None
    if attempt is None or attempt.bound_usd is None:
        return hold.reserved_usd
    return min(attempt.bound_usd, hold.reserved_usd)


def _failure_row_id(attempt: ProviderError) -> str | None:
    """The row id the attempt's line carries, so its row and a crash's row for it are one row."""
    billing = current_billing()
    return billing.row_id_for_failure(attempt, attempt.provider_id) if billing is not None else None


def _note_attempt_cost(cost: CallCost) -> None:
    """Add a billed attempt's cost to what the access line says the request came to.

    The tenant pays for an attempt the caller got only an error from, so an
    operator reconciling spend from access lines must see it. Combined as
    total_cost combines parts: unknown if any part is, never a partial sum.
    """
    so_far = noted()
    if so_far.get("cost_status") is None:
        note(cost_usd=cost.usd, cost_status=cost.status)
    elif so_far.get("cost_usd") is None or cost.usd is None:
        note(cost_usd=None, cost_status="unknown")
    else:
        estimated = "estimated" in (so_far["cost_status"], cost.status)
        note(cost_usd=round(so_far["cost_usd"] + cost.usd, 8), cost_status="estimated" if estimated else "priced")


def _covered(transform, hold: BudgetHold):
    """The retrieval transform, then a top-up of the budget hold for the context it added.

    The bound was reserved before retrieval, so without the top-up a
    namespace request could add any amount of context past the tenant's cap.
    """
    if transform is None:
        return None

    async def covered(original: InferRouteRequest) -> InferRouteRequest:
        augmented = await transform(original)
        if augmented is not original:
            await hold.cover(augmented)  # BudgetExceeded: the 402, before any provider is called
        return augmented

    return covered


async def _stream_chat(request: Request, principal: Principal, internal_request: InferRouteRequest,
                       extra_headers: dict, metadata: dict[str, str], transform,
                       quota: QuotaHolds, config: RoutingConfig | None,
                       deadline_s: float) -> EventStreamResponse:
    """stream: true. Every failure before the reply starts is raised here, with its normal HTTP status."""
    started_at = time.monotonic()
    tenant_id = principal.tenant_id
    routing_service = getattr(request.app.state, "routing_service", None)
    if routing_service is None:
        await quota.release()
        raise GatewayError(503, "No providers available", error_type="server_error",
                           code="no_provider_available")
    hold = BudgetHold.inactive()
    complexity: str | None = None
    stream: ChatCompletionStream | None = None
    try:
        # Reserved before any provider is called, as for a plain call: 402/503/400 here.
        hold = await _open_budget(request, principal, internal_request)
        # Inside the hold, as for a plain call: the classifier can be a paid call.
        complexity = await _classify(request, internal_request) if _classified(internal_request, config) else None
        covered = _covered(transform, hold)
        # Retrieval, then failover until a provider's reply has started, all within the call's deadline.
        async with _billable_attempts_paid_for(request, principal, internal_request.model, hold, quota, metadata):
            async with bounded_call(request, deadline_s, what="stream's start"):
                route_request = await covered(internal_request) if covered is not None else internal_request
                opened = await routing_service.open_stream(route_request, extra_headers=extra_headers,
                                                           inputs=RouteInputs(complexity=complexity, config=config))
                # At once, with no await in between: from here on it is the stream that gives back the
                # provider's place and pays the bill, however the request ends.
                accounting = _StreamAccounting(
                    request, principal, internal_request, hold, metadata, quota, sent=route_request,
                    complexity=complexity, attempts=getattr(request.state, "attempts", None), served_tier=opened.tier)
                stream = ChatCompletionStream(
                    opened, accounting, started_at=started_at, place=getattr(request.state, PLACE_STATE_KEY, None),
                    include_usage=bool(internal_request.stream_options and internal_request.stream_options.include_usage))
                request.state.stream_ends_trace_span = True  # the accounting ends it, once the usage is known
    except BaseException as e:
        if stream is not None:
            # Cancelled between the reply's start and its response, which would have closed it. Dropped, it held its
            # place at the provider for good, and its budget was given back unspent (QUAL-R6-BACKEND-SHARE).
            mark_billed("maybe")
            await stream.close()
            raise
        await hold.release()
        await quota.release()
        if isinstance(e, Exception):
            request_total.labels(provider=noted().get("provider", "unknown"), status="error", tenant_id=tenant_id).inc()
            raise from_routing_failure(e) from None
        raise
    headers = {**_STREAM_HEADERS, **_cost_unknown_headers(_stream_cost_unknown(
        request, opened, web_search=internal_request.searches_the_web))}
    return EventStreamResponse(stream, headers=headers)


async def _classify(request: Request, internal_request: InferRouteRequest) -> str:
    """The classifier's verdict on the prompt as the caller sent it: worked out once, and handed to routing.

    "medium" when the classifier fails or is slow. The LLM classifier runs in
    front of the call, so it gets classifier_timeout_s in all (PERF-11): its
    adapter's timeouts bound each wait for a byte, not the call, and a slow
    classifier must not hold every "auto" call.
    """
    complexity = "medium"
    try:
        registry = getattr(request.app.state, "registry", None)
        if registry and hasattr(registry.strategy_instance, "classify_complexity"):
            async with asyncio.timeout(settings.classifier_timeout_s):
                complexity, _ = await registry.strategy_instance.classify_complexity(internal_request)
    except TimeoutError:
        logger.warning("The complexity classifier took over %gs; the call goes on as medium",
                       settings.classifier_timeout_s)
    except Exception:
        pass
    return complexity


def _classified(internal_request: InferRouteRequest, config: RoutingConfig | None) -> bool:
    """Whether the classifier runs: for "auto" only, and not under a routing config, whose plan never reads it.

    The classifier can be a paid call (Groq), and nobody is billed for it.
    """
    return is_auto_model(internal_request.model) and config is None


def _served_tier(request: Request, provider_id: str, routing_tier: str | None) -> str | None:
    """The tier of the provider and model that answered (routing set it), else the provider's registered tier.

    x_routing.tier used to be the tier the classifier asked for, and then
    the provider's registered tier, which is its default model's: a config
    target asking it for another model (Haiku at a Sonnet provider) said
    premium. A reply cached before routing set it falls back to the provider's.
    """
    if routing_tier is not None:
        return routing_tier
    provider = _provider(request, provider_id)
    return provider.tier if provider is not None else None


async def _resolve_routing_config(request: Request, principal: Principal,
                                  internal_request: InferRouteRequest) -> RoutingConfig | None:
    """The tenant routing config X-Config-Id names, looked up once: None without the header.

    Raises the 404 (no such config) or the 503 (its store cannot be read).
    For "auto" its targets become what the budget and quota bounds cover.
    """
    config_id = request.headers.get("x-config-id")
    routing_service = getattr(request.app.state, "routing_service", None)
    if not config_id or routing_service is None:
        return None
    try:
        config = await routing_service.resolve_config(principal.tenant_id, config_id)
    except Exception as e:
        raise from_routing_failure(e) from None
    if is_auto_model(internal_request.model):
        request.state.config_targets = routing_service.config_targets(config)
    return config


async def _serve(request: Request, tenant_id: str, internal_request: InferRouteRequest, *, transform,
                 extra_headers: dict, preferred_provider: str | None,
                 policy: CachePolicy, inputs: RouteInputs) -> tuple[InferRouteResponse, str]:
    """The reply and where it came from: "exact" | "semantic" | "coalesced" | "upstream" | "miss"."""
    cache_pipeline = getattr(request.app.state, "cache_pipeline", None)
    if cache_pipeline is not None:
        return await cache_pipeline.process(
            tenant_id, internal_request, transform=transform,
            extra_headers=extra_headers, preferred_provider=preferred_provider, policy=policy, inputs=inputs,
        )
    routing_service = getattr(request.app.state, "routing_service", None)
    if routing_service is None:
        raise GatewayError(503, "No providers available", error_type="server_error",
                           code="no_provider_available")
    route_request = await transform(internal_request) if transform is not None else internal_request
    response = await routing_service.route(
        route_request, extra_headers=extra_headers, preferred_provider=preferred_provider, inputs=inputs,
    )
    return response, "miss"


def _shadow_target(request: Request):
    shadow_mgr = getattr(request.app.state, "shadow_traffic", None)
    registry = getattr(request.app.state, "registry", None)
    if shadow_mgr is None or registry is None:
        return None, None
    target_provider = getattr(shadow_mgr, "_target_provider", "vllm")
    return shadow_mgr, next((p for p in registry.get_all() if p.provider_id == target_provider), None)


@router.post("/v1/chat/completions")
async def chat_completions(request: Request, response_headers: Response):
    """A chat call, with what routing tried in x_routing.attempts: on the reply, and on an error routing reached."""
    with collect_attempts() as attempts:
        request.state.attempts = attempts
        try:
            return await _chat_completions(request, response_headers)
        except GatewayError as error:
            if attempts:
                error.routing = {"attempts": attempts}
            raise


async def _chat_completions(request: Request, response_headers: Response):
    principal = require_tenant(request, "chat")
    internal_request = await _parse_chat_request(request)
    caller_user = internal_request.user  # the caller's own end-user id: A/B stickiness, never sent upstream
    internal_request = _named_upstream(internal_request, principal.tenant_id)
    request.state.internal_request = internal_request
    _check_model_allowed(request, principal, internal_request.model)
    metadata = _call_metadata(request, principal, internal_request)
    tenant_id = principal.tenant_id
    extra_headers = _routing_headers(request, tenant_id)
    # Not reset when the route returns: a stream's calls and books come after.
    set_billing(_billing_context(request, principal, internal_request.model, metadata))

    # RAG augmentation setup (only if namespace provided and RAG service available)
    rag_transform = None
    rag_metadata = None
    namespace = internal_request.namespace
    if namespace:
        require_key_scope(principal, "rag")  # retrieval reads the tenant's documents
        rag_service = getattr(request.app.state, "rag_service", None)
        if rag_service is not None:
            retrieval = _MeteredRetrieval(request, principal, rag_service)
            rag_transform, rag_metadata = _build_rag_transform(retrieval, tenant_id, namespace)

    deadline_s = requested_deadline_s(request)  # a bad X-Request-Timeout is a 400 before anything is held
    config = await _resolve_routing_config(request, principal, internal_request)  # before the bounds: they cover it
    bound = _chat_token_bound(request, internal_request)
    await let_others_run(request)
    quota = await _reserve_quota(request, principal, bound,
                                 fallback_counted=_chat_bound_counts_a_fallback(request, internal_request),
                                 served=_chat_model_served(request, internal_request))
    if internal_request.stream:
        return await _stream_chat(request, principal, internal_request, extra_headers, metadata, rag_transform,
                                  quota, config, deadline_s)

    # A named model is served by exactly that model: complexity tiers, A/B
    # variants and shadow traffic apply only when the router chooses ("auto").
    auto = is_auto_model(internal_request.model)
    ab_router = getattr(request.app.state, "ab_router", None) if auto else None
    variant = preferred_provider = None
    if ab_router is not None:
        variant = ab_router.assign_variant(tenant_id, caller_user or "")
        preferred_provider = ab_router.get_provider_for_variant(variant)
    start = time.monotonic()
    try:
        # The budget hold reserves before any provider is called and is
        # settled (or released, on any error or cancellation) before it closes.
        async with await _open_budget(request, principal, internal_request) as hold:
            # Inside the hold: the classifier can be a paid call, and a request
            # refused for its budget must not cost the gateway one.
            complexity = await _classify(request, internal_request) if _classified(internal_request, config) else None
            async with _billable_attempts_paid_for(request, principal, internal_request.model, hold, quota, metadata):
                # Every attempt within the call's deadline; a client that leaves cancels it only
                # until a request has gone out (app/gateway/call_deadline.py).
                async with bounded_call(request, deadline_s):
                    response, source = await _serve(
                        request, tenant_id, internal_request, transform=_covered(rag_transform, hold),
                        extra_headers=extra_headers, preferred_provider=preferred_provider,
                        policy=CachePolicy.from_header(request.headers.get("cache-control"),
                                                       semantic=bool(principal.tenant_limits.semantic_cache)),
                        inputs=RouteInputs(complexity=complexity, config=config),
                    )
            # Only an upstream call is billed. Cache hits ("exact", "semantic")
            # and coalesced followers reuse a reply that was already paid for.
            billed = source in ("upstream", "miss")
            if billed:
                mark_billed("yes")  # a failure from here on loses a reply the provider billed
            parts = _priced_parts(request, response) if billed else []
            cost = total_cost(parts) if billed else CallCost.not_billed()
            charged_usd = _charge(hold, cost)
            await hold.settle(charged_usd)
    except BaseException as e:
        await quota.release()
        if isinstance(e, Exception):
            request_total.labels(provider=noted().get("provider", "unknown"), status="error", tenant_id=tenant_id).inc()
            raise from_routing_failure(e) from None
        raise
    duration = time.monotonic() - start
    cached_from = None
    if not billed:
        # A reused reply (a cache hit, a coalesced follower's) answers a new
        # call: it gets an id of its own, or two calls would share one (PERF-17).
        cached_from, response = response.id, response.model_copy(update={"id": None})

    request_total.labels(provider=response.provider, status="success", tenant_id=tenant_id).inc()
    request_duration.labels(provider=response.provider).observe(duration)
    record_billed_usage(tenant_id, parts)
    rag_used = rag_metadata if rag_metadata and rag_metadata["retrieved"] > 0 else None
    routing_decision = f"cache:{source}" if source != "miss" else "direct"
    _record_llm_trace(request, response, provider=response.provider, cache_hit=not billed,
                      routing_decision=routing_decision, complexity=complexity, rag_metadata=rag_used, cost=cost)
    note(provider=response.provider, model=response.model, cost_usd=cost.usd, cost_status=cost.status, cache=source)

    # The reply is already paid for: from here on nothing may lose it.
    if billed:
        await quota.settle(response.usage)
    else:  # a cache hit cost nothing, so it uses no quota either
        await quota.release()
    billing = current_billing()
    await _log_call(
        parts, response.usage, cost, tenant_id=tenant_id, provider=response.provider, model=response.model,
        row_id=billing.row_id_for_reply() if billed and billing is not None else None, charged_usd=charged_usd,
        finish_reason=response.finish_reason, cache_hit=not billed, routing_decision=routing_decision,
        trace_id=getattr(request.state, "trace_id", ""), request_id=getattr(request.state, "request_id", None),
        key_id=principal.key_id, requested_model=internal_request.model, metadata=metadata,
    )

    # Record A/B outcome — only for billed calls actually served by the
    # variant's provider (cache hits would skew latency and cost).
    if ab_router is not None and variant and billed:
        ab_router.record_outcome(variant, cost=cost.usd or 0.0, latency_ms=duration * 1000,
                                 provider=response.provider)

    if auto and config is None:  # a config lists where its prompts may go: a shadow copy goes elsewhere
        shadow_mgr, shadow_provider = _shadow_target(request)
        if shadow_provider is not None:
            await shadow_mgr.maybe_shadow(internal_request, shadow_provider.adapter)

    if rag_used:
        rag_metadata["cache_hit"] = not billed
    if source == "semantic":
        # Another conversation's reply: Claude binds thinking to the conversation that
        # produced it, and may refuse it in this one. A history may leave the last turn's out.
        response = response.model_copy(update={"reasoning_details": None})
    routing = routing_block(
        internal_request, response, cost=cost, cache_status=source,
        strategy=getattr(request.app.state, "strategy_name", "intelligence_aware"),
        latency_ms=duration * 1000, complexity=complexity,
        tier=_served_tier(request, response.provider, response.routing_tier) if auto else None,
        ab_variant=variant,
    )
    routing["attempts"] = request.state.attempts  # empty for a cache hit or a coalesced follower: nothing was tried
    if cached_from:
        routing["cached_from"] = cached_from
    response_headers.headers.update(_cost_unknown_headers(cost.status == "unknown"))
    return chat_completion(response, cost=cost, routing=routing, rag=rag_used)


@router.post("/v1/feedback")
async def submit_feedback(request: Request):
    """Feedback on a trace, kept with the caller's tenant: it counts in that tenant's stats only."""
    principal = require_tenant(request)
    deadline = WriteDeadline.of(request)  # the body and the write, within one deadline (write_deadline.py)
    body = await deadline.read_body(lambda: _json_body(request))
    refuse_unknown_fields(body, ("trace_id", "thumbs", "comment"))

    trace_id = body.get("trace_id")
    thumbs = body.get("thumbs")
    comment = body.get("comment", "")

    if not trace_id or thumbs not in ("up", "down"):
        raise HTTPException(status_code=400, detail="trace_id and thumbs (up/down) required")
    _check_feedback_text(trace_id, comment)

    feedback_store = getattr(request.app.state, "feedback_store", None)
    if feedback_store is None:
        raise HTTPException(status_code=503, detail="Feedback storage not available")

    await deadline.run(lambda: feedback_store.record(trace_id=trace_id, thumbs=thumbs, comment=comment,
                                                     tenant_id=principal.tenant_id))
    return {"status": "recorded", "trace_id": trace_id, "thumbs": thumbs}


def _feedback_reader_tenant_id(request: Request) -> str | None:
    """The caller's own tenant. The admin token reads every tenant's (None), or the one it names (?tenant=)."""
    principal, params = current_principal(request), request.query_params
    if principal.reads_every_tenant and not (params.get("tenant") or params.get("tenant_id")):
        return None
    return readable_tenant_id(principal, params.get("tenant"), params.get("tenant_id"))


# feedback.trace_id is VARCHAR(64); a trace id is 32 hex characters.
_MAX_FEEDBACK_TRACE_ID_CHARS = 64
_CONTROL_CHARACTER = re.compile(r"[\x00-\x1f\x7f]")


def _check_feedback_text(trace_id, comment) -> None:
    """A 400 for a trace id or comment that is not a short string: each entry is kept in memory too.

    So is what Postgres cannot store: a comment with a NUL was answered as
    recorded and was not, and the reply echoing a trace id with a lone
    surrogate failed on it, a 500 after the feedback was recorded.
    """
    if (not isinstance(trace_id, str) or len(trace_id) > _MAX_FEEDBACK_TRACE_ID_CHARS
            or _CONTROL_CHARACTER.search(trace_id)):
        # A control character (a newline) would let the id forge a line of the text log.
        raise GatewayError(400, f"trace_id must be a string of at most {_MAX_FEEDBACK_TRACE_ID_CHARS} characters, "
                                "with no control character", code="invalid_value", param="trace_id")
    refuse_unstorable(trace_id, "trace_id")
    if comment is None:
        return
    limit = settings.feedback_max_comment_chars
    if not isinstance(comment, str) or len(comment) > limit:
        raise GatewayError(400, f"comment must be a string of at most {limit} characters", code="invalid_value",
                           param="comment")
    refuse_unstorable(comment, "comment")


@router.get("/v1/feedback/stats")
async def feedback_stats(request: Request):
    tenant_id = _feedback_reader_tenant_id(request)
    feedback_store = getattr(request.app.state, "feedback_store", None)
    if feedback_store is None:
        return {"total": 0}
    return await feedback_store.get_stats(tenant_id=tenant_id)


@router.post("/v1/experiments/promote", dependencies=[Depends(require_admin)])
async def promote_challenger(request: Request):
    """Swap providers: the challenger (variant B) becomes the control (A). Admin only: it
    moves every tenant's traffic.

    Every swap is appended to a durable log with the stats it was based on,
    so "how many provider swaps, when, and on what evidence" is answerable.
    """
    ab_router = getattr(request.app.state, "ab_router", None)
    if ab_router is None:
        raise HTTPException(status_code=503, detail="Experiments disabled")
    body = parse_body(PromoteBody, await _json_body(request))
    try:
        swap = await ab_router.promote(
            reason=body.reason,
            new_challenger=body.new_challenger,
            min_samples=body.min_samples,
            redis=getattr(request.app.state, "redis", None),
        )
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e))
    return swap


# The A/B experiment pools every tenant's calls (its stats and swaps name no
# tenant), so a tenant has no share of it to read: admin only.
@router.get("/v1/experiments/swaps", dependencies=[Depends(require_admin_reader)])
async def experiment_swaps(request: Request):
    ab_router = getattr(request.app.state, "ab_router", None)
    if ab_router is None:
        return {"swaps": []}
    return {"swaps": await ab_router.list_swaps(redis=getattr(request.app.state, "redis", None))}


@router.get("/v1/experiments/stats", dependencies=[Depends(require_admin_reader)])
async def experiment_stats(request: Request):
    ab_router = getattr(request.app.state, "ab_router", None)
    if ab_router is None:
        return {"experiments": "disabled"}
    return ab_router.get_stats()


# --- RAG Endpoints ---

# How long to wait before retrying an upsert the RAG table's earlier key
# refused: the background step that moves the key takes seconds on a small
# table and minutes on a large one.
_RAG_KEY_RETRY_AFTER_S = 60


def _embedding_inputs(value, param: str) -> list[str]:
    """`value` as a list of texts within the embedding limits, or the 400 that says what is wrong."""
    texts = [value] if isinstance(value, str) else value
    if not isinstance(texts, list) or not texts or not all(isinstance(t, str) and t for t in texts):
        raise GatewayError(400, f"{param} must be a non-empty string or a list of non-empty strings",
                           code="invalid_value", param=param)
    if len(texts) > settings.embedding_max_inputs:
        raise GatewayError(400, f"{param} has {len(texts)} items; at most {settings.embedding_max_inputs} "
                                "are taken per request", code="invalid_value", param=param)
    for index, text in enumerate(texts):
        where = param if isinstance(value, str) else f"{param}[{index}]"
        try:
            size = len(text.encode())
        except UnicodeEncodeError:  # a lone surrogate: valid JSON ("\\ud800"), and no text
            raise GatewayError(400, f"{where} holds a lone surrogate (such as \\ud800), which is not text",
                               code="invalid_value", param=where) from None
        if size > settings.embedding_max_input_bytes:
            raise GatewayError(400, f"{where} is longer than {settings.embedding_max_input_bytes} bytes",
                               code="invalid_value", param=where)
    return texts


# rag_documents.id is VARCHAR(128) (app/core/database.py): a longer id failed the whole batch's
# write, leaving the documents in one instance's memory only.
RAG_DOCUMENT_ID_MAX_CHARS = 128
# Pinecone's limit on a record's metadata, so metadata that fits there fits here (but for numbers like 1e308, which
# Postgres writes out: _number_bytes). Postgres also writes a space after each comma and colon, which is not counted: a
# list of 20,000 ones is 40,007 bytes here and comes back from it as 60,007. More than half as much again it never is.
_MAX_RAG_DOCUMENT_METADATA_BYTES = 40 * 1024
# Levels of objects and arrays a document's metadata may nest. json.loads takes
# far deeper nesting than json.dumps (here, in the store, in a query's reply)
# can write back before its RecursionError; metadata is a few flat fields.
_MAX_RAG_DOCUMENT_METADATA_DEPTH = 32


def _number_bytes(number: float) -> int:
    """The digits Postgres gives a number back in. It keeps jsonb's as numeric, and that knows no exponent: 1e308 comes
    back as 309 digits, and 1e-300 as 302. Such numbers are honest (a p-value, say), and a few of them take little; 40 KB
    of them were 1.7 MB in every reply and every load (SEC-R6-1)."""
    text = json.dumps(number)
    return len(format(Decimal(text), "f")) if "e" in text else len(text)


def _compact_json_bytes(value: object, *, max_depth: int, max_bytes: int, where: str) -> int | None:
    """The UTF-8 bytes of `value` (parsed JSON) as compact JSON, its numbers as Postgres writes them, or None if it
    cannot be kept.

    None when it nests deeper than `max_depth`, passes `max_bytes`, or holds
    NaN or Infinity (json.loads takes them; a reply is encoded with
    allow_nan=False). A 400 that names `where` when a key or a text in it is
    one that Postgres cannot keep (refuse_unstorable): a NUL, or a lone
    surrogate, which a reply's strict UTF-8 encode raises on as well. Stored,
    these made every later /v1/rag/query that returned the document a 500.

    Counted by walking the value with a loop instead of json.dumps(): dumps
    recurses, so metadata nested some 70,000 deep raised RecursionError (a
    500). The walk stops as soon as the count passes `max_bytes`, and counts a
    container's brackets and separators before it queues the members, so a
    list of 4 million zeros (an 8 MiB body) is refused at once instead of
    holding the event loop for seconds: it never visits more than about
    `max_bytes` items.
    """
    total, pending = 0, [(value, 1)]
    while pending:
        item, depth = pending.pop()
        if isinstance(item, (dict, list)):
            if depth > max_depth:
                return None
            total += 2 + max(len(item) - 1, 0)  # the brackets and the commas
            if isinstance(item, dict):
                total += len(item)  # the colons
            if total > max_bytes:
                return None
            if isinstance(item, dict):
                pending.extend((key, depth) for key in item)
                pending.extend((member, depth + 1) for member in item.values())
            else:
                pending.extend((member, depth + 1) for member in item)
            continue
        if isinstance(item, str):
            if len(item) + 2 > max_bytes - total:  # each character is a byte or more
                return None
            refuse_unstorable(item, where)
            total += len(json.dumps(item, ensure_ascii=False).encode("utf-8"))
        elif isinstance(item, float):
            if not math.isfinite(item):
                return None
            total += _number_bytes(item)
        else:  # a whole number, true, false or null
            total += len(json.dumps(item))
        if total > max_bytes:
            return None
    return total


def _check_document_id(doc_id, where: str) -> None:
    if not isinstance(doc_id, str) or not doc_id or len(doc_id) > RAG_DOCUMENT_ID_MAX_CHARS:
        raise GatewayError(400, f"{where} must be a non-empty string of at most {RAG_DOCUMENT_ID_MAX_CHARS} "
                                "characters", code="invalid_value", param=where)
    refuse_unstorable(doc_id, where)


async def _check_rag_documents(documents: list[dict]) -> None:
    """A 400 naming the first document field (`documents[i].id`, `.content` or `.metadata`) the RAG store cannot keep.

    An id must be a non-empty string the RAG table can hold: Postgres refused
    any other, so the document lived in one instance's memory only (a 200
    with persisted false), and a list or an object failed inside the gateway
    (a 500). Each document's id and metadata also stay in this process's
    memory beside its text (app/rag/store.py), so neither may be as big as
    the request, and both go back in query replies, so both must be JSON a
    reply can carry.
    """
    checked = 0
    for i, document in enumerate(documents):
        _check_document_id(document["id"], f"documents[{i}].id")
        content = document.get("content")
        if isinstance(content, str) and "\0" in content:  # the rest about it, _embedding_inputs says
            refuse_unstorable(content, f"documents[{i}].content")
        metadata = document.get("metadata")
        if metadata is None:
            continue
        size = _compact_json_bytes(
            metadata, max_depth=_MAX_RAG_DOCUMENT_METADATA_DEPTH, max_bytes=_MAX_RAG_DOCUMENT_METADATA_BYTES,
            where=f"documents[{i}].metadata") if isinstance(metadata, dict) else None
        if size is None:
            raise GatewayError(400, f"documents[{i}].metadata must be an object of at most "
                                    f"{_MAX_RAG_DOCUMENT_METADATA_BYTES} bytes as compact JSON, with each "
                                    "number written out in full (1e300 is 301 digits), nested at "
                                    f"most {_MAX_RAG_DOCUMENT_METADATA_DEPTH} levels deep, with no NaN "
                                    "and no Infinity",
                               code="invalid_value", param=f"documents[{i}].metadata")
        checked += size
        if checked >= _MAX_RAG_DOCUMENT_METADATA_BYTES:  # a body full of numbers takes most of a second in all
            checked = 0
            await asyncio.sleep(0)


async def _metered_embedding(request: Request, principal: Principal, model: str, texts: list[str], *,
                             purpose: str, embed, for_chat: bool = False):
    """Run `embed()` (embedding on the gateway's own key) metered like a chat call; its result.

    See _charged_embedding(), which also says what the call was charged.
    """
    result, _ = await _charged_embedding(request, principal, model, texts, purpose=purpose, embed=embed,
                                         for_chat=for_chat)
    return result


@dataclass(frozen=True)
class _EmbeddingCharge:
    """What one embedding call was charged: its tokens (the bound when the provider gave none) and cost."""

    tokens: int
    cost: CallCost


async def _charged_embedding(request: Request, principal: Principal, model: str, texts: Sequence[EmbeddingInput], *,
                             purpose: str, embed, for_chat: bool = False) -> tuple[Any, _EmbeddingCharge | None]:
    """Run `embed()` (embedding on the gateway's own key) metered like a chat call; its result and charge.

    The token quota and the USD budget are held before the call, at an upper
    bound of the texts, and settled to what it billed; the call gets a
    usage_log row. `embed()` returns the result and the EmbeddingCall it
    made; a call whose tokens are unknown is charged the bound. When it made
    no call (a retrieval its cache served), nothing was billed: both holds
    are given back, no row is written, and the charge is None. Raises the
    429/402 before anything is spent.

    A call that got no answer (embed() reports it: report_billable_attempt)
    is booked as a chat attempt that got none: a capped tenant is charged
    the bound, the quota counts it, and it gets an attempt:unanswered row.
    So is one whose answer cannot be used, at what it cost (attempt:unusable).
    `for_chat`: the call is a chat's retrieval, which X-InferRoute-Billed
    does not speak of.
    """
    tokens_bound = sum(input_tokens_bound(t, bytes_per_token=settings.budget_bytes_per_token) for t in texts)
    quota = await _reserve_quota(request, principal, tokens_bound)
    billing = current_billing() or _billing_context(request, principal, model, {})
    bound_usd = embedding_cost(model, tokens_bound).usd
    try:
        with billing_scope(billing):
            hold = await open_spend_hold(
                getattr(request.app.state, "budget_ledger", None),
                tenant_id=principal.tenant_id, key_id=principal.key_id, tenant_limits=_tenant_caps(principal),
                key_limits=principal.key_limits, model=model, bound_usd=bound_usd)
            async with hold:  # left without a settle, it gives the whole hold back
                # Its attempt line first, as for a chat call: a crash during the call still leaves a row.
                attempt = await billing.begin(EMBEDDING_PROVIDER, model, bound_usd, _held_usd(hold))
                async with _billable_attempts_paid_for(request, principal, model, hold, quota, {},
                                                       in_billed_header=not for_chat):
                    # A chat's retrieval is inside the chat's own wait (bounded_call), which says what a stop bills.
                    async with nullcontext() if for_chat else stoppable("embedding"):
                        result, call = await embed()
                    attempt.answered = True
                if call is not None:
                    usage = InferRouteUsage(input_tokens=call.tokens if call.tokens is not None else tokens_bound,
                                            output_tokens=0)
                    cost = embedding_cost(model, usage.input_tokens)
                    charged_usd = _charge(hold, cost)
                    await hold.settle(charged_usd)
    except BaseException as e:
        await quota.release()  # changes nothing once an unanswered call has settled it
        if isinstance(e, Exception):
            raise from_routing_failure(e) from None
        raise
    if call is None:
        billing.end(attempt)  # the RAG cache answered: no call was made
        await quota.release()
        return result, None
    await quota.settle(usage)
    charged = CallCost(cost.usd, cost.status if call.tokens is not None or cost.usd is None else "estimated")
    # In Prometheus spend too, as chat is (OBS-07): usage_log had it, the dashboards did not.
    record_billed_usage(principal.tenant_id, [PricedPart(model, usage, cost.usd)])
    _note_attempt_cost(charged)  # on the access line; a chat whose retrieval this is notes its own over it
    attempt.billed = True
    await _log_usage(
        principal.tenant_id, EMBEDDING_PROVIDER, model, usage.input_tokens, 0, routing_decision=purpose,
        trace_id=getattr(request.state, "trace_id", ""), cost_usd=cost.usd,
        request_id=getattr(request.state, "request_id", None), key_id=principal.key_id, requested_model=model,
        cost_status=charged.status, row_id=attempt.row_id, unit_prices=embedding_unit_prices(model),
        price_version=PRICE_VERSION, charged_usd=charged_usd,
    )
    return result, _EmbeddingCharge(usage.input_tokens, charged)


async def _embed_texts(embedding_service, texts: Sequence[EmbeddingInput], **options) -> tuple[list[list[float]], EmbeddingCall]:
    """`texts` embedded in one call (with the embeddings API's `options`), and that call, as _metered_embedding() takes them."""
    try:
        embeddings, tokens = await embedding_service.embed_with_usage(texts, **options)
    except ProviderError as e:
        if e.billable:
            report_billable_attempt(e)
        raise
    return embeddings, EmbeddingCall(tokens)


class _MeteredRetrieval:
    """The RAG service as a chat request's retrieval sees it: each query metered (_metered_rag_query)."""

    def __init__(self, request: Request, principal: Principal, rag_service):
        self._request = request
        self._principal = principal
        self._rag_service = rag_service

    async def query(self, tenant_id: str, namespace: str, query: str, top_k: int | None = None) -> list[dict]:
        # tenant_id is the principal's: the transform was built for it.
        return await _metered_rag_query(self._request, self._principal, self._rag_service, namespace, query,
                                        [query], top_k=top_k, for_chat=True)


def _retrieval_failed(error: ProviderError) -> ProviderError:
    """A chat retrieval's query embedding that got no answer, or none that can be used, as a failure
    X-InferRoute-Billed does not count.

    The header speaks of the model call, and none was made: the embedding is
    the gateway's own small call, booked on its own (its attempt:unanswered
    or attempt:unusable row, and what it cost). Counted as a maybe, it sent
    x-should-retry: false over a model call nobody made, and paused
    meshloop's runs (SK-P6-2). The reply is the 502 it was before package 6.
    On /v1/rag/query and /v1/embeddings the embedding is the call, and stays
    a maybe, or a yes.
    """
    what = "got no answer" if error.unanswered else "failed"
    return ProviderError.unavailable(error.provider_id, f"the retrieval's query embedding {what} ({error.message})",
                                     status=error.status)


@dataclass(frozen=True)
class _SearchFailed:
    """A retrieval whose embedding was answered, and billed, before its store failed with `error`."""

    error: Exception


async def _metered_rag_query(request: Request, principal: Principal, rag_service, namespace: str, query,
                             texts: list[str], *, top_k: int | None, for_chat: bool = False) -> list[dict]:
    """The documents of `namespace` that match `query`, its embedding metered as a call on the gateway's key.

    The bound (the bytes of `texts` at the budget's rate) is held first: only
    the service knows whether it will embed. An embedding call is charged
    what the provider billed (the bound, when it did not say) and leaves its
    own usage row ("rag:query") under the request's id. A result the
    service's cache served made no call: it costs nothing and leaves no row.
    A search that fails once its embedding was answered pays for it all the
    same. /v1/rag/query and a chat request with a namespace (for_chat) both
    retrieve through here.
    """
    body_hold: BodyHold | None = request.scope.get("state", {}).get(BODY_HOLD_STATE_KEY)

    async def search():
        with answered_embeddings() as answered, counting_documents(body_hold and body_hold.grow_by_document):
            try:
                retrieved = await rag_service.query_with_usage(principal.tenant_id, namespace, query, top_k=top_k)
            except ProviderError as e:
                if e.billable:
                    report_billable_attempt(e)
                    if for_chat:
                        raise _retrieval_failed(e) from None
                raise
            except asyncio.CancelledError:
                if answered:  # cut off in the store: booked as a call cut off while it embedded is
                    report_cancelled_attempt(EMBEDDING_PROVIDER, settings.rag_embedding_model)
                raise
            except Exception as e:
                if not answered:
                    raise
                return _SearchFailed(e), answered[-1]
        return retrieved.documents, retrieved.embedding_call

    found, charge = await _charged_embedding(request, principal, settings.rag_embedding_model, texts,
                                             purpose="rag:query", embed=search, for_chat=for_chat)
    if charge is not None and not for_chat:  # there the header speaks of the model call, and none was made
        mark_billed("yes")  # whatever fails from here on: the search, or its reply for want of memory
    if isinstance(found, _SearchFailed):
        raise from_routing_failure(found.error) from None
    if for_chat and body_hold is not None:
        body_hold.give_back_documents()  # of all it found, the prompt gets settings.rag_max_context_bytes at most
    return found


def _search_reply(documents: list[dict], namespace: str, hold: BodyHold | None) -> bytes:
    """/v1/rag/query's reply. `documents` is empty afterwards: each goes as it is written, and what is written is counted
    before the next, so that a search holds its documents twice for a moment at most, and then once.

    Its metadata is JSON already and goes in as it came. Parsed, and walked value by value, it held the event loop.
    """
    count, written = len(documents), [b'{"results":[']
    while documents:
        document = documents.pop(0)
        before = len(written)
        for name, value in document.items():
            text = value if name == "metadata" and isinstance(value, str) else _reply_json(value)
            written += [b"{" if len(written) == before else b",", _reply_json(name).encode(), b":", text.encode()]
        written.append(b"}," if documents else b"}")
        if hold is not None:
            hold.grow_by(sum(map(len, written[before:])))
    written.append(b'],"namespace":%b,"count":%d}' % (_reply_json(namespace).encode(), count))
    reply = b"".join(written)
    if hold is not None:
        hold.give_back_documents()
    return reply


def _reply_json(value: object) -> str:
    """`value` as FastAPI's own replies write it."""
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


async def _json_body(request: Request) -> dict:
    return await read_json_object(request)


@router.post("/v1/embeddings")
async def create_embeddings(request: Request):
    principal = require_tenant(request, "embeddings")
    body = await _json_body(request)
    rag_embedding = getattr(request.app.state, "rag_embedding", None)
    configured_model = settings.rag_embedding_model if rag_embedding is None else rag_embedding.model
    asked = read_embedding_request(body, configured_model=configured_model)
    check_embedding_model_allowed(principal, asked.model, configured_model=configured_model)
    # A token is at least a byte, so the size limit of a text bounds an array's tokens too.
    texts = (token_inputs(body.get("input"), max_inputs=settings.embedding_max_inputs,
                          max_tokens=settings.embedding_max_input_bytes)
             or _embedding_inputs(body.get("input"), "input"))
    if rag_embedding is None:
        raise GatewayError(503, "The embeddings service is not available on this gateway", error_type="server_error",
                           code="embeddings_unavailable")

    known = EMBEDDING_MODELS.get(asked.model)  # any other is the configured one
    size = asked.dimensions or (known.dimensions if known else settings.rag_embedding_dim)
    hold_vectors(request, held_bytes(len(texts), size))

    def embed():
        return _embed_texts(rag_embedding, texts, model=asked.model, dimensions=asked.dimensions,
                            user=upstream_id_for(principal.tenant_id))  # the tenant's upstream ID, as on chat

    vectors, charge = await _charged_embedding(request, principal, asked.model, texts, purpose="embeddings",
                                               embed=embed)
    mark_billed("yes")  # a failure from here on loses embeddings the provider billed
    assert charge is not None  # embed() always makes a call: only a cached retrieval makes none
    written = embeddings_reply(vectors, asked, prompt_tokens=charge.tokens, cost=charge.cost)
    if len(vectors) == 1:
        return Response(b"".join([piece async for piece in written]), media_type="application/json")
    return StreamingResponse(written, media_type="application/json")  # each vector's text gone before the next is made


def _body_namespace(body: dict) -> str:
    """The request's RAG namespace ("default" when it names none), or a 400."""
    try:
        return check_namespace(body.get("namespace", "default"))
    except UnsupportedValue as e:
        raise GatewayError(400, str(e), code=e.code, param=e.param) from None


@router.post("/v1/rag/query")
async def rag_query(request: Request):
    principal = require_tenant(request, "rag")
    body = await _json_body(request)
    tenant_id = principal.tenant_id
    namespace = _body_namespace(body)
    if not isinstance(body.get("query"), str):  # a list reached retrieval, which takes one text, and failed there: a 500
        raise GatewayError(400, "query must be a non-empty string", code="invalid_value", param="query")
    asked = parse_body(RagQueryBody, body)  # unknown fields, and a top_k that is not a whole number from 1 to 100
    query, top_k = asked.query, asked.top_k

    if not query:
        raise HTTPException(status_code=400, detail="query required")
    texts = _embedding_inputs(query, "query")
    refuse_unstorable(query, "query")  # no document holds what Postgres cannot keep

    rag_service = getattr(request.app.state, "rag_service", None)
    if rag_service is None:
        raise HTTPException(status_code=503, detail="RAG service not available")

    results = await _metered_rag_query(request, principal, rag_service, namespace, query, texts, top_k=top_k)
    hold: BodyHold | None = request.scope.get("state", {}).get(BODY_HOLD_STATE_KEY)
    if hold is not None:
        hold.reply_counted = True
    return Response(_search_reply(results, namespace, hold), media_type="application/json")


@router.post("/v1/rag/upsert")
async def rag_upsert(request: Request):
    principal = require_tenant(request, "rag")
    # The body, the embedding call and the store write, within one deadline
    # (app/gateway/write_deadline.py): a deleted tenant's repeated DELETE
    # relies on every upsert a cached key let in having ended by then.
    deadline = WriteDeadline.of(request)
    body = await deadline.read_body(lambda: _json_body(request))
    refuse_unknown_fields(body, ("namespace", "documents"))
    tenant_id = principal.tenant_id
    namespace = _body_namespace(body)
    documents = body.get("documents", [])

    if not documents:
        raise HTTPException(status_code=400, detail="documents required")
    if not isinstance(documents, list) or not all(isinstance(d, dict) and "id" in d for d in documents):
        raise GatewayError(400, "documents must be a list of objects with an id and a content",
                           code="invalid_value", param="documents")
    for i, document in enumerate(documents):
        refuse_unknown_fields(document, ("id", "content", "metadata"), where=f"documents[{i}].")
    await _check_rag_documents(documents)
    texts = _embedding_inputs([d.get("content") for d in documents], "documents.content")

    rag_service = getattr(request.app.state, "rag_service", None)
    if rag_service is None:
        raise HTTPException(status_code=503, detail="RAG service not available")

    rag_embedding = getattr(request.app.state, "rag_embedding", None)
    embeddings = None
    max_stored_bytes = _tenant_caps(principal).rag_storage_bytes
    # StorageFull and WrittenTooMuch, here before the embeddings are paid for and again from the upsert: app/gateway/errors.py
    await deadline.run(lambda: rag_service.refuse_past_limit(
        tenant_id, namespace, documents, with_vectors=bool(rag_embedding), max_stored_bytes=max_stored_bytes))
    if rag_embedding:
        hold_vectors(request, held_bytes(len(texts), settings.rag_embedding_dim))
        embeddings = await _metered_embedding(request, principal, rag_embedding.model, texts,
                                              purpose="rag:upsert",
                                              embed=lambda: deadline.run(lambda: _embed_texts(
                                                  rag_embedding, texts, user=upstream_id_for(tenant_id))))
        mark_billed("yes")  # the documents' embeddings are billed: a store that fails now loses them

    try:
        result = await deadline.run(lambda: rag_service.upsert(tenant_id, namespace, documents, embeddings,
                                                               max_stored_bytes=max_stored_bytes))
    except DocumentIdTaken as e:
        # The gateway's own state, not the caller's mistake: ids are per tenant
        # and namespace once the RAG table's key has moved, and a retry then
        # succeeds. The embeddings were made, and are billed.
        raise GatewayError(
            503, f"The document id {e.doc_id!r} cannot be stored yet: the gateway is still moving its RAG "
                 "table to per-tenant document ids, and none of this request's documents were stored. Retry "
                 "later.", error_type="server_error", code="rag_store_migrating", param="documents",
            headers={"Retry-After": str(_RAG_KEY_RETRY_AFTER_S)}) from None
    # persisted false: the documents are in this instance's memory only (Postgres is away, or a write failed in it).
    return {"status": "upserted", "count": result.count, "namespace": namespace, "persisted": result.persisted}


@router.post("/v1/rag/delete")
async def rag_delete(request: Request):
    """Delete documents of the caller's own namespace: those named in `ids`, or with `"all": true` every one."""
    principal = require_tenant(request, "rag")
    deadline = WriteDeadline.of(request)  # a tenant-data write, as the upsert is
    body = await deadline.read_body(lambda: _json_body(request))
    refuse_unknown_fields(body, ("namespace", "ids", "all"))
    namespace = _body_namespace(body)
    ids, everything = body.get("ids"), body.get("all", False)
    if not isinstance(everything, bool) or everything == (ids is not None):
        raise GatewayError(400, 'name the documents in ids, or say "all": true for the whole namespace, and not both',
                           code="invalid_value", param="ids")
    if not everything:
        if not isinstance(ids, list) or not 0 < len(ids) <= settings.embedding_max_inputs:
            raise GatewayError(400, f"ids must be a list of 1 to {settings.embedding_max_inputs} document ids",
                               code="invalid_value", param="ids")
        for i, doc_id in enumerate(ids):
            _check_document_id(doc_id, f"ids[{i}]")

    rag_service = getattr(request.app.state, "rag_service", None)
    if rag_service is None:
        raise HTTPException(status_code=503, detail="RAG service not available")
    try:
        count = await deadline.run(lambda: rag_service.delete(
            principal.tenant_id, namespace, ids, max_stored_bytes=_tenant_caps(principal).rag_storage_bytes))
    except (GatewayError, PoolBusy, DataRefused):
        raise
    except Exception as e:  # asyncpg, connection and backoff errors alike
        logger.warning("RAG documents could not be deleted: %s", told(e))
        raise GatewayError(503, "The document store did not answer, so the documents may still be there. Send the "
                                "request again", error_type="server_error", code="rag_store_unavailable",
                           headers={"Retry-After": "5"}) from None
    return {"status": "deleted", "count": count, "namespace": namespace}


# --- MCP Endpoints ---

def _mcp_off() -> GatewayError:
    # A 404, not a 503: the tools stay off until the operator turns them on,
    # so a client's retry could never succeed (INFERROUTE_MCP_ENABLED).
    return GatewayError(404, "MCP tools are turned off on this gateway", code="mcp_disabled")


def _tool_not_found() -> GatewayError:
    # The same answer for a tool nobody registered and one the caller's plan
    # does not grant: a tenant cannot learn which tools other tenants have.
    return GatewayError(404, "No MCP tool of this name is registered", code="tool_not_found", param="tool_name")


@router.post("/v1/mcp/tools/{tool_name}/invoke", dependencies=[Depends(tenant_with_scope("mcp"))])
async def mcp_invoke(tool_name: str, request: Request):
    principal = require_tenant(request, "mcp")
    payload = tool_arguments(await _json_body(request))

    mcp_gateway = getattr(request.app.state, "mcp_gateway", None)
    if mcp_gateway is None:
        raise _mcp_off()
    if not tool_granted(principal, tool_name):
        logger.info("MCP tool %r refused for tenant %s: not granted by its plan", tool_name, principal.tenant_id)
        raise _tool_not_found()

    deadline_s = requested_deadline_s(request)  # as on chat: X-Request-Timeout, else the gateway's own

    from app.mcp.gateway import MCPToolError, MCPToolNotFound
    try:
        body_hold: BodyHold | None = request.scope.get("state", {}).get(BODY_HOLD_STATE_KEY)
        result = await mcp_gateway.invoke(tool_name, payload, caller=upstream_id_for(principal.tenant_id),
                                          deadline_s=deadline_s, hold=body_hold and body_hold.grow_by)
        if body_hold is not None:
            body_hold.reply_counted = True
        # Written here, not by FastAPI, which walks a returned dict value by value: 0.5 s of the event loop for 3 MB.
        return JSONResponse({"status": "ok", "tool": tool_name, "result": result})
    except MCPToolNotFound:
        # A 404, not the 502 of an outage: a client retries a 502, and this
        # name will never be served until an operator registers it.
        raise _tool_not_found() from None
    except MCPToolError as e:
        raise HTTPException(status_code=422, detail=f"Tool error: {e}")
    except RuntimeError as e:
        # Its text names replicas and their errors (endpoints, internal
        # hosts): the operator's log has it, the tenant gets a generic reply.
        logger.warning("MCP tool %r failed for tenant %s: %s", tool_name, principal.tenant_id, e)
        raise _tool_unanswered(tool_name, e, deadline_s) from None


def _tool_unanswered(tool_name: str, error: Exception, deadline_s: float) -> GatewayError:
    """The reply for a tool call no tool server answered: it says whether the tool may have run."""
    from app.mcp.gateway import MCPBusy, MCPDeadline, MCPNoAnswer, MCPNoRoom, MCPStopped, MCPUnavailable
    if isinstance(error, MCPStopped):
        return ended_by_stop("tool call", "no")
    if isinstance(error, MCPNoAnswer):
        # Not for a client to repeat by itself: the SDKs obey x-should-retry over the status.
        what = ("had not answered when the gateway stopped (a deploy or a restart)" if error.stopped else
                f"did not answer within the call's deadline of {deadline_s:g} s ({REQUEST_TIMEOUT_HEADER} asks for "
                "another)" if error.timed_out else "got the call and gave no answer the gateway could use")
        return GatewayError(504 if error.timed_out else 502,
                            f"The tool {tool_name!r} {what}. It may have run, so calling it again may run it twice",
                            error_type="server_error", code="tool_may_have_run", headers={SHOULD_RETRY_HEADER: "false"})
    if isinstance(error, MCPNoRoom):
        whose = "this tenant's calls in flight hold" if error.status == 429 else "the calls in flight hold"
        return GatewayError(error.status, f"The tool {tool_name!r} ran, and its result was dropped: {whose} as much "
                                          "memory as they may. Calling it again runs it again",
                            error_type="rate_limit_error" if error.status == 429 else "server_error",
                            code="tool_may_have_run", headers={SHOULD_RETRY_HEADER: "false"})
    if isinstance(error, MCPDeadline):
        return GatewayError(504, f"The tool {tool_name!r} was not reached within the call's deadline of "
                                 f"{deadline_s:g} s; it did not run", error_type="server_error",
                            code="request_deadline_exceeded")
    if isinstance(error, MCPBusy):
        gateway_overloaded_total.labels(cause=error.full).inc()
        why = (f"The server of the tool {tool_name!r} already has as many of the gateway's calls in flight as one may "
               "have now" if error.full == "provider_share" else
               "The gateway has as many files and connections open as it may")
        return GatewayError(503, f"{why}; the tool did not run", error_type="server_error",
                            code="gateway_overloaded", headers={"Retry-After": "1"})
    if isinstance(error, MCPUnavailable) and error.retry_after_s is not None:
        return GatewayError(503, f"The tool {tool_name!r} is unavailable: its recent calls went unanswered. Try again "
                                 "after the Retry-After seconds", error_type="server_error", code="tool_unavailable",
                            headers={"Retry-After": str(max(1, math.ceil(error.retry_after_s)))})
    return GatewayError(502, f"The tool {tool_name!r} is unavailable: no replica of it answered",
                        error_type="server_error", code="upstream_error")


@router.post("/v1/mcp/servers/register", dependencies=[Depends(require_admin)])
async def mcp_register_server(request: Request):
    """Register an MCP server: tools/list discovers its tools, and the server
    becomes a replica of each one. Admin only: the gateway connects to the
    endpoint it is given, so an open version is a server-side request forgery."""
    body = parse_body(McpRegisterBody, await _json_body(request))
    replica_id, endpoint = body.replica_id, body.endpoint
    mcp_gateway = getattr(request.app.state, "mcp_gateway", None)
    if mcp_gateway is None:
        raise _mcp_off()
    try:
        tools = await mcp_gateway.discover(endpoint, replica_id)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"tools/list failed on {endpoint}: {e or type(e).__name__}")
    # persisted false: kept by this process only, until it restarts (app/mcp/registry.py).
    mcp_registry = getattr(request.app.state, "mcp_registry", None)
    persisted = await mcp_registry.keep(tools, replica_id, endpoint) if mcp_registry is not None else False
    return {"status": "registered", "replica": replica_id, "tools": tools, "persisted": persisted}


@router.post("/v1/mcp/tools/{tool_name}/register", dependencies=[Depends(require_admin)])
async def mcp_register(tool_name: str, request: Request):
    body = parse_body(McpRegisterBody, await _json_body(request))
    replica_id, endpoint = body.replica_id, body.endpoint
    refuse_unstorable(tool_name, "tool_name")

    mcp_registry = getattr(request.app.state, "mcp_registry", None)
    if mcp_registry is None:
        raise _mcp_off()

    mcp_registry.register(tool_name, replica_id, endpoint)
    persisted = await mcp_registry.keep([tool_name], replica_id, endpoint)
    return {"status": "registered", "tool": tool_name, "replica": replica_id, "persisted": persisted}


@router.get("/v1/mcp/tools")
async def mcp_list_tools(request: Request):
    """The tools the caller may invoke: a tenant sees only those its plan grants. Only the operator
    sees where each replica lives (an endpoint can name an internal host and carry its credentials),
    and how many calls it has (most of them other tenants')."""
    mcp_registry = getattr(request.app.state, "mcp_registry", None)
    if mcp_registry is None:
        return {"tools": []}
    replicas = mcp_registry.get_status()
    tools = mcp_registry.list_tools()
    principal = getattr(request.state, "principal", None)
    if not (principal and principal.is_admin):
        replicas = [{k: v for k, v in replica.items() if k not in ("endpoint", "in_flight")}
                    for replica in replicas]
    if principal is None or principal.is_tenant:
        tools = [tool for tool in tools if principal is not None and tool_granted(principal, tool)]
        replicas = [replica for replica in replicas if replica["tool_name"] in tools]
    return {"tools": tools, "replicas": replicas}


# --- Enhanced Health ---

def _sees_health_details(request: Request) -> bool:
    """The operator (the admin token), or open mode's local callers: the details name internal endpoints."""
    authenticator = get_authenticator(request.app)
    if authenticator.mode == "open" and open_mode_refusal(request) is None:
        return True
    return authenticator.is_operator(request.headers.get("authorization"), address=client_address(request))


def _shutting_down(request: Request) -> bool:
    # Set by the production entrypoint on SIGTERM (app/serve.py): a load
    # balancer sees the 503 while requests are still served, and moves away.
    return getattr(request.app.state, "shutting_down", False)


@router.get("/v1/health/live")
async def health_live(request: Request, response: Response):
    """Liveness: the process answers. No dependency is asked, so an outage elsewhere never restarts it."""
    if _shutting_down(request):
        response.status_code = 503
        return {"status": "shutting_down", "service": "inferroute"}
    return {"status": "ok", "service": "inferroute"}


async def _readiness(request: Request) -> tuple[str, dict[str, str]]:
    """("ok" | "not_ready" | "starting" | "shutting_down", each check's outcome) (app/gateway/readiness.py)."""
    if _shutting_down(request):
        return "shutting_down", {}
    if request.app.state.routing_service is None:
        return "starting", {}
    readiness = getattr(request.app.state, "readiness", None)
    if readiness is None:  # an app whose lifespan did not run (a test's) has no dependency to ask
        return "ok", {}
    verdict = await readiness.verdict()
    return ("ok" if verdict.ready else "not_ready"), verdict.checks


@router.get("/v1/health/ready")
async def health_ready(request: Request, response: Response):
    """Readiness: 503 while a dependency is down or shutdown has begun. The operator also sees each check."""
    status, checks = await _readiness(request)
    if status != "ok":
        response.status_code = 503
    body: dict[str, object] = {"status": status, "service": "inferroute"}
    if checks and _sees_health_details(request):
        body["checks"] = checks  # which dependency is down: the operator's, like the details below
    return body


@router.get("/v1/health")
async def health(request: Request, response: Response):
    """Readiness, as /v1/health/ready answers it; providers, MCP replicas and the migration state for the operator."""
    status, checks = await _readiness(request)
    if status != "ok":
        response.status_code = 503
    if status in ("shutting_down", "starting") or not _sees_health_details(request):
        return {"status": status, "service": "inferroute"}

    routing_service = request.app.state.routing_service
    providers = routing_service.get_provider_status()

    cache_status = "disabled"
    if hasattr(request.app.state, "cache_pipeline") and request.app.state.cache_pipeline:
        cache_status = "enabled"

    mcp_status = []
    mcp_registry = getattr(request.app.state, "mcp_registry", None)
    if mcp_registry:
        mcp_status = mcp_registry.get_status()

    return {
        "status": status,
        "service": "inferroute",
        "build": build_details(),
        "checks": checks,
        "providers": providers,
        "cache": cache_status,
        "mcp_replicas": mcp_status,
        "rate_limiting": "enabled" if getattr(request.app.state, "rate_limiter", None) else "disabled",
        "experiments": "enabled" if getattr(request.app.state, "ab_router", None) else "disabled",
        "rag": "enabled" if getattr(request.app.state, "rag_service", None) else "disabled",
        "tracing": "enabled" if getattr(request.app.state, "tracing_ctx", None) else "disabled",
        "db": {"migration": dict(db.migration)},
    }


# --- Routing Configs (Portkey-style per-tenant config management) ---
# A tenant reads its own configs. Only the admin token writes them: a config
# decides which providers a tenant's traffic goes to first. GET /v1/usage
# lives in app/gateway/usage.py.


def _config_registry(request: Request):
    config_registry = getattr(request.app.state, "config_registry", None)
    if config_registry is None:
        raise HTTPException(status_code=503, detail="Config registry not initialized")
    return config_registry


def _config_reader_tenant_id(request: Request) -> str:
    """The caller's own tenant; the admin token names one with ?tenant=<name> (or ?tenant_id=)."""
    params = request.query_params
    return readable_tenant_id(current_principal(request), params.get("tenant"), params.get("tenant_id"))


@router.get("/v1/routing/configs")
async def list_routing_configs(request: Request):
    """List all routing configs for the current tenant."""
    config_registry = _config_registry(request)
    tenant_id = _config_reader_tenant_id(request)
    configs = await config_registry.list_configs(tenant_id)
    return {"tenant_id": tenant_id, "configs": configs}


@router.post("/v1/routing/configs", dependencies=[Depends(require_admin)])
async def create_routing_config(request: Request):
    """Create or update a tenant's routing config. Admin only; the body names the tenant.

    Body:
    {
        "tenant": "acme",
        "config_id": "cfg_decide",
        "name": "Decision node — premium models",
        "targets": [
            {"provider": "openai", "model": "gpt-4o", "tier": "premium", "weight": 1.0},
            {"provider": "anthropic", "model": "claude-sonnet", "tier": "premium", "weight": 1.0}
        ],
        "fallback_targets": [
            {"provider": "groq", "model": "llama-3.3-70b", "tier": "standard", "weight": 1.0}
        ],
        "latency_budget_ms": null,
        "cost_ceiling": null,
        "retry_attempts": 3
    }
    "tenant_id" instead of "tenant" names an open-mode tenant by its ID.
    """
    config_registry = _config_registry(request)
    deadline = WriteDeadline.of(request)  # the body and the write, within one deadline (write_deadline.py)
    body = await deadline.read_body(request.json)
    if not isinstance(body, dict) or not body.get("config_id"):
        raise HTTPException(status_code=400, detail="A JSON object with a config_id is required")
    tenant_id = admin_named_tenant_id(body.get("tenant"), body.get("tenant_id"))
    try:
        config = config_from_body(body, tenant_id)
    except InvalidRoutingConfig as e:
        raise GatewayError(400, str(e), code="invalid_value", param=e.param) from None

    success = await deadline.run(lambda: config_registry.create(config))
    if not success:
        raise HTTPException(status_code=500, detail="Failed to save config")

    return {"status": "created", "config_id": config.config_id, "tenant_id": tenant_id}


@router.get("/v1/routing/configs/{config_id}")
async def get_routing_config(config_id: str, request: Request):
    """Get a specific routing config."""
    config_registry = _config_registry(request)
    tenant_id = _config_reader_tenant_id(request)
    refuse_unstorable(config_id, "config_id")  # %00 in the path: Postgres cannot look it up
    try:
        config = await config_registry.get(tenant_id, config_id)
    except ConfigLookupFailed as e:
        raise from_routing_failure(e) from None
    if config is None:
        raise HTTPException(status_code=404, detail="Config not found")
    return json.loads(config.to_json())  # the config as an object: to_json() alone went out as one JSON string


@router.delete("/v1/routing/configs/{config_id}", dependencies=[Depends(require_admin)])
async def delete_routing_config(config_id: str, request: Request):
    """Delete a tenant's routing config. Admin only: ?tenant=<name> (or ?tenant_id=<id>) names the tenant."""
    config_registry = _config_registry(request)
    params = request.query_params
    tenant_id = admin_named_tenant_id(params.get("tenant"), params.get("tenant_id"))
    refuse_unstorable(config_id, "config_id")
    success = await config_registry.delete(tenant_id, config_id)
    if not success:
        raise HTTPException(status_code=404, detail="Config not found")
    return {"status": "deleted", "config_id": config_id}


@router.delete("/v1/mcp/replicas/{replica_id}", dependencies=[Depends(require_admin)])
async def mcp_remove_replica(replica_id: str, request: Request):
    """Take back a registration (?tool=<name> for one tool, else every tool the replica serves).

    Registrations outlive a restart (Postgres keeps them), so this is the only
    way to stop sending tenants' tool arguments to an endpoint. Other
    instances drop it at their next start. persisted false: Postgres was not
    reached and still has it.
    """
    mcp_registry = getattr(request.app.state, "mcp_registry", None)
    if mcp_registry is None:
        raise _mcp_off()
    tool = request.query_params.get("tool")
    refuse_unstorable(replica_id, "replica_id")
    refuse_unstorable(tool or "", "tool")
    tools, persisted = await mcp_registry.remove(replica_id, tool)
    if not tools:
        if not persisted:  # nothing here, and Postgres, which may have it, was not reached: worth a retry
            raise HTTPException(status_code=503, detail="Postgres was not reached: nothing was removed")
        raise HTTPException(status_code=404, detail=f"No replica {replica_id!r} is registered")
    return {"status": "removed", "replica": replica_id, "tools": tools, "persisted": persisted}
