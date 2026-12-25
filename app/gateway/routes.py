import asyncio
import json
import math
import time
import logging
from datetime import datetime, timezone

import anyio
import asyncpg
from fastapi import APIRouter, Depends, Request, HTTPException
from pydantic import ValidationError
from app.auth.authenticator import Principal, default_tenant_limits
from app.auth.keys import Limits
from app.budget.estimate import token_bound
from app.budget.hold import BoundSettings, BudgetHold, open_hold, open_spend_hold
from app.cache.policy import CachePolicy
from app.gateway.access import (
    admin_named_tenant_id,
    current_principal,
    readable_tenant_id,
    require_admin,
    require_tenant,
)
from app.gateway.attribution import METADATA_HEADER, merged_metadata
from app.gateway.errors import GatewayError, from_routing_failure, from_validation_error
from app.gateway.middleware import client_address, get_authenticator, open_mode_refusal
from app.gateway.models import (
    InferRouteRequest,
    InferRouteResponse,
    InferRouteUsage,
    TextPart,
    UnsupportedValue,
    message_text,
)
from app.gateway.openai_format import chat_completion, routing_block
from app.gateway.streaming import ChatCompletionStream, EventStreamResponse, StreamResult
from app.gateway.usage_outbox import UsageOutbox
from app.observability.metrics import (
    request_total,
    request_duration,
    rag_augmented_total,
    rag_context_tokens,
    time_to_first_token,
    usage_rows_dropped_total,
    usage_rows_replayed_total,
    usage_rows_spooled_total,
)
from app.observability.trace_context import TraceContext
from app.observability.usage_metrics import record_billed_usage
from app.core.database import db
from app.core.config import settings
from app.ratelimit.quota import UNLIMITED, QuotaHold
from app.routing.model_pinning import is_auto_model, parse_model
from app.routing.pricing import CallCost, PricedPart, embedding_cost, priced_parts, total_cost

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

    internal_request = getattr(request.state, "internal_request", None)
    prompt_text = " ".join(message_text(m) for m in internal_request.messages) if internal_request else ""
    usage = usage or getattr(response, "usage", None) or InferRouteUsage(input_tokens=0, output_tokens=0)

    attributes = dict(
        prompt=prompt_text[:2000],
        completion=(getattr(response, "content", None) or "")[:2000],
        model=getattr(response, "model", "") or "",
        provider=provider,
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
        """Count what a served reply used. Never raises: the reply goes back regardless."""
        await self._each(lambda hold: hold.settle(usage.input_tokens + usage.output_tokens))

    async def release(self) -> None:
        """Nothing was used (an error, a cache hit): give every held token back."""
        await self._each(lambda hold: hold.release())

    async def _each(self, step) -> None:
        for hold in self._holds:
            with anyio.CancelScope(shield=True):  # a client that hangs up must not strand its hold
                try:
                    await step(hold)
                except Exception as e:  # a quota store outage must not lose a reply
                    logger.warning("Quota settle failed (non-fatal): %s", e)


async def _reserve_quota(request: Request, principal: Principal, tokens: int) -> QuotaHolds:
    """The quota's hard stop, BEFORE any provider is called: let the call in and hold `tokens`.

    Checking after the call (as before) threw away replies that were already
    billed; checking without holding let concurrent calls all see the same
    room. Raises the 429 when a scope is used up.
    """
    quota_enforcer = getattr(request.app.state, "quota_enforcer", None)
    if quota_enforcer is None:
        return QuotaHolds([])
    held: list[QuotaHold] = []
    for label, scope, limits in _quota_scopes(principal):
        result, hold = await quota_enforcer.reserve(scope, tokens, **limits)
        if hold is not None:
            held.append(hold)
        if not result.allowed:
            await QuotaHolds(held).release()
            raise GatewayError(
                429, f"Token quota exceeded for this {label}",
                error_type="rate_limit_error", code="quota_exceeded",
                headers={"Retry-After": str(result.retry_after_s)},
                extra={
                    "daily_remaining": result.daily_remaining,
                    "monthly_remaining": result.monthly_remaining,
                    "reset_at": result.reset_at,
                },
            )
    return QuotaHolds(held)


def _chat_token_bound(request: Request, internal_request: InferRouteRequest) -> int:
    registry = getattr(request.app.state, "registry", None)
    return token_bound(
        internal_request, registry.get_all() if registry else [],
        bytes_per_token=settings.budget_bytes_per_token,
        tokens_per_image=settings.budget_tokens_per_image,
        assumed_output_tokens=settings.budget_assumed_output_tokens,
    )


_USAGE_INSERT = """INSERT INTO usage_log
    (tenant_id, provider, model, input_tokens, output_tokens, total_tokens, cost_usd, cache_hit,
     routing_decision, trace_id, request_id, key_id, requested_model, cache_read_tokens,
     cache_write_tokens, finish_reason, metadata, cost_usd_exact, created_at)
    VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16, $17::jsonb, $18,
            COALESCE($19::timestamptz, NOW()))"""

# Failures that say this row cannot go in as it is (a value out of range, a
# broken constraint, a malformed row read back from the outbox). Every other
# failure (Postgres down, unreachable, timing out, its schema not in place
# yet, or one we did not foresee) keeps the row in the outbox: a billing row
# dropped on a surprise error is worse than a file that grows, which the
# spooled metric shows. ValueError covers asyncpg's client-side DataError.
_ROW_REJECTED = (asyncpg.DataError, asyncpg.IntegrityConstraintViolationError, ValueError, TypeError, KeyError)

_outbox = UsageOutbox(settings.usage_outbox_path)
_replay_task: asyncio.Task | None = None


async def _insert_usage(args: list, created_at: datetime | None = None) -> None:
    pool = await db.get_pool()
    async with pool.acquire() as conn:
        await conn.execute(_USAGE_INSERT, *args, created_at)


async def _log_usage(tenant_id: str, provider: str, model: str,
                     input_tokens: int, output_tokens: int,
                     cache_hit: bool = False, routing_decision: str = "",
                     trace_id: str = "", cost_usd: float | None = 0.0, *,
                     request_id: str | None = None, key_id: str | None = None,
                     requested_model: str | None = None, cache_read_tokens: int = 0,
                     cache_write_tokens: int = 0, finish_reason: str | None = None,
                     metadata: dict[str, str] | None = None):
    """One usage_log row per served request: the billing and attribution record.

    `model` is the model that served the call, `requested_model` the one the
    caller named. cost_usd None = price unknown (NULL). Never raises. While
    Postgres is away the row waits in the local outbox, and goes in, with the
    time it was made, once Postgres takes rows again.
    """
    args = [
        tenant_id, provider, model, input_tokens, output_tokens,
        input_tokens + output_tokens, cost_usd, cache_hit, routing_decision, trace_id,
        request_id, key_id, requested_model, cache_read_tokens, cache_write_tokens,
        finish_reason, json.dumps(metadata or {}), cost_usd,
    ]
    try:
        await _insert_usage(args)
    except _ROW_REJECTED as e:
        _drop(request_id, e)
        return
    except Exception as e:
        _keep_for_later(args, request_id, e)
        return
    start_usage_replay()  # Postgres takes rows again: write any it missed


def _keep_for_later(args: list, request_id: str | None, error: Exception) -> None:
    row = {"args": args, "created_at": datetime.now(timezone.utc).isoformat()}
    try:
        _outbox.append(row)
    except OSError as disk_error:
        usage_rows_dropped_total.inc()
        logger.error("Usage row for request %s LOST: Postgres is unavailable (%s) and the outbox %s "
                     "could not keep it (%s)", request_id, error, _outbox.path, disk_error)
        return
    usage_rows_spooled_total.inc()
    logger.warning("Postgres is unavailable (%s): the usage row for request %s waits in %s and is written "
                   "when Postgres is back", error, request_id, _outbox.path)


def _drop(request_id: str | None, error: Exception) -> None:
    usage_rows_dropped_total.inc()
    logger.error("Usage row for request %s rejected by Postgres and dropped: %s", request_id, error)


def start_usage_replay() -> None:
    """Replay the outbox in the background, one replay per process at a time: nobody waits on it."""
    global _replay_task
    if not _outbox.pending() or (_replay_task is not None and not _replay_task.done()):
        return
    _replay_task = asyncio.get_running_loop().create_task(replay_usage_outbox())


async def stop_usage_replay() -> None:
    """For shutdown: a replay cut off here keeps the rows it did not write for the next one."""
    if _replay_task is not None and not _replay_task.done():
        _replay_task.cancel()
        await asyncio.gather(_replay_task, return_exceptions=True)


async def replay_usage_outbox() -> int:
    """Write the rows the outbox kept while Postgres was away. Returns how many went in. Never raises."""
    written = 0

    async def write(row: dict) -> None:
        nonlocal written
        try:
            await _insert_usage(row["args"], datetime.fromisoformat(row["created_at"]))
        except _ROW_REJECTED as e:
            _drop(_kept_request_id(row), e)
            return
        written += 1
        usage_rows_replayed_total.inc()

    try:
        await _outbox.replay(write)
    except OSError as e:
        logger.warning("Usage outbox replay failed, retried after the next row: %s", e)
    if written:
        logger.info("Wrote %d usage rows kept while Postgres was away", written)
    return written


def _kept_request_id(row) -> str | None:
    try:
        return row["args"][10]
    except (KeyError, IndexError, TypeError):
        return None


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
    registry = getattr(request.app.state, "registry", None)
    return await open_hold(
        getattr(request.app.state, "budget_ledger", None),
        tenant_id=principal.tenant_id, key_id=principal.key_id,
        tenant_limits=_tenant_caps(principal), key_limits=principal.key_limits,
        request=internal_request, providers=registry.get_all() if registry else [],
        bound_settings=_bound_settings(),
    )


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


def _call_metadata(request: Request, internal_request: InferRouteRequest) -> dict[str, str]:
    try:
        return merged_metadata(internal_request.metadata, request.headers.get(METADATA_HEADER))
    except UnsupportedValue as e:
        raise GatewayError(400, str(e), code=e.code, param=e.param) from None


def _augment(message, context: str):
    """The last user message with retrieved context in front; images and other fields kept."""
    if isinstance(message.content, list):
        prefix = TextPart(type="text", text=f"Context:\n{context}\n\nQuestion: ")
        return message.model_copy(update={"content": [prefix, *message.content]})
    return message.model_copy(update={"content": f"Context:\n{context}\n\nQuestion: {message.content}"})


def _within_bytes(text: str, limit: int) -> str:
    """`text` cut to at most `limit` UTF-8 bytes, never inside a character."""
    encoded = text.encode()
    if len(encoded) <= limit:
        return text
    return encoded[:limit].decode(errors="ignore")


def _build_rag_transform(rag_service, tenant_id: str, namespace: str, top_k: int = 3):
    """Build a transform callback that augments the prompt with RAG context.

    Returns (transform_callback, rag_metadata_holder).
    rag_metadata_holder is a dict that will be populated with retrieval info
    after the transform runs (on cache miss).
    """
    rag_metadata = {"namespace": namespace, "retrieved": 0, "sources": [], "context_tokens": 0, "cache_hit": False}

    async def transform(original_request: InferRouteRequest) -> InferRouteRequest:
        # Extract the last user message for RAG query
        user_message = ""
        for msg in reversed(original_request.messages):
            if msg.role == "user":
                user_message = message_text(msg)
                break
        if not user_message:
            return original_request

        # Retrieve relevant documents
        results = await rag_service.query(tenant_id, namespace, user_message, top_k=top_k)
        if not results:
            return original_request

        # Build context block
        context_parts = []
        sources = []
        for r in results:
            context_parts.append(r["content"])
            sources.append({
                "doc_id": r["doc_id"],
                "score": r["score"],
                "source": r["source"],
            })

        context = _within_bytes("\n\n".join(context_parts), settings.rag_max_context_bytes)
        context_tokens = len(context) // 4  # rough estimate

        # Update metadata
        rag_metadata["retrieved"] = len(results)
        rag_metadata["sources"] = sources
        rag_metadata["context_tokens"] = context_tokens

        # Track metrics
        rag_augmented_total.labels(tenant_id=tenant_id, namespace=namespace).inc()
        rag_context_tokens.labels(namespace=namespace).observe(context_tokens)

        # A copy, not a mutation: the original keys the cache. Every other
        # message and field (tool turns, tools, sampling) is kept as it was.
        messages = list(original_request.messages)
        last = len(messages) - 1
        if messages[last].role == "user":
            messages[last] = _augment(messages[last], context)
        return original_request.model_copy(update={"messages": messages})

    return transform, rag_metadata


def _provider(request: Request, provider_id: str):
    registry = getattr(request.app.state, "registry", None)
    if registry is None:
        return None
    return next((p for p in registry.get_all() if p.provider_id == provider_id), None)


def _priced_parts(request: Request, response: InferRouteResponse) -> list[PricedPart]:
    """Each model that billed for one upstream call, priced at its own rates."""
    provider = _provider(request, response.provider)
    return priced_parts(response.model or "", response.usage, provider, billed_usage=response.billed_usage)


def _call_cost(request: Request, response: InferRouteResponse) -> CallCost:
    """What one billed upstream call cost, priced by the model(s) that served it."""
    return total_cost(_priced_parts(request, response))


async def _parse_chat_request(request: Request) -> InferRouteRequest:
    try:
        body = await request.json()
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise GatewayError(400, "The request body is not valid JSON", code="invalid_json") from None
    if not isinstance(body, dict):
        raise GatewayError(400, "The request body must be a JSON object", code="invalid_json")
    try:
        return InferRouteRequest.model_validate(body)
    except ValidationError as e:
        raise from_validation_error(e) from None


def _routing_headers(request: Request, tenant_id: str) -> dict:
    # Trace context plus InferRoute's own routing inputs. Adapters forward
    # only the trace headers upstream (app/adapters/base.py).
    extra_headers = _build_trace_headers(request) or {}
    config_id = request.headers.get("x-config-id")
    if config_id:
        extra_headers["x-config-id"] = config_id
    extra_headers["x-tenant-id"] = tenant_id
    return extra_headers


# Cache-Control: an SSE body is never stored. X-Accel-Buffering: nginx
# would otherwise hold the chunks back and deliver the reply all at once.
_STREAM_HEADERS = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


class _StreamAccounting:
    """The books for one streamed call, kept as for a plain call, however the stream ended.

    The budget hold is settled, quotas consumed, usage_log written, and the
    metrics and trace span recorded, with what was known when the stream
    ended. A stream that broke off before the provider reported its usage
    (the client went away, the provider failed part-way) has an unknown
    cost: output tokens, thinking included, are counted only at the end. So
    a capped tenant is charged its whole reservation (BudgetHold.settle(None)
    keeps the cap), and the usage row has the input counted so far, a NULL
    cost and routing_decision "stream:client_closed" or "stream:upstream_error".
    """

    def __init__(self, request: Request, principal: Principal, internal_request: InferRouteRequest,
                 hold: BudgetHold, metadata: dict[str, str], quota: QuotaHolds):
        self._request = request
        self._principal = principal
        self._internal_request = internal_request
        self._hold = hold
        self._metadata = metadata
        self._quota = quota
        self._cost: CallCost | None = None
        self._parts: list[PricedPart] = []

    def summary(self, result: StreamResult) -> tuple[CallCost, dict]:
        cost = self._price(result)
        routing = routing_block(
            self._internal_request, result.reply, cost=cost, cache_status="bypass",  # streams skip the cache
            strategy=getattr(self._request.app.state, "strategy_name", "intelligence_aware"),
            latency_ms=(time.monotonic() - result.started_at) * 1000, complexity=None, tier=None, ab_variant=None,
        )
        ttft = result.time_to_first_token_s
        routing["time_to_first_token_ms"] = round(ttft * 1000, 1) if ttft is not None else None
        return cost, routing

    async def settle(self, result: StreamResult) -> None:
        cost = self._price(result)
        # First: the money; never raises.
        if cost.status == "estimated":
            await self._hold.settle_estimate(cost.usd)
        else:
            await self._hold.settle(cost.usd)
        usage = self._usage(result)
        await self._quota.settle(usage)
        routing_decision = "stream" if result.outcome == "finished" else f"stream:{result.outcome}"
        for record in (self._record_metrics, self._record_trace):
            try:  # a metrics or tracing bug must not cost the usage row
                record(result, cost, routing_decision)
            except Exception:
                logger.exception("Recording a stream's %s failed", record.__name__)
        await _log_usage(
            self._principal.tenant_id, result.provider_id, self._model(result),
            usage.input_tokens, usage.output_tokens,
            cache_hit=False, routing_decision=routing_decision,
            trace_id=getattr(self._request.state, "trace_id", ""),
            cost_usd=cost.usd,
            request_id=getattr(self._request.state, "request_id", None),
            key_id=self._principal.key_id,
            requested_model=self._internal_request.model,
            cache_read_tokens=usage.cache_read_tokens,
            cache_write_tokens=usage.cache_write_tokens,
            finish_reason=result.finish_reason,
            metadata=self._metadata,
        )

    @staticmethod
    def _model(result: StreamResult) -> str:
        return result.reply.model if result.reply is not None else result.start.model

    @staticmethod
    def _reported(result: StreamResult) -> bool:
        return result.reply is not None and result.usage_reported

    def _usage(self, result: StreamResult) -> InferRouteUsage:
        """The provider's usage; for a stream that broke off, an estimate of it.

        The input was counted when the reply started; the output is at least
        what reached the client, sized as the budget sizes text. It is a
        floor: thinking and unsent tokens are billed too but cannot be seen.
        """
        if self._reported(result):
            return result.usage
        usage = result.usage
        relayed = math.ceil(result.relayed_bytes / settings.budget_bytes_per_token)
        return usage.model_copy(update={"output_tokens": max(usage.output_tokens, relayed)})

    def _price(self, result: StreamResult) -> CallCost:
        # Once: the usage chunk and the settlement must show the same cost.
        if self._cost is None:
            if self._reported(result):
                self._parts = _priced_parts(self._request, result.reply)
                self._cost = total_cost(self._parts)
            else:
                # Never free: a stream the client left was still billed for
                # its input and for what was written before it left.
                provider = _provider(self._request, result.provider_id)
                usage = self._usage(result)
                self._parts = priced_parts(self._model(result), usage, provider)
                estimate = total_cost(self._parts)
                self._cost = CallCost(usd=estimate.usd, status="estimated" if estimate.usd is not None else "unknown")
        return self._cost

    def _record_metrics(self, result: StreamResult, cost: CallCost, routing_decision: str) -> None:
        tenant_id = self._principal.tenant_id
        record_billed_usage(tenant_id, self._parts)
        status = {"finished": "success", "upstream_error": "error"}.get(result.outcome, result.outcome)
        request_total.labels(provider=result.provider_id, status=status, tenant_id=tenant_id).inc()
        if result.outcome == "finished":
            request_duration.labels(provider=result.provider_id).observe(time.monotonic() - result.started_at)
        if result.time_to_first_token_s is not None:
            time_to_first_token.labels(provider=result.provider_id).observe(result.time_to_first_token_s)

    def _record_trace(self, result: StreamResult, cost: CallCost, routing_decision: str) -> None:
        reply = result.reply or InferRouteResponse(id=result.start.response_id, model=result.start.model,
                                                   usage=result.usage, provider=result.provider_id)
        _record_llm_trace(self._request, reply, provider=result.provider_id, routing_decision=routing_decision,
                          cost=cost, usage=result.usage)
        end_span = getattr(self._request.state, "end_trace_span", None)
        if end_span is not None:
            end_span()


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
                       quota: QuotaHolds) -> EventStreamResponse:
    """stream: true. Every failure before the reply starts is raised here, with its normal HTTP status."""
    started_at = time.monotonic()
    tenant_id = principal.tenant_id
    routing_service = getattr(request.app.state, "routing_service", None)
    if routing_service is None:
        await quota.release()
        raise GatewayError(503, "No providers available", error_type="server_error",
                           code="no_provider_available")
    hold = BudgetHold.inactive()
    try:
        # Reserved before any provider is called, as for a plain call: 402/503/400 here.
        hold = await _open_budget(request, principal, internal_request)
        covered = _covered(transform, hold)
        route_request = await covered(internal_request) if covered is not None else internal_request
        # Failover happens inside, until a provider's reply has started.
        opened = await routing_service.open_stream(route_request, extra_headers=extra_headers)
    except BaseException as e:
        await hold.release()
        await quota.release()
        if isinstance(e, Exception):
            request_total.labels(provider="unknown", status="error", tenant_id=tenant_id).inc()
            raise from_routing_failure(e) from None
        raise
    accounting = _StreamAccounting(request, principal, internal_request, hold, metadata, quota)
    include_usage = bool(internal_request.stream_options and internal_request.stream_options.include_usage)
    stream = ChatCompletionStream(opened, accounting, include_usage=include_usage, started_at=started_at)
    request.state.stream_ends_trace_span = True  # the accounting ends it, once the usage is known
    return EventStreamResponse(stream, headers=_STREAM_HEADERS)


async def _classify(request: Request, internal_request: InferRouteRequest) -> tuple[str, str]:
    complexity, tier = "medium", "standard"
    try:
        registry = getattr(request.app.state, "registry", None)
        if registry and hasattr(registry.strategy_instance, "classify_complexity"):
            complexity, _ = await registry.strategy_instance.classify_complexity(internal_request)
            tier = {"simple": "cheap", "medium": "standard", "complex": "premium"}.get(complexity, "standard")
    except Exception:
        pass
    return complexity, tier


async def _serve(request: Request, tenant_id: str, internal_request: InferRouteRequest, *, transform,
                 extra_headers: dict, preferred_provider: str | None,
                 policy: CachePolicy) -> tuple[InferRouteResponse, str]:
    """The reply and where it came from: "exact" | "semantic" | "coalesced" | "upstream" | "miss"."""
    cache_pipeline = getattr(request.app.state, "cache_pipeline", None)
    if cache_pipeline is not None:
        return await cache_pipeline.process(
            tenant_id, internal_request, transform=transform,
            extra_headers=extra_headers, preferred_provider=preferred_provider, policy=policy,
        )
    routing_service = getattr(request.app.state, "routing_service", None)
    if routing_service is None:
        raise GatewayError(503, "No providers available", error_type="server_error",
                           code="no_provider_available")
    route_request = await transform(internal_request) if transform is not None else internal_request
    response = await routing_service.route(
        route_request, extra_headers=extra_headers, preferred_provider=preferred_provider,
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
async def chat_completions(request: Request):
    principal = require_tenant(request)
    internal_request = await _parse_chat_request(request)
    request.state.internal_request = internal_request
    metadata = _call_metadata(request, internal_request)
    _check_model_allowed(request, principal, internal_request.model)
    tenant_id = principal.tenant_id
    extra_headers = _routing_headers(request, tenant_id)

    # RAG augmentation setup (only if namespace provided and RAG service available)
    rag_transform = None
    rag_metadata = None
    namespace = internal_request.namespace
    if namespace:
        rag_service = getattr(request.app.state, "rag_service", None)
        if rag_service is not None:
            rag_transform, rag_metadata = _build_rag_transform(rag_service, tenant_id, namespace)

    quota = await _reserve_quota(request, principal, _chat_token_bound(request, internal_request))
    if internal_request.stream:
        return await _stream_chat(request, principal, internal_request, extra_headers, metadata, rag_transform,
                                  quota)

    # A named model is served by exactly that model: complexity tiers, A/B
    # variants and shadow traffic apply only when the router chooses ("auto").
    auto = is_auto_model(internal_request.model)
    ab_router = getattr(request.app.state, "ab_router", None) if auto else None
    variant = preferred_provider = None
    if ab_router is not None:
        variant = ab_router.assign_variant(tenant_id, internal_request.user or "")
        preferred_provider = ab_router.get_provider_for_variant(variant)
    start = time.monotonic()
    try:
        # The budget hold reserves before any provider is called and is
        # settled (or released, on any error or cancellation) before it closes.
        async with await _open_budget(request, principal, internal_request) as hold:
            # Inside the hold: the classifier can be a paid call, and a request
            # refused for its budget must not cost the gateway one.
            complexity, tier = await _classify(request, internal_request) if auto else (None, None)
            response, source = await _serve(
                request, tenant_id, internal_request, transform=_covered(rag_transform, hold),
                extra_headers=extra_headers, preferred_provider=preferred_provider,
                policy=CachePolicy.from_header(request.headers.get("cache-control")),
            )
            # Only an upstream call is billed. Cache hits ("exact", "semantic")
            # and coalesced followers reuse a reply that was already paid for.
            billed = source in ("upstream", "miss")
            parts = _priced_parts(request, response) if billed else []
            cost = total_cost(parts) if billed else CallCost.not_billed()
            await hold.settle(cost.usd)
    except BaseException as e:
        await quota.release()
        if isinstance(e, Exception):
            request_total.labels(provider="unknown", status="error", tenant_id=tenant_id).inc()
            raise from_routing_failure(e) from None
        raise
    duration = time.monotonic() - start

    request_total.labels(provider=response.provider, status="success", tenant_id=tenant_id).inc()
    request_duration.labels(provider=response.provider).observe(duration)
    record_billed_usage(tenant_id, parts)
    rag_used = rag_metadata if rag_metadata and rag_metadata["retrieved"] > 0 else None
    routing_decision = f"cache:{source}" if source != "miss" else "direct"
    _record_llm_trace(request, response, provider=response.provider, cache_hit=not billed,
                      routing_decision=routing_decision, complexity=complexity, rag_metadata=rag_used, cost=cost)

    # The reply is already paid for: from here on nothing may lose it.
    if billed:
        await quota.settle(response.usage)
    else:  # a cache hit cost nothing, so it uses no quota either
        await quota.release()
    await _log_usage(
        tenant_id, response.provider, response.model,
        response.usage.input_tokens, response.usage.output_tokens,
        cache_hit=not billed, routing_decision=routing_decision,
        trace_id=getattr(request.state, "trace_id", ""),
        cost_usd=cost.usd,
        request_id=getattr(request.state, "request_id", None),
        key_id=principal.key_id,
        requested_model=internal_request.model,
        cache_read_tokens=response.usage.cache_read_tokens,
        cache_write_tokens=response.usage.cache_write_tokens,
        finish_reason=response.finish_reason,
        metadata=metadata,
    )

    # Record A/B outcome — only for billed calls actually served by the
    # variant's provider (cache hits would skew latency and cost).
    if ab_router is not None and variant and billed:
        ab_router.record_outcome(variant, cost=cost.usd or 0.0, latency_ms=duration * 1000,
                                 provider=response.provider)

    if auto:
        shadow_mgr, shadow_provider = _shadow_target(request)
        if shadow_provider is not None:
            await shadow_mgr.maybe_shadow(internal_request, shadow_provider.adapter)

    if rag_used:
        rag_metadata["cache_hit"] = not billed
    routing = routing_block(
        internal_request, response, cost=cost, cache_status=source,
        strategy=getattr(request.app.state, "strategy_name", "intelligence_aware"),
        latency_ms=duration * 1000, complexity=complexity, tier=tier, ab_variant=variant,
    )
    return chat_completion(response, cost=cost, routing=routing, rag=rag_used)


@router.post("/v1/feedback")
async def submit_feedback(request: Request):
    body = await request.json()

    trace_id = body.get("trace_id")
    thumbs = body.get("thumbs")
    comment = body.get("comment", "")

    if not trace_id or thumbs not in ("up", "down"):
        raise HTTPException(status_code=400, detail="trace_id and thumbs (up/down) required")

    feedback_store = getattr(request.app.state, "feedback_store", None)
    if feedback_store is None:
        raise HTTPException(status_code=503, detail="Feedback storage not available")

    await feedback_store.record(trace_id=trace_id, thumbs=thumbs, comment=comment)
    return {"status": "recorded", "trace_id": trace_id, "thumbs": thumbs}


@router.get("/v1/feedback/stats")
async def feedback_stats(request: Request):
    feedback_store = getattr(request.app.state, "feedback_store", None)
    if feedback_store is None:
        return {"total": 0}
    return await feedback_store.get_stats()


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
    body = await request.json()
    try:
        swap = await ab_router.promote(
            reason=body.get("reason", ""),
            new_challenger=body.get("new_challenger"),
            min_samples=int(body.get("min_samples", 0)),
            redis=getattr(request.app.state, "redis", None),
        )
    except ValueError as e:
        raise HTTPException(status_code=409, detail=str(e))
    return swap


@router.get("/v1/experiments/swaps")
async def experiment_swaps(request: Request):
    ab_router = getattr(request.app.state, "ab_router", None)
    if ab_router is None:
        return {"swaps": []}
    return {"swaps": await ab_router.list_swaps(redis=getattr(request.app.state, "redis", None))}


@router.get("/v1/experiments/stats")
async def experiment_stats(request: Request):
    ab_router = getattr(request.app.state, "ab_router", None)
    if ab_router is None:
        return {"experiments": "disabled"}
    return ab_router.get_stats()


# --- RAG Endpoints ---

def _embedding_inputs(value, param: str) -> list[str]:
    """`value` as a list of texts within the embedding limits, or the 400 that says what is wrong."""
    texts = [value] if isinstance(value, str) else value
    if not isinstance(texts, list) or not texts or not all(isinstance(t, str) and t for t in texts):
        raise GatewayError(400, f"{param} must be a non-empty string or a list of non-empty strings",
                           code="invalid_value", param=param)
    if len(texts) > settings.embedding_max_inputs:
        raise GatewayError(400, f"{param} has {len(texts)} items; at most {settings.embedding_max_inputs} "
                                "are taken per request", code="invalid_value", param=param)
    too_long = next((i for i, t in enumerate(texts) if len(t.encode()) > settings.embedding_max_input_bytes), None)
    if too_long is not None:
        where = param if isinstance(value, str) else f"{param}[{too_long}]"
        raise GatewayError(400, f"{where} is longer than {settings.embedding_max_input_bytes} bytes",
                           code="invalid_value", param=where)
    return texts


async def _metered_embedding(request: Request, principal: Principal, model: str, texts: list[str], *,
                             purpose: str, embed):
    """Run `embed()` (an embedding call on the gateway's own key) metered like a chat call.

    The token quota and the USD budget are held before the call, at an upper
    bound of the texts, and settled to what it billed; the call gets a
    usage_log row. `embed()` returns (result, billed tokens or None); None
    charges the bound. Raises the 429/402 before anything is spent.
    """
    tokens_bound = sum(math.ceil(len(t.encode()) / settings.budget_bytes_per_token) for t in texts)
    quota = await _reserve_quota(request, principal, tokens_bound)
    try:
        hold = await open_spend_hold(
            getattr(request.app.state, "budget_ledger", None),
            tenant_id=principal.tenant_id, key_id=principal.key_id, tenant_limits=_tenant_caps(principal),
            key_limits=principal.key_limits, model=model, bound_usd=embedding_cost(model, tokens_bound).usd)
        async with hold:
            result, billed_tokens = await embed()
            usage = InferRouteUsage(input_tokens=billed_tokens if billed_tokens is not None else tokens_bound,
                                    output_tokens=0)
            cost = embedding_cost(model, usage.input_tokens)
            await hold.settle(cost.usd)
    except BaseException as e:
        await quota.release()
        if isinstance(e, Exception):
            raise from_routing_failure(e) from None
        raise
    await quota.settle(usage)
    await _log_usage(
        principal.tenant_id, "openai", model, usage.input_tokens, 0, routing_decision=purpose,
        trace_id=getattr(request.state, "trace_id", ""), cost_usd=cost.usd,
        request_id=getattr(request.state, "request_id", None), key_id=principal.key_id, requested_model=model,
    )
    return result


async def _json_body(request: Request) -> dict:
    try:
        body = await request.json()
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise GatewayError(400, "The request body is not valid JSON", code="invalid_json") from None
    if not isinstance(body, dict):
        raise GatewayError(400, "The request body must be a JSON object", code="invalid_json")
    return body


@router.post("/v1/embeddings")
async def create_embeddings(request: Request):
    principal = require_tenant(request)
    body = await _json_body(request)
    texts = _embedding_inputs(body.get("input"), "input")

    rag_embedding = getattr(request.app.state, "rag_embedding", None)
    if rag_embedding is None:
        raise HTTPException(status_code=503, detail="Embedding service not available")

    embeddings = await _metered_embedding(request, principal, rag_embedding.model, texts, purpose="embeddings",
                                          embed=lambda: rag_embedding.embed_with_usage(texts))
    return {"data": [{"embedding": e, "index": i} for i, e in enumerate(embeddings)], "model": rag_embedding.model}


@router.post("/v1/rag/query")
async def rag_query(request: Request):
    principal = require_tenant(request)
    body = await _json_body(request)
    tenant_id = principal.tenant_id
    namespace = body.get("namespace", "default")
    query = body.get("query")
    top_k = body.get("top_k")

    if not query:
        raise HTTPException(status_code=400, detail="query required")
    texts = _embedding_inputs(query, "query")

    rag_service = getattr(request.app.state, "rag_service", None)
    if rag_service is None:
        raise HTTPException(status_code=503, detail="RAG service not available")

    async def search():
        # The query is embedded inside the service, which does not report
        # the tokens: the bound is charged (the query's bytes at the budget's rate).
        return await rag_service.query(tenant_id, namespace, query, top_k=top_k), None

    results = await _metered_embedding(request, principal, settings.rag_embedding_model, texts,
                                       purpose="rag:query", embed=search)
    return {"results": results, "namespace": namespace, "count": len(results)}


@router.post("/v1/rag/upsert")
async def rag_upsert(request: Request):
    principal = require_tenant(request)
    body = await _json_body(request)
    tenant_id = principal.tenant_id
    namespace = body.get("namespace", "default")
    documents = body.get("documents", [])

    if not documents:
        raise HTTPException(status_code=400, detail="documents required")
    if not isinstance(documents, list) or not all(isinstance(d, dict) and "id" in d for d in documents):
        raise GatewayError(400, "documents must be a list of objects with an id and a content",
                           code="invalid_value", param="documents")
    texts = _embedding_inputs([d.get("content") for d in documents], "documents.content")

    rag_service = getattr(request.app.state, "rag_service", None)
    if rag_service is None:
        raise HTTPException(status_code=503, detail="RAG service not available")

    rag_embedding = getattr(request.app.state, "rag_embedding", None)
    embeddings = None
    if rag_embedding:
        embeddings = await _metered_embedding(request, principal, rag_embedding.model, texts,
                                              purpose="rag:upsert", embed=lambda: rag_embedding.embed_with_usage(texts))

    count = await rag_service.upsert(tenant_id, namespace, documents, embeddings)
    return {"status": "upserted", "count": count, "namespace": namespace}


# --- MCP Endpoints ---

@router.post("/v1/mcp/tools/{tool_name}/invoke", dependencies=[Depends(require_tenant)])
async def mcp_invoke(tool_name: str, request: Request):
    body = await request.json()
    payload = body.get("payload", body)

    mcp_gateway = getattr(request.app.state, "mcp_gateway", None)
    if mcp_gateway is None:
        raise HTTPException(status_code=503, detail="MCP gateway not available")

    from app.mcp.gateway import MCPToolError
    try:
        result = await mcp_gateway.invoke(tool_name, payload)
        return {"status": "ok", "tool": tool_name, "result": result}
    except MCPToolError as e:
        raise HTTPException(status_code=422, detail=f"Tool error: {e}")
    except RuntimeError as e:
        # The detail names replicas and their errors (endpoints, internal
        # hosts): the operator's log has it, the tenant gets a generic reply.
        logger.warning("MCP tool %r failed for tenant %s: %s", tool_name, getattr(request.state, "tenant_id", None), e)
        raise HTTPException(status_code=502, detail=f"The tool {tool_name!r} is unavailable: no replica of it "
                                                    "answered") from None


@router.post("/v1/mcp/servers/register", dependencies=[Depends(require_admin)])
async def mcp_register_server(request: Request):
    """Register an MCP server: tools/list discovers its tools, and the server
    becomes a replica of each one. Admin only: the gateway connects to the
    endpoint it is given, so an open version is a server-side request forgery."""
    body = await request.json()
    replica_id, endpoint = body.get("replica_id"), body.get("endpoint")
    if not replica_id or not endpoint:
        raise HTTPException(status_code=400, detail="replica_id and endpoint required")
    mcp_gateway = getattr(request.app.state, "mcp_gateway", None)
    if mcp_gateway is None:
        raise HTTPException(status_code=503, detail="MCP gateway not available")
    try:
        tools = await mcp_gateway.discover(endpoint, replica_id)
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"tools/list failed on {endpoint}: {e}")
    return {"status": "registered", "replica": replica_id, "tools": tools}


@router.post("/v1/mcp/tools/{tool_name}/register", dependencies=[Depends(require_admin)])
async def mcp_register(tool_name: str, request: Request):
    body = await request.json()
    replica_id = body.get("replica_id")
    endpoint = body.get("endpoint")

    if not replica_id or not endpoint:
        raise HTTPException(status_code=400, detail="replica_id and endpoint required")

    mcp_registry = getattr(request.app.state, "mcp_registry", None)
    if mcp_registry is None:
        raise HTTPException(status_code=503, detail="MCP registry not available")

    mcp_registry.register(tool_name, replica_id, endpoint)
    return {"status": "registered", "tool": tool_name, "replica": replica_id}


@router.get("/v1/mcp/tools")
async def mcp_list_tools(request: Request):
    """The tools tenants may invoke. Only the operator sees where each replica lives: an endpoint
    can name an internal host and carry its credentials."""
    mcp_registry = getattr(request.app.state, "mcp_registry", None)
    if mcp_registry is None:
        return {"tools": []}
    replicas = mcp_registry.get_status()
    principal = getattr(request.state, "principal", None)
    if not (principal and principal.is_admin):
        replicas = [{k: v for k, v in replica.items() if k != "endpoint"} for replica in replicas]
    return {"tools": mcp_registry.list_tools(), "replicas": replicas}


# --- Enhanced Health ---

def _sees_health_details(request: Request) -> bool:
    """The operator (the admin token), or open mode's local callers: the details name internal endpoints."""
    authenticator = get_authenticator(request.app)
    if authenticator.mode == "open" and open_mode_refusal(request) is None:
        return True
    return authenticator.is_operator(request.headers.get("authorization"), address=client_address(request))


@router.get("/v1/health")
async def health(request: Request):
    """Liveness for anyone; providers, MCP replicas and the migration state for the operator."""
    routing_service = request.app.state.routing_service
    if routing_service is None:
        return {"status": "starting", "service": "inferroute"}
    if not _sees_health_details(request):
        return {"status": "ok", "service": "inferroute"}

    providers = routing_service.get_provider_status()

    cache_status = "disabled"
    if hasattr(request.app.state, "cache_pipeline") and request.app.state.cache_pipeline:
        cache_status = "enabled"

    mcp_status = []
    mcp_registry = getattr(request.app.state, "mcp_registry", None)
    if mcp_registry:
        mcp_status = mcp_registry.get_status()

    return {
        "status": "ok",
        "service": "inferroute",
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
    body = await request.json()
    if not isinstance(body, dict) or not body.get("config_id"):
        raise HTTPException(status_code=400, detail="A JSON object with a config_id is required")
    tenant_id = admin_named_tenant_id(body.get("tenant"), body.get("tenant_id"))

    from app.routing.config_registry import RoutingConfig, RoutingTarget

    config = RoutingConfig(
        config_id=body["config_id"],
        tenant_id=tenant_id,
        name=body.get("name", ""),
        targets=[RoutingTarget(**t) for t in body.get("targets", [])],
        fallback_targets=[RoutingTarget(**t) for t in body.get("fallback_targets", [])],
        latency_budget_ms=body.get("latency_budget_ms"),
        cost_ceiling=body.get("cost_ceiling"),
        retry_attempts=body.get("retry_attempts", 3),
    )

    success = await config_registry.create(config)
    if not success:
        raise HTTPException(status_code=500, detail="Failed to save config")

    return {"status": "created", "config_id": config.config_id, "tenant_id": tenant_id}


@router.get("/v1/routing/configs/{config_id}")
async def get_routing_config(config_id: str, request: Request):
    """Get a specific routing config."""
    config_registry = _config_registry(request)
    tenant_id = _config_reader_tenant_id(request)
    config = await config_registry.get(tenant_id, config_id)
    if config is None:
        raise HTTPException(status_code=404, detail="Config not found")
    return config.to_json()


@router.delete("/v1/routing/configs/{config_id}", dependencies=[Depends(require_admin)])
async def delete_routing_config(config_id: str, request: Request):
    """Delete a tenant's routing config. Admin only: ?tenant=<name> (or ?tenant_id=<id>) names the tenant."""
    config_registry = _config_registry(request)
    params = request.query_params
    tenant_id = admin_named_tenant_id(params.get("tenant"), params.get("tenant_id"))
    success = await config_registry.delete(tenant_id, config_id)
    if not success:
        raise HTTPException(status_code=404, detail="Config not found")
    return {"status": "deleted", "config_id": config_id}
