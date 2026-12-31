"""Who pays for the provider calls one request makes, wherever in the gateway they are made.

A chat request's calls are made far from its route: the failover chain
calls each provider (app/resilience/failover.py), the classifier picks a
tier for "auto", the semantic cache embeds the prompt, shadow traffic copies
the call. The route sets a BillingContext for the request (a ContextVar, so
a call reaches only the request whose task made it, and a task the request
starts, such as a shadow call, carries it along) and each of those places
reads it:

- journaled() wraps each provider attempt: before the call, an attempt line
  goes to the write-ahead journal (app/gateway/attempt_journal.py) with the
  row id that attempt's usage row will carry; the route takes that row id
  for the row it writes (row_id_for_reply, row_id_for_failure).
- report_gateway_reply() and report_gateway_embedding(): a paid call the
  gateway made for its own purposes (the classifier, the semantic cache's
  embeddings, shadow traffic), priced, counted in Prometheus, and handed to
  the route to write as a `gateway_internal` usage row attributed to the
  request's tenant (MON-08).
"""
import asyncio
import logging
import math
import uuid
from collections.abc import Awaitable, Callable
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterator

from app.gateway.attempt_journal import AttemptJournal
from app.gateway.group_commit import on_disk
from app.gateway.models import InferRouteUsage
from app.observability.metrics import gateway_cost_unknown_total, gateway_cost_usd_total
from app.routing.pricing import CallCost, PricedPart, embedding_cost, embedding_unit_prices, priced_parts, total_cost

logger = logging.getLogger("inferroute")

GATEWAY_INTERNAL = "gateway_internal"


@dataclass
class Attempt:
    """One provider call of the request, from its attempt line to its usage row."""

    row_id: str
    provider_id: str
    model: str | None
    bound_usd: float | None = None  # the most it can cost (None: unpriced)
    answered: bool = False
    error: BaseException | None = None  # a billable failure: its row comes from the request's accounting
    billed: bool = False  # a row id was handed out for it


@dataclass(frozen=True)
class GatewayCall:
    """A paid call the gateway made for itself: `kind` is classifier, semantic_cache or shadow."""

    kind: str
    provider: str
    model: str
    usage: InferRouteUsage
    cost: CallCost
    parts: list[PricedPart]


@dataclass
class BillingContext:
    tenant_id: str
    key_id: str | None
    request_id: str | None
    trace_id: str
    requested_model: str | None
    metadata: dict[str, str]
    journal: AttemptJournal | None = None
    # The most one attempt at `provider` serving `model` can cost (None: unpriced): what a crash bills.
    bound_for: Callable[[Any, Any, str | None], float | None] | None = None
    # Writes a GatewayCall's usage row (and charges it, when the gateway's own calls count against caps).
    record_internal: Callable[[GatewayCall], Awaitable[None]] | None = None
    # What the hold for the request's model calls has reserved by now (None: no cap applies).
    held_usd: Callable[[], float | None] = lambda: None
    attempts: list[Attempt] = field(default_factory=list)

    async def begin(self, provider_id: str, model: str | None, bound_usd: float | None,
                    held_usd: float | None = None) -> Attempt:
        """A provider call about to start: its attempt line is on disk when this returns, if the disk allows.

        held_usd: what the budget hold that pays for it has reserved (None:
        no cap applies). A crash during the call charges the ledger all of
        it, when the hold expires, so the row for it says so.
        """
        attempt = Attempt(str(uuid.uuid4()), provider_id, model, bound_usd)
        self.attempts.append(attempt)
        if self.journal is not None:
            try:
                await on_disk(self.journal.begin_soon({
                    "row_id": attempt.row_id, "tenant_id": self.tenant_id, "key_id": self.key_id,
                    "request_id": self.request_id, "trace_id": self.trace_id,
                    "requested_model": self.requested_model, "metadata": self.metadata,
                    "provider": provider_id, "model": model, "bound_usd": bound_usd,
                    "held_usd": held_usd,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                }))
            except asyncio.CancelledError:
                self.end(attempt)  # cancelled while it waited for the disk: the call is never made
                raise
            except OSError as e:
                # The call still goes ahead: a full disk must not stop traffic.
                # Only a crash during this call would now leave no row.
                logger.error("Could not write the attempt line for request %s (a crash during this call "
                             "would leave no usage row): %s", self.request_id, e)
        return attempt

    def end(self, attempt: Attempt) -> None:
        """The attempt billed nothing (refused, or never sent): nothing to bill after a crash either."""
        attempt.billed = True
        if self.journal is not None:
            self.journal.end(attempt.row_id)

    def row_id_for_reply(self) -> str | None:
        """The row id for the reply's usage row: the attempt that answered (None: no call was made, a cache hit)."""
        for attempt in reversed(self.attempts):
            if attempt.answered and not attempt.billed:
                attempt.billed = True
                return attempt.row_id
        return None

    def failed_attempt(self, error: BaseException, provider_id: str) -> Attempt | None:
        """The billable attempt the caller got `error` from (unusable, unanswered, cancelled), not booked yet."""
        candidates = [a for a in self.attempts if not a.billed and not a.answered]
        return next((a for a in candidates if a.error is error), None) or next(
            (a for a in reversed(candidates) if a.provider_id == provider_id), None)

    def row_id_for_failure(self, error: BaseException, provider_id: str) -> str | None:
        """The row id for failed_attempt(), which is booked now.

        A reply that arrived and was lost before it was served (a cancel in
        the cache write) is no failed attempt: its row is the reply's. With
        an id of its own the attempt's line stayed open, and the next start
        billed the call a second time, at its bound.
        """
        match = self.failed_attempt(error, provider_id)
        if match is None:
            return self.row_id_for_reply() if getattr(error, "billed", None) is not None else None
        match.billed = True
        return match.row_id

    def end_unbilled_failures(self) -> None:
        """After the request's billable attempts are booked: an attempt that failed with no row billed nothing.

        Such as one cancelled while it waited for a pooled connection: it
        never reached the provider.
        """
        for attempt in self.attempts:
            if not attempt.billed and not attempt.answered:
                self.end(attempt)


_current: ContextVar[BillingContext | None] = ContextVar("inferroute_billing_context", default=None)


def current_billing() -> BillingContext | None:
    return _current.get()


@contextmanager
def billing_scope(context: BillingContext) -> Iterator[BillingContext]:
    """`context` for the calls made inside the block (and by the tasks they start)."""
    token = _current.set(context)
    try:
        yield context
    finally:
        _current.reset(token)


def set_billing(context: BillingContext) -> None:
    """`context` for the rest of this task: a streamed reply's calls outlive the route that set it."""
    _current.set(context)


def journaled(action: Callable[[Any], Awaitable[Any]], *, model_for: Callable[[Any], str | None],
              request: Any) -> Callable[[Any], Awaitable[Any]]:
    """`action` (one provider attempt), with its attempt line written before it runs. Outside a request, as it is."""

    async def attempt(provider) -> Any:
        context = _current.get()
        if context is None:
            return await action(provider)
        model = model_for(provider)
        bound = _bound(context, request, provider, model)
        started = await context.begin(provider.provider_id, model, bound, context.held_usd())
        try:
            result = await action(provider)
        except Exception as error:
            if getattr(error, "billable", False):
                started.error = error  # the request books it (routes._account_unusable, _account_unanswered)
            else:
                context.end(started)
            raise
        # A cancel (BaseException) leaves it open: the adapter reports a
        # call the provider had (report_cancelled_attempt), the request books
        # it, and end_unbilled_failures() closes one that never went out.
        started.answered = True
        return result

    return attempt


def _bound(context: BillingContext, request: Any, provider: Any, model: str | None) -> float | None:
    if context.bound_for is None:
        return None
    try:
        return context.bound_for(request, provider, model)
    except Exception as e:  # a bound is for a crash's row only: never a reason to fail the call
        logger.warning("Could not bound an attempt at %s for its attempt line: %s", provider.provider_id, e)
        return None


async def report_gateway_reply(kind: str, response: Any, *, web_search: bool = False) -> None:
    """A chat call the gateway made for itself (`kind`: classifier, shadow), priced by the model that answered.

    Never raises: the bookkeeping must not change what the call it follows decides.
    """
    try:
        usage = getattr(response, "usage", None)
        if usage is None:
            return
        parts = priced_parts(response.model or "", usage, None, billed_usage=getattr(response, "billed_usage", None),
                             web_search=web_search)
        await _report(GatewayCall(kind, response.provider or "unknown", response.model or "", usage,
                                  total_cost(parts), parts))
    except Exception:
        logger.exception("Pricing the gateway's own %s call failed", kind)


async def report_gateway_embedding(kind: str, *, provider: str, model: str, text: str,
                                   tokens: int | None, bytes_per_token: float) -> None:
    """An embedding the gateway made for itself. `tokens` None: the provider did not say; the text's bound is billed.

    Never raises, as report_gateway_reply.
    """
    try:
        estimated = tokens is None
        if tokens is None:
            tokens = math.ceil(len(text.encode()) / bytes_per_token)
        usage = InferRouteUsage(input_tokens=tokens, output_tokens=0)
        cost = embedding_cost(model, tokens)
        if estimated and cost.usd is not None:
            cost = CallCost(cost.usd, "estimated")
        part = PricedPart(model, usage, cost.usd, unit_prices=embedding_unit_prices(model))
        await _report(GatewayCall(kind, provider, model, usage, cost, [part]))
    except Exception:
        logger.exception("Pricing the gateway's own %s call failed", kind)


async def _report(call: GatewayCall) -> None:
    if call.cost.usd is None:
        gateway_cost_unknown_total.labels(purpose=call.kind).inc()
    else:
        gateway_cost_usd_total.labels(purpose=call.kind).inc(call.cost.usd)
    context = _current.get()
    if context is None or context.record_internal is None:
        return  # no request to attribute it to (a health probe, a test): counted above
    try:
        await context.record_internal(call)
    except Exception:  # the gateway's own bookkeeping must never fail the tenant's request
        logger.exception("Recording the gateway's own %s call failed", call.kind)
