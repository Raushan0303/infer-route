"""One request's claim on its tenant's budget: reserved before the call, settled after it.

    hold = await open_hold(...)          # 402 / 503 / 400 happen here, before any provider call
    async with hold:
        response = await serve()
        await hold.settle(cost_usd)      # the true cost; the rest of the reservation is given back
    # Leaving the block without settling (an error, a cancellation, a timeout)
    # releases the whole reservation.

The release runs shielded from cancellation: a request cancelled mid-call
(the client went away, a server timeout) still gives its reservation back
before it unwinds, instead of leaving it to expire.
"""
import logging
from dataclasses import dataclass
from datetime import datetime, timezone

import anyio

from app.budget.estimate import CallBound, UnpricedModel, attempt_bound_usd, call_bound
from app.budget.ledger import BudgetLedger, BudgetScope, BudgetStoreUnavailable, Reservation, budget_scopes, scopes_at
from app.gateway.models import InferRouteRequest
from app.observability.metrics import budget_settle_failures_total, limit_checks_without_store_total
from app.routing.strategies import ProviderHealth

logger = logging.getLogger("inferroute")


@dataclass(frozen=True)
class BoundSettings:
    bytes_per_token: float
    tokens_per_image: int
    assumed_output_tokens: int


class BudgetHold:

    def __init__(self, ledger: BudgetLedger | None, scopes: list[BudgetScope],
                 reservation: Reservation | None, tenant_id: str, bound: CallBound | None = None, *,
                 providers: list[ProviderHealth] | None = None, bound_settings: BoundSettings | None = None,
                 request: InferRouteRequest | None = None):
        self._ledger = ledger
        self._scopes = scopes
        self.reservation = reservation
        self.bound = bound
        self._tenant_id = tenant_id
        self._providers = providers or []
        self._bound_settings = bound_settings
        self._request = request  # what `bound` was worked out for: what goes to the provider
        self._top_ups: list[Reservation] = []  # cover() held these on top of `reservation`
        self._done = False

    @classmethod
    def inactive(cls) -> "BudgetHold":
        """No budget applies (budgets off, or the admin): settling does nothing."""
        return cls(None, [], None, "")

    @property
    def capped(self) -> bool:
        return self.reservation is not None

    @property
    def reserved_usd(self) -> float:
        """Everything this hold has reserved: the first bound and any top-ups."""
        held = ([self.reservation] if self.reservation else []) + self._top_ups
        return sum(r.amount_usd for r in held)

    async def cover(self, request: InferRouteRequest) -> None:
        """Hold more when the gateway made the request bigger (retrieved context) than what was reserved.

        Raises BudgetExceeded when the difference does not fit: the call must
        not go ahead. An uncapped tenant needs no cover.
        """
        if self.reservation is None or self._ledger is None or self._done or self._bound_settings is None:
            return
        settings = self._bound_settings
        bound = call_bound(request, self._providers, bytes_per_token=settings.bytes_per_token,
                           tokens_per_image=settings.tokens_per_image,
                           assumed_output_tokens=settings.assumed_output_tokens)
        missing = 0.0 if bound is None else bound.usd - self.reserved_usd
        if missing <= 0:
            return
        self._top_ups.append(await self._ledger.reserve(self._scopes, missing))
        self.bound = bound
        self._request = request

    async def settle(self, actual_usd: float | None) -> None:
        """Charge the true cost and give back the rest. Never raises: the reply is already paid for."""
        if self._done:
            return
        self._done = True
        if actual_usd is None:
            if self.reservation is None:
                return  # uncapped and unpriced: nothing honest to add
            # The cap must still hold, so an unknown cost is charged as the bound.
            logger.warning("Unknown cost for tenant %s: charging its budget the reserved $%.6f",
                           self._tenant_id, self.reserved_usd)
            actual_usd = self.reserved_usd
        await self._settle(actual_usd)

    async def settle_unanswered(self, provider_id: str, model: str) -> None:
        """Settle a call whose last attempt reached `provider_id` and got no answer (a read timeout).

        The provider may have run it and billed it, and never said what for,
        so the cost is unknown, never zero. A capped tenant is charged that
        attempt's bound (its own candidate's, at most the reservation), or the
        whole reservation when the attempt cannot be priced. An uncapped one
        has nothing honest to add: its usage row records the attempt.
        """
        await self.settle(None if self.reservation is None else self._attempt_usd(provider_id, model))

    def _attempt_usd(self, provider_id: str, model: str) -> float | None:
        provider = next((p for p in self._providers if p.provider_id == provider_id), None)
        if provider is None or self._request is None or self._bound_settings is None:
            return None
        settings = self._bound_settings
        try:
            usd = attempt_bound_usd(self._request, provider, model, bytes_per_token=settings.bytes_per_token,
                                    tokens_per_image=settings.tokens_per_image,
                                    assumed_output_tokens=settings.assumed_output_tokens)
        except UnpricedModel:
            return None
        return min(usd, self.reserved_usd)  # the cap allowed the reservation, and no more

    async def settle_estimate(self, estimate_usd: float | None) -> None:
        """Charge a call whose true cost was never reported (a stream the client left).

        The estimate is a floor (it cannot see thinking tokens or output the
        client never read), so a capped tenant is charged its whole
        reservation, which keeps the cap; an uncapped one, the estimate.
        """
        await self.settle(None if self.capped else estimate_usd)

    async def release(self) -> None:
        if not self._done:
            self._done = True
            await self._settle(0.0)

    async def __aenter__(self) -> "BudgetHold":
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.release()

    async def _settle(self, actual_usd: float) -> None:
        if self._ledger is None or (self.reservation is None and not actual_usd):
            return  # nothing held and nothing spent: no need to touch Redis
        with anyio.CancelScope(shield=True):
            to_give_back = list(self._top_ups)  # the cost is charged once, on the reservation
            # Charged to the day and month the call ends in, as its usage row is dated. Charged where the hold was
            # taken, a call over midnight was counted twice: the reconcile raised the new day to the row (MONEY-R1).
            charged = scopes_at(self._scopes, datetime.now(timezone.utc))
            try:
                await self._ledger.settle(charged, self.reservation, actual_usd)
                while to_give_back:
                    await self._ledger.settle([], to_give_back.pop(0), 0.0)
            except BudgetStoreUnavailable as e:
                budget_settle_failures_total.inc()
                self._log_settle_failure(actual_usd, e)
            finally:
                # What was not reached, given back later: Redis just failed to answer, so it is not asked for each
                # of them now, or this task was cancelled (the shield stops anyio's cancels, not a task's own).
                for top_up in to_give_back:
                    self._ledger.settle_late([], top_up, 0.0)

    def _log_settle_failure(self, actual_usd: float, error: Exception) -> None:
        if self.reservation is not None:
            logger.error(
                "Budget store unavailable while settling for capped tenant %s ($%.6f spent): its "
                "reservation of $%.6f is held until Redis answers and the settle runs then (or is charged "
                "in full when it expires), so the cap holds; usage_log still has the call. (%s)",
                self._tenant_id, actual_usd, self.reserved_usd, error)
        elif actual_usd:
            logger.warning(
                "Budget store unavailable: tenant %s is uncapped, so the call went ahead (failing "
                "open); $%.6f is missing from its budget ledger but is in usage_log. (%s)",
                self._tenant_id, actual_usd, error)


async def open_hold(
    ledger: BudgetLedger | None,
    *,
    tenant_id: str,
    key_id: str | None,
    tenant_limits,
    key_limits,
    request: InferRouteRequest,
    providers: list[ProviderHealth],
    bound_settings: BoundSettings,
    now: datetime | None = None,
) -> BudgetHold:
    """Reserve the request's upper bound in every capped scope.

    Raises UnpricedModel (a capped tenant and a model without a price),
    BudgetExceeded (the bound does not fit) or BudgetStoreUnavailable (capped
    and Redis is down: fail closed). An uncapped tenant never waits on Redis
    here; its spend is only counted when the call settles.
    """
    if ledger is None:
        return BudgetHold.inactive()
    scopes = budget_scopes(
        tenant_id, key_id,
        tenant_monthly_usd=tenant_limits.monthly_usd, tenant_daily_usd=tenant_limits.daily_usd,
        key_monthly_usd=key_limits.monthly_usd, key_daily_usd=key_limits.daily_usd, now=now,
    )
    if not any(scope.capped for scope in scopes):
        return BudgetHold(ledger, scopes, None, tenant_id)
    bound = call_bound(
        request, providers,
        bytes_per_token=bound_settings.bytes_per_token,
        tokens_per_image=bound_settings.tokens_per_image,
        assumed_output_tokens=bound_settings.assumed_output_tokens,
    )
    if bound is None:
        return BudgetHold(ledger, scopes, None, tenant_id)  # nothing serves it: routing answers 404
    if bound.usd <= 0:
        # A free model (self-hosted at a flat $0) cannot spend money, so a
        # tenant at its cap may still use it.
        return BudgetHold(ledger, scopes, None, tenant_id, bound)
    reservation = await _reserve_or_fail_closed(ledger, scopes, bound.usd, tenant_id)
    return BudgetHold(ledger, scopes, reservation, tenant_id, bound, providers=providers,
                      bound_settings=bound_settings, request=request)


async def open_spend_hold(ledger: BudgetLedger | None, *, tenant_id: str, key_id: str | None, tenant_limits,
                          key_limits, model: str, bound_usd: float | None) -> BudgetHold:
    """A hold for spend that is not a chat call (embeddings), whose upper bound the caller worked out.

    `bound_usd` None: `model` has no known price. Raises what open_hold()
    raises: UnpricedModel for a capped tenant and an unpriced model,
    BudgetExceeded, or BudgetStoreUnavailable for a capped tenant while Redis is down.
    """
    if ledger is None:
        return BudgetHold.inactive()
    scopes = budget_scopes(
        tenant_id, key_id,
        tenant_monthly_usd=tenant_limits.monthly_usd, tenant_daily_usd=tenant_limits.daily_usd,
        key_monthly_usd=key_limits.monthly_usd, key_daily_usd=key_limits.daily_usd,
    )
    if not any(scope.capped for scope in scopes):
        return BudgetHold(ledger, scopes, None, tenant_id)
    if bound_usd is None:
        raise UnpricedModel(model, "embeddings")
    if bound_usd <= 0:
        return BudgetHold(ledger, scopes, None, tenant_id)
    reservation = await _reserve_or_fail_closed(ledger, scopes, bound_usd, tenant_id)
    return BudgetHold(ledger, scopes, reservation, tenant_id)


async def _reserve_or_fail_closed(ledger: BudgetLedger, scopes: list[BudgetScope], amount_usd: float,
                                  tenant_id: str) -> Reservation:
    try:
        return await ledger.reserve(scopes, amount_usd)
    except BudgetStoreUnavailable as e:
        limit_checks_without_store_total.labels(limit="budget", outcome="refused").inc()
        logger.error("Budget store unavailable: tenant %s has a USD cap, so the request is refused "
                     "(failing closed, 503). (%s)", tenant_id, e)
        raise
