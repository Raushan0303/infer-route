import logging
from collections.abc import AsyncGenerator, Awaitable, Callable
from dataclasses import dataclass

import anyio

from app.adapters.errors import FailureKind, ProviderError, ProviderUnreachable
from app.adapters.stream_events import StreamEvent, StreamStart
from app.gateway.billing_context import journaled
from app.gateway.models import InferRouteRequest, InferRouteResponse
from app.routing.provider_registry import ProviderRegistry
from app.routing.config_registry import ConfigRegistry, RoutingConfig
from app.routing.dynamic_router import DynamicRouter
from app.routing.model_catalog import capabilities_of
from app.observability.attempts import observed
from app.observability.metrics import provider_in_flight, upstream_share_refused_total
from app.resilience.breakers import BreakerBoard
from app.resilience.circuit_breaker import CircuitBreaker
from app.resilience.retry_budget import RetryBudget
from app.resilience.failover import FailoverChain, NoProviderAvailable
from app.resilience.upstream_share import WEIGHT_HEADER, Place, UpstreamShare, parse_upstream_limits
from app.routing.model_pinning import (
    ModelNotServed,
    ModelTarget,
    UnsupportedInput,
    image_capable,
    parse_model,
    serving_providers,
)
from app.routing.strategies import IntelligenceAware, ProviderHealth
from app.core.config import settings

logger = logging.getLogger("inferroute")


@dataclass
class RoutePlan:
    providers: list[ProviderHealth]
    request: InferRouteRequest
    # A pinned model: every provider in the plan serves exactly that model.
    # Otherwise the gateway chose each provider's model (see FailoverChain).
    pinned: bool = False

    def model_for(self, provider: ProviderHealth) -> str:
        """The model a call to `provider` asks for: the pinned one, else the provider's default."""
        return self.request.model if self.pinned else provider.default_model

    def model_at(self, provider: ProviderHealth) -> str | None:
        """The model an attempt at `provider` runs on, None for its default (whose breaker is the provider's own)."""
        if not self.pinned or self.request.model == provider.default_model:
            return None
        return self.request.model


# Set by the route (app/gateway/routes.py _routing_headers): whose call it is.
TENANT_HEADER = "x-tenant-id"


@dataclass(frozen=True)
class _Need:
    capability: str  # a Capabilities field
    param: str  # the request field that needs it
    what: str  # for the error message


def _needed_capabilities(request: InferRouteRequest) -> list[_Need]:
    """What the request needs a model to do, beyond plain text."""
    if not isinstance(request, InferRouteRequest):
        return []
    needs = []
    if request.tools or request.has_tool_turns:
        needs.append(_Need("tools", "tools", "tool calls"))
    if request.response_format is not None and request.response_format.type == "json_schema":
        needs.append(_Need("json_schema", "response_format", "a JSON schema response_format"))
    return needs


def _charges_breaker(error: BaseException | None) -> bool:
    """A stream that failed mid-way counts against its provider as a failed call would.

    A client going away (cancellation, GeneratorExit) is nobody's failure,
    and neither is a reply that arrived but must not be used (it broke a
    strict schema, or withdrew text already sent): the provider is up, as
    FailoverChain treats it for a plain call.
    """
    if not isinstance(error, Exception):
        return False
    if not isinstance(error, ProviderError):
        return True
    return error.kind == FailureKind.PROVIDER and not error.provider_answered


def _never_sent(error: BaseException) -> bool:
    """The attempt failed before the provider got the request: kept back, untranslatable, or no connection made."""
    return isinstance(error, ProviderUnreachable) or (
        isinstance(error, ProviderError) and error.kind in (FailureKind.HELD_BACK, FailureKind.UNSUPPORTED))


class OpenedStream:
    """A provider stream that has started: its StreamStart is in hand, the rest still to read.

    Whoever reads it calls aclose() once at the end, finished or not: that
    closes the provider's stream if it is still open and does the bookkeeping
    open_stream() began (the in-flight count, and the breaker on a failure).
    """

    def __init__(self, provider_id: str, start: StreamStart, events: AsyncGenerator[StreamEvent, None],
                 on_close: Callable[[BaseException | None], Awaitable[None]]):
        self.provider_id = provider_id
        self.start = start
        self._events = events
        self._on_close = on_close
        self._closed = False

    def __aiter__(self) -> "OpenedStream":
        return self

    async def __anext__(self) -> StreamEvent:
        return await self._events.__anext__()

    async def aclose(self, error: BaseException | None = None) -> None:
        """Idempotent, and shielded: it runs to the end even while the request is being cancelled."""
        if self._closed:
            return
        self._closed = True
        with anyio.CancelScope(shield=True):
            try:
                await self._events.aclose()
            except Exception as e:  # the stream is being abandoned; how its close went changes nothing
                logger.debug("Closing the %s stream failed: %s", self.provider_id, e)
            await self._on_close(error)


class RoutingService:

    def __init__(self, registry: ProviderRegistry, config_registry: ConfigRegistry = None):
        self._registry = registry
        self._config_registry = config_registry
        self._dynamic_router = DynamicRouter(registry)
        self._circuit_breakers: dict[str, CircuitBreaker] = {}  # per provider: its default model's
        self._breakers = BreakerBoard(self._circuit_breakers)
        self._retry_budget = RetryBudget(max_concurrent=settings.retry_budget_max_concurrent)
        self._failover_chain = FailoverChain(self._breakers, self._retry_budget)
        self._upstream_shares = {provider_id: UpstreamShare(limit) for provider_id, limit
                                 in parse_upstream_limits(settings.upstream_requests_per_minute).items()}

    def register_circuit_breaker(self, provider_id: str, breaker: CircuitBreaker):
        self._circuit_breakers[provider_id] = breaker

    async def route(self, request: InferRouteRequest, extra_headers: dict = None,
                    preferred_provider: str = None) -> InferRouteResponse:
        plan = await self.plan(request, extra_headers, preferred_provider)
        return await self._execute_with_failover(plan, extra_headers)

    async def plan(self, request: InferRouteRequest, extra_headers: dict = None,
                   preferred_provider: str = None) -> RoutePlan:
        """The providers to try, in order, and the request as they should see it.

        Raises ModelNotServed (no provider serves a pinned model),
        UnsupportedInput (none of them can take the input) or
        NoProviderAvailable (they exist but none is healthy).
        """
        target = parse_model(request.model, self._registry.get_all())
        if target.is_pinned:
            return await self._pinned_plan(target, request, extra_headers)
        return await self._auto_plan(request, extra_headers, preferred_provider)

    async def _pinned_plan(self, target: ModelTarget, request: InferRouteRequest,
                           extra_headers: dict | None) -> RoutePlan:
        # Only providers serving this exact model are candidates, so failover
        # can never swap in a different model. Tiers and A/B do not apply.
        candidates = serving_providers(target, self._registry.get_all())
        if not candidates:
            named = f"{target.provider_id}/{target.model}" if target.provider_id else target.model
            raise ModelNotServed(named)
        candidates = self._able_to_read(candidates, request)
        healthy_ids = {p.provider_id for p in self._registry.get_healthy()}
        healthy = [p for p in candidates if p.provider_id in healthy_ids]
        if not healthy:
            raise NoProviderAvailable(f"No healthy provider serves {target.model!r}")
        ordered = await self._config_order(healthy, extra_headers)
        if ordered is healthy:  # no tenant config: spread load over the best-matching providers
            ordered = await self._balance(healthy, target, request)
        if request.model != target.model:
            request = request.model_copy(update={"model": target.model})
        return RoutePlan(providers=ordered, request=request, pinned=True)

    async def _auto_plan(self, request: InferRouteRequest, extra_headers: dict | None,
                         preferred_provider: str | None) -> RoutePlan:
        # Mode 1: Config-based routing (Portkey-style, dynamic scoring)
        config_ordered = await self._config_providers(extra_headers)
        if config_ordered:
            capable = self._able_to_answer(self._able_to_read(config_ordered, request), request)
            return RoutePlan(providers=capable, request=request)

        # Mode 2: Strategy-based routing (heuristic/auto)
        healthy = self._registry.get_healthy()
        if not healthy:
            raise NoProviderAvailable("No healthy providers available")
        capable = self._able_to_answer(self._able_to_read(healthy, request), request)

        # A/B experiments pin the request to the variant's provider when it
        # is healthy; otherwise the strategy decides. Failover still applies.
        selected = next((p for p in capable if p.provider_id == preferred_provider), None)
        if selected is None:
            # The strategy chooses among the capable providers only: its pick
            # among all of them (a cheap model that cannot take the tools,
            # say) would leave capable[0], whatever its tier.
            selected = await self._registry.strategy_instance.select(capable, request=request)
        if selected is None or selected not in capable:
            selected = capable[0]

        ordered = [selected] + [p for p in capable if p.provider_id != selected.provider_id]
        return RoutePlan(providers=ordered, request=request)

    async def _config_providers(self, extra_headers: dict | None) -> list[ProviderHealth]:
        tenant_id = (extra_headers or {}).get("x-tenant-id", "default")
        config_id = (extra_headers or {}).get("x-config-id")
        if not (config_id and self._config_registry):
            return []
        config = await self._config_registry.get(tenant_id, config_id)
        if not config:
            return []
        ordered = self._dynamic_router.select(config, circuit_breakers=self._circuit_breakers)
        if ordered:
            logger.debug("Config-based routing: tenant=%s config=%s → %s (scored %d providers)",
                         tenant_id, config_id, ordered[0].provider_id, len(ordered))
        else:
            logger.warning("Config %s matched no providers, falling back to strategy", config_id)
        return ordered

    async def _config_order(self, providers: list[ProviderHealth], extra_headers: dict | None) -> list[ProviderHealth]:
        """A tenant's routing config may reorder the serving providers, never add others."""
        config_ordered = await self._config_providers(extra_headers)
        if not config_ordered:
            return providers
        ids = [p.provider_id for p in providers]
        preferred = [p for p in config_ordered if p.provider_id in ids]
        return preferred + [p for p in providers if p not in preferred]

    async def _balance(self, providers: list[ProviderHealth], target: ModelTarget,
                       request: InferRouteRequest) -> list[ProviderHealth]:
        """Load-balance among the providers whose default is the pinned model (else all).

        The tier-picking strategy (IntelligenceAware) does not apply: its job
        is choosing a model, and a pinned request has already chosen one.
        """
        best = [p for p in providers if p.default_model == target.model] or providers
        strategy = self._registry.strategy_instance
        if len(best) < 2 or isinstance(strategy, IntelligenceAware):
            return providers
        selected = await strategy.select(best, request=request)
        if selected not in best:
            return providers
        return [selected] + [p for p in providers if p is not selected]

    @staticmethod
    def _able_to_read(providers: list[ProviderHealth], request: InferRouteRequest) -> list[ProviderHealth]:
        if not (isinstance(request, InferRouteRequest) and request.has_images):
            return providers
        capable = image_capable(providers)
        if not capable:
            raise UnsupportedInput("image input is not supported by the providers serving this model",
                                   param="messages")
        return capable

    @staticmethod
    def _able_to_answer(providers: list[ProviderHealth], request: InferRouteRequest) -> list[ProviderHealth]:
        """For "auto": the providers whose model can do what the request asks for (tools, a JSON schema).

        The gateway chooses the model here, so it must not choose one that
        would ignore the tools or the schema. A model the catalog does not
        describe (a self-hosted one) is tried only when no provider's model is
        known to do it; a model known not to do it never is.
        """
        needs = _needed_capabilities(request)
        if not needs:
            return providers
        known, maybe = [], []
        for provider in providers:
            capabilities = capabilities_of(provider.default_model)
            can = [getattr(capabilities, need.capability) for need in needs]
            if all(value is True for value in can):
                known.append(provider)
            elif False not in can:
                maybe.append(provider)
        if known or maybe:
            return known or maybe
        raise UnsupportedInput(f"no model the gateway can choose for this request supports {needs[0].what}; "
                               "name a model that does", param=needs[0].param)

    def _enter(self, provider_id: str) -> None:
        self._registry.increment_in_flight(provider_id)
        provider_in_flight.labels(provider=provider_id).inc()

    def _leave(self, provider_id: str) -> None:
        self._registry.decrement_in_flight(provider_id)
        provider_in_flight.labels(provider=provider_id).dec()

    def _take_upstream_share(self, provider_id: str, extra_headers: dict | None) -> Place | None:
        """The attempt's place in the provider account's shared limit (None: the account is not shared out).

        Raises a held-back 429 when the tenant has used its share and none is free.
        """
        share = self._upstream_shares.get(provider_id)
        tenant = (extra_headers or {}).get(TENANT_HEADER)
        if share is None or tenant is None:
            return None
        place = share.take(tenant, float((extra_headers or {}).get(WEIGHT_HEADER) or 1))
        if not isinstance(place, Place):
            upstream_share_refused_total.labels(provider=provider_id).inc()
            raise ProviderError.held_back(
                provider_id, 429, f"this tenant has used its share of the {provider_id} account's rate limit, "
                "and no other tenant's share is free to borrow", code="upstream_share_exhausted",
                retry_after_s=place)
        return place

    def _give_back_if_unsent(self, provider_id: str, place: Place | None, error: BaseException) -> None:
        """An attempt that failed before reaching the provider used none of its account: its place goes back.

        A full connection pool, a request this provider cannot take, a
        connection never made: the account was sent nothing. Kept, such
        attempts used up the tenant's share, so after a minute of pool
        pressure (each 503 retried twice by the client) it was refused for
        up to a minute though the account had room.
        """
        if place is not None and _never_sent(error):
            self._upstream_shares[provider_id].give_back(place)

    def _execute(self, plan: RoutePlan, action, extra_headers: dict | None):
        # observed() records each attempt (span, counters, the access line's
        # provider) under the model it asks for; model_at picks the breaker.
        # journaled() writes its attempt line first, so a crash during the
        # call still leaves a usage row (app/gateway/billing_context.py).
        attempt = journaled(observed(action, model_for=plan.model_for), model_for=plan.model_for,
                            request=plan.request)
        return self._failover_chain.execute(plan.providers, attempt,
                                            caller_errors_fail_over=not plan.pinned,
                                            model_for=plan.model_at,
                                            tenant=(extra_headers or {}).get(TENANT_HEADER))

    async def _execute_with_failover(self, plan: RoutePlan, extra_headers):
        """Execute request with failover chain across ordered providers."""
        async def action(provider):
            place = self._take_upstream_share(provider.provider_id, extra_headers)
            self._enter(provider.provider_id)
            try:
                response = await provider.adapter.complete(plan.request, extra_headers=extra_headers)
                self._registry.update_latency(provider.provider_id, response.latency_ms)
                return response
            except Exception as error:
                self._give_back_if_unsent(provider.provider_id, place, error)
                raise
            finally:
                self._leave(provider.provider_id)

        return await self._execute(plan, action, extra_headers)

    async def open_stream(self, request: InferRouteRequest, extra_headers: dict = None) -> OpenedStream:
        """Start the reply on the first provider in the plan that can start it.

        Failover works as for route() until a provider's stream has started
        (its StreamStart arrived). After that the client is reading the reply,
        and what it has read cannot be taken back, so a later failure ends the
        stream instead. Raises what route() raises.
        """
        plan = await self.plan(request, extra_headers)

        async def start(provider: ProviderHealth) -> OpenedStream:
            return await self._start_stream(provider, plan, extra_headers)

        return await self._execute(plan, start, extra_headers)

    async def _start_stream(self, provider: ProviderHealth, plan: RoutePlan,
                            extra_headers: dict | None) -> OpenedStream:
        provider_id = provider.provider_id
        request = plan.request
        place = self._take_upstream_share(provider_id, extra_headers)
        self._enter(provider_id)
        events = provider.adapter.stream(request, extra_headers=extra_headers)
        try:
            first = await anext(events, None)
            if not isinstance(first, StreamStart):
                raise ProviderError.unavailable(provider_id, "the stream ended before the reply started")
        except BaseException as error:
            with anyio.CancelScope(shield=True):
                await events.aclose()
            self._leave(provider_id)
            self._give_back_if_unsent(provider_id, place, error)
            raise
        model = plan.model_at(provider)
        tenant = (extra_headers or {}).get(TENANT_HEADER)

        async def on_close(error: BaseException | None) -> None:
            # No update_latency here: a stream's duration is the reply's
            # length, not the provider's speed, and would skew latency routing.
            self._leave(provider_id)
            if error is not None and _charges_breaker(error):
                await self._breakers.gate(provider_id, model, tenant).failed(error)

        return OpenedStream(provider_id, first, events, on_close)

    def get_provider_status(self) -> list[dict]:
        statuses = self._registry.get_provider_status()
        for s in statuses:
            breaker = self._circuit_breakers.get(s["provider_id"])
            if breaker:
                s["circuit_breaker"] = breaker.state.name
            else:
                s["circuit_breaker"] = "CLOSED"
        return statuses

    async def close(self):
        await self._registry.close()
