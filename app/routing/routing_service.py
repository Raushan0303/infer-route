import logging
from collections.abc import AsyncGenerator, Awaitable, Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

import anyio

from app.adapters.errors import FailureKind, ProviderError, ProviderUnreachable
from app.adapters.pool import parse_max_connections
from app.adapters.stream_events import StillWriting, StreamEnd, StreamEvent, StreamStart
from app.budget.estimate import InputBound, measure_input, output_token_bound
from app.gateway.billing_context import journaled
from app.gateway.models import InferRouteRequest, InferRouteResponse, InferRouteUsage
from app.routing.provider_registry import ProviderRegistry, routable
from app.routing.config_registry import (
    ConfigLookupFailed,
    ConfigRegistry,
    RoutingConfig,
    RoutingConfigNotFound,
    RoutingConfigUnusable,
)
from app.routing.dynamic_router import DynamicRouter
from app.routing.model_catalog import capabilities_of
from app.observability.attempts import observed
from app.observability.metrics import provider_in_flight, upstream_share_refused_total
from app.resilience.breakers import TENANT_HEADER, BreakerBoard, Gate, is_one_replicas
from app.resilience.call_progress import tracking_attempt
from app.resilience.circuit_breaker import CircuitBreaker
from app.resilience.retry_budget import RetryBudget
from app.resilience.failover import FailoverChain, NoProviderAvailable
from app.resilience.in_flight import backend_answered, backend_full, enter_backend
from app.resilience.upstream_share import (
    WEIGHT_HEADER,
    AccountPlace,
    AccountShare,
    account_shares,
    warn_of_unshared_accounts,
)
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
    # A tenant routing config chose the models: each entry is a provider asking
    # for its target's model as its default (DynamicRouter.targets), and this
    # holds each such provider's registered default. Empty otherwise.
    registered_defaults: dict[str, str] = field(default_factory=dict)
    # The most calls to send (a config's retry_attempts), None for no limit.
    # FailoverChain counts it: a provider passed over for an open breaker
    # sent nothing and does not use one up.
    max_attempts: int | None = None
    _input: InputBound | None = field(default=None, init=False, repr=False)

    def input_tokens_at(self, provider: ProviderHealth) -> int:
        """The most input tokens the call can come to at `provider`, as the budget hold counts them; measured once.

        Of the request as it goes out, retrieval context included.
        """
        if self._input is None:
            self._input = measure_input(self.request, bytes_per_token=settings.budget_bytes_per_token,
                                        tokens_per_image=settings.budget_tokens_per_image)
        return self._input.for_model(self.model_for(provider))

    def model_for(self, provider: ProviderHealth) -> str:
        """The model a call to `provider` asks for: the pinned one, else the provider's (or config target's) default."""
        return self.request.model if self.pinned else provider.default_model

    def model_at(self, provider: ProviderHealth) -> str | None:
        """The model an attempt at `provider` runs on, None for its default (whose breaker is the provider's own)."""
        model = self.model_for(provider)
        return None if model == self.registered_defaults.get(provider.provider_id, provider.default_model) else model

    def request_for(self, provider: ProviderHealth) -> InferRouteRequest:
        """What an attempt at `provider` sends. A config target names its model: "auto" would get the provider's default."""
        if not self.registered_defaults:
            return self.request
        return self.request.model_copy(update={"model": provider.default_model})


@dataclass(frozen=True)
class RouteInputs:
    """What the route works out once per request, before routing, and routing must not work out again.

    complexity: the classifier's verdict on the prompt as the caller sent it.
    It used to be worked out twice, the second time on the prompt with RAG
    context added, so the tier reported and the tier routed to could disagree,
    and an unclear prompt read Redis twice (RR-5).
    config: the tenant's routing config (X-Config-Id), looked up once, so the
    budget bound and the plan read the same one (RR-6).
    """
    complexity: str | None = None
    config: RoutingConfig | None = None


def _backend_of(provider: ProviderHealth) -> str:
    """What its calls wait for, as the places are shared out: one account's entries hang together."""
    return f"chat:{provider.account}"


def _health_wait() -> float:
    """When a provider whose probe was not answered can be back: its next health check."""
    return float(settings.health_check_interval_s)


def _asked_or_refused(candidates: list[ProviderHealth], what: str) -> list[ProviderHealth]:
    """The ones that may be called (routable()). Raises NoProviderAvailable when none answers its health check."""
    kept = routable(candidates)
    if not kept:
        raise NoProviderAvailable(f"No provider for {what} answers its health check", retry_after_s=_health_wait())
    return kept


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
    FailoverChain treats it for a plain call. Nor is an error that is not a
    ProviderError: the reply was arriving, and the gateway failed on it. Nor
    is the failure of one replica of several.
    """
    return (isinstance(error, ProviderError) and error.kind == FailureKind.PROVIDER
            and not error.provider_answered and not is_one_replicas(error))


@contextmanager
def _own_failures_told_apart(provider_id: str, model: str | None) -> Iterator[None]:
    """An attempt whose request is in doubt, ended by an error of the gateway's own: charged, final, nobody's breaker.

    Adapters report every failure of a provider as a ProviderError. Any
    other error, once the request had gone out and no error status had come
    back, is the gateway failing on a reply the provider has billed. It used
    to count as the provider's failure and to fail over: five strict schemas
    the validator raised on cost ten paid calls, booked none of them, and
    opened the breaker for every tenant (WIRE-R1).
    """
    with tracking_attempt() as attempt:
        try:
            yield
        except ProviderError:
            raise
        except Exception as error:
            if attempt.in_doubt <= 0:
                raise  # nothing went out, or it is known to have cost nothing: the next provider may be asked
            logger.exception("The gateway failed on a reply of %s", provider_id)
            raise ProviderError(
                provider_id, FailureKind.PROVIDER, 502, "the gateway failed while reading its reply",
                error_type="server_error", provider_answered=True, unanswered=True, model=model) from error


def _never_sent(error: BaseException) -> bool:
    """The attempt failed before the provider got the request: kept back, untranslatable, or no connection made."""
    return isinstance(error, ProviderUnreachable) or (
        isinstance(error, ProviderError) and error.kind in (FailureKind.HELD_BACK, FailureKind.UNSUPPORTED))


class OpenedStream:
    """A provider stream that has started: its StreamStart is in hand, the rest still to read.

    Whoever reads it calls aclose() once at the end, finished or not: that
    closes the provider's stream if it is still open and does the bookkeeping
    open_stream() began (the in-flight count).

    The attempt's breakers hear once how the stream ended (`gate`), as soon
    as it has: a client slow to read the rest holds no half-open breaker's
    test slot. One that ended neither whole nor by a failure of the
    provider's (a client that left, the gateway's own limit) counts for what
    it had shown until then (Gate.left).
    """

    def __init__(self, provider_id: str, start: StreamStart, events: AsyncGenerator[StreamEvent, None],
                 on_close: Callable[[BaseException | None], Awaitable[None]], *, tier: str | None = None,
                 on_usage: Callable[[InferRouteUsage], None] = lambda usage: None,
                 on_event: Callable[[], None] = lambda: None):
        self.provider_id = provider_id
        self.tier = tier  # the tier of the provider and model streaming (x_routing.tier)
        self.start = start
        self._events = events
        self._on_close = on_close
        self._on_usage = on_usage  # told what the provider counted, when the reply ends
        self._on_event = on_event  # told that the provider said something
        self._closed = False
        self.gate: Gate | None = None  # set by open_stream(): the breakers the attempt answers to

    def __aiter__(self) -> "OpenedStream":
        return self

    async def __anext__(self) -> StreamEvent:
        event: StreamEvent = StillWriting()
        while isinstance(event, StillWriting):
            self._note_wait(True)
            try:
                event = await self._events.__anext__()
            except ProviderError as error:
                await self._judge(error)
                raise
            self._note_wait(False)
            self._on_event()
        if isinstance(event, StreamEnd):
            self._on_usage(event.reply.usage)
            if self.gate is not None:
                await self.gate.succeeded()
        return event

    def _note_wait(self, waiting: bool) -> None:
        if self.gate is not None:
            self.gate.goes_on(waiting=waiting)

    async def _judge(self, error: ProviderError) -> None:
        """What the provider's stream breaking off says of the provider, as FailoverChain reads a plain call's failure."""
        if self.gate is None:
            return
        if _charges_breaker(error):
            await self.gate.failed()
        elif is_one_replicas(error):
            return  # it shows nothing of the provider: aclose() says so
        elif error.kind != FailureKind.PROVIDER:
            await self.gate.refused()  # a 429 after the first words
        else:
            await self.gate.succeeded()  # it answered all the same, with a reply that must not be used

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
            if self.gate is not None:  # it has heard already, unless the reading of the stream stopped short
                if _charges_breaker(error):
                    await self.gate.failed()
                elif error is not None and is_one_replicas(error):
                    await self.gate.no_verdict()
                else:
                    await self.gate.left()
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
        self._own_ceilings = parse_max_connections(settings.upstream_max_connections)  # the operator's numbers
        self._upstream_shares = account_shares(settings.upstream_requests_per_minute,
                                               settings.upstream_input_tokens_per_minute,
                                               settings.upstream_output_tokens_per_minute)

    def register_circuit_breaker(self, provider_id: str, breaker: CircuitBreaker):
        self._circuit_breakers[provider_id] = breaker
        self._breakers.report(provider_id)

    async def route(self, request: InferRouteRequest, extra_headers: dict = None,
                    preferred_provider: str = None, inputs: RouteInputs | None = None) -> InferRouteResponse:
        plan = await self.plan(request, extra_headers, preferred_provider, inputs)
        return await self._execute_with_failover(plan, extra_headers)

    async def plan(self, request: InferRouteRequest, extra_headers: dict = None,
                   preferred_provider: str = None, inputs: RouteInputs | None = None) -> RoutePlan:
        """The providers to try, in order, and the request as they should see it.

        Raises ModelNotServed (no provider serves a pinned model, or none
        the tenant's routing config lists does), UnsupportedInput (none of
        them can take the input) or NoProviderAvailable (none that can
        answers its health check).
        """
        inputs = inputs or RouteInputs()
        target = parse_model(request.model, self._registry.get_all())
        if target.is_pinned:
            return await self._pinned_plan(target, request, inputs.config)
        return await self._auto_plan(request, inputs, preferred_provider)

    async def resolve_config(self, tenant_id: str, config_id: str) -> RoutingConfig:
        """The tenant's routing config named by X-Config-Id.

        Raises RoutingConfigNotFound (no such config: the caller's 404) or
        ConfigLookupFailed (it cannot be read now: a 503). Either used to
        mean default routing, without a word.
        """
        if self._config_registry is None:
            raise ConfigLookupFailed("routing configs are not available on this gateway")
        config = await self._config_registry.get(tenant_id, config_id)
        if config is None:
            raise RoutingConfigNotFound(config_id)
        return config

    def config_targets(self, config: RoutingConfig) -> list[ProviderHealth]:
        """Every target the config lists, each asking for its own model: what the budget bound must cover."""
        return self._dynamic_router.targets(config)

    async def _pinned_plan(self, target: ModelTarget, request: InferRouteRequest,
                           config: RoutingConfig | None) -> RoutePlan:
        # Only providers serving this exact model are candidates, so failover
        # can never swap in a different model. Tiers and A/B do not apply.
        candidates = serving_providers(target, self._registry.get_all())
        if not candidates:
            named = f"{target.provider_id}/{target.model}" if target.provider_id else target.model
            raise ModelNotServed(named)
        if config is not None:
            candidates = self._listed_by(config, candidates, target.model)
        candidates = self._able_to_read(candidates, request)
        candidates = _asked_or_refused(candidates, repr(target.model))
        if config is not None:
            ordered = self._config_order(candidates, config)
        else:  # no tenant config: spread load over the best-matching providers
            ordered = await self._balance(candidates, target, request)
        if request.model != target.model:
            request = request.model_copy(update={"model": target.model})
        return RoutePlan(providers=ordered, request=request, pinned=True,
                         max_attempts=config.retry_attempts if config is not None else None)

    async def _auto_plan(self, request: InferRouteRequest, inputs: RouteInputs,
                         preferred_provider: str | None) -> RoutePlan:
        # Mode 1: Config-based routing (Portkey-style, dynamic scoring)
        if inputs.config is not None:
            return self._config_plan(inputs.config, request)

        # Mode 2: Strategy-based routing (heuristic/auto)
        providers = self._registry.get_all()
        if not providers:
            raise NoProviderAvailable("No providers are registered")
        capable = self._able_to_answer(self._able_to_read(providers, request), request)

        strategy = self._registry.strategy_instance
        tiered = strategy if isinstance(strategy, IntelligenceAware) else None
        complexity = None
        if tiered is not None:  # the route hands on its verdict; a caller that did not classify gets it here, once
            complexity = inputs.complexity or (await tiered.classify_complexity(request))[0]

        # A/B experiments pin the request to the variant's provider when it
        # is healthy; otherwise the strategy decides. Failover still applies.
        selected = next((p for p in capable if p.provider_id == preferred_provider), None)
        if selected is None:
            # The strategy chooses among the capable providers only: its pick
            # among all of them (a cheap model that cannot take the tools,
            # say) would leave capable[0], whatever its tier.
            selected = await (tiered.select(capable, request=request, complexity=complexity) if tiered is not None
                              else strategy.select(capable, request=request))
        if selected is None or selected not in capable:
            # No strategy picks an unhealthy provider: with none healthy, the tiers' own order decides.
            ranked = tiered.failover_order(capable, complexity) if tiered is not None and complexity else capable
            selected = ranked[0]

        rest = [p for p in capable if p.provider_id != selected.provider_id]
        if tiered is not None and complexity is not None:
            rest = tiered.failover_order(rest, complexity)
        return RoutePlan(providers=[selected] + rest, request=request)

    def _config_plan(self, config: RoutingConfig, request: InferRouteRequest) -> RoutePlan:
        """For "auto" under a tenant config: only its targets, each asking for its own model, at most retry_attempts calls.

        Raises RoutingConfigUnusable when the gateway has none of its targets.
        """
        ordered = self._dynamic_router.select(config)
        if not ordered:
            raise RoutingConfigUnusable(config.config_id)
        capable = self._able_to_answer(self._able_to_read(ordered, request), request)
        logger.debug("Config-based routing: config=%s → %s (%d targets)", config.config_id,
                     capable[0].provider_id, len(capable))
        registered = {p.provider_id: p.default_model for p in self._registry.get_all()}
        return RoutePlan(providers=capable, request=request, max_attempts=config.retry_attempts,
                         registered_defaults={p.provider_id: registered[p.provider_id] for p in capable})

    @staticmethod
    def _listed_by(config: RoutingConfig, providers: list[ProviderHealth], model: str) -> list[ProviderHealth]:
        """For a pinned model under a tenant config: only the serving providers the config lists.

        The serving providers it did not list used to be tried after the
        listed ones, so a tenant that listed providers for data reasons could
        be sent to another.
        """
        listed = {t.provider for t in [*config.targets, *config.fallback_targets]}
        kept = [p for p in providers if p.provider_id in listed]
        if not kept:
            raise ModelNotServed(f"{model} (routing config {config.config_id!r} lists no provider that serves it)")
        return kept

    def _config_order(self, providers: list[ProviderHealth], config: RoutingConfig) -> list[ProviderHealth]:
        """The serving providers in the order the config ranks its targets (by provider), the unranked last."""
        rank: dict[str, int] = {}
        for place, entry in enumerate(self._dynamic_router.select(config)):
            rank.setdefault(entry.provider_id, place)
        return sorted(providers, key=lambda p: rank.get(p.provider_id, len(rank)))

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
        """For "auto": the providers that may be called whose model can do what the request asks for (tools, a JSON schema).

        The gateway chooses the model here, so it must not choose one that
        would ignore the tools or the schema. A model the catalog does not
        describe (a self-hosted one) is tried only when no provider that may
        be called has a model known to do it; a model known not to never is.

        What a model can do comes before health: an unhealthy provider that
        alone can take the request is asked, rather than the request refused
        as unsupported because the healthy ones cannot. Raises
        NoProviderAvailable when none that can answers its health check.
        """
        needs = _needed_capabilities(request)
        if not needs:
            return _asked_or_refused(providers, "this request")
        known, maybe = [], []
        for provider in providers:
            capabilities = capabilities_of(provider.default_model)
            can = [getattr(capabilities, need.capability) for need in needs]
            if all(value is True for value in can):
                known.append(provider)
            elif False not in can:
                maybe.append(provider)
        if known or maybe:
            asked = _asked_or_refused(known + maybe, "this request")
            return [p for p in asked if p in known] or asked
        raise UnsupportedInput(f"no model the gateway can choose for this request supports {needs[0].what}; "
                               "name a model that does", param=needs[0].param)

    def _note_served(self, provider: ProviderHealth, plan: RoutePlan) -> None:
        """A call succeeded: its calls work. Only the default model's outweighs the probe, which asks after that one."""
        self._registry.note_served(provider.provider_id, default_model=plan.model_at(provider) is None)

    def _refuse_past_the_unproven(self, provider: ProviderHealth) -> None:
        """Hold the call back when an unhealthy provider has all it gets until one call succeeds."""
        if self._registry.takes_no_more(provider.provider_id):
            raise ProviderError.held_back(
                provider.provider_id, 503, "the provider's health check fails, and it gets no more calls until one of "
                "those it has succeeds", code="no_provider_available", retry_after_s=1)

    def _refuse_past_its_share(self, provider: ProviderHealth) -> None:
        """Hold the call back when its provider has as many calls as one backend may have now, and others may need the rest.

        A provider that hung took every place until its breaker could open,
        after the first read timeout (120 s), and the tenants of a healthy one
        were refused (ROUTE-B1). At once, not after the wait for a connection:
        the call that waits holds a place too. The rule is every backend's
        (app/resilience/in_flight.py). A lone provider has all the places.
        """
        if provider.provider_id in self._own_ceilings:
            return
        if backend_full(_backend_of(provider), alone=not self._registry.another_may_serve(provider.account)):
            raise ProviderError.share_full(provider.provider_id)

    def _enter(self, provider: ProviderHealth) -> Callable[[], None]:
        """Count an attempt at `provider`; what comes back says it has ended."""
        provider_id = provider.provider_id
        self._registry.increment_in_flight(provider_id)
        provider_in_flight.labels(provider=provider_id).inc()
        leave_backend = enter_backend(_backend_of(provider))

        def leave() -> None:
            leave_backend()
            self._registry.decrement_in_flight(provider_id)
            provider_in_flight.labels(provider=provider_id).dec()

        return leave

    def _note_answer(self, provider: ProviderHealth, error: BaseException | None = None) -> None:
        """The provider answered, unless `error` is not its own: one that is silent looks hung (app/resilience/in_flight.py)."""
        if error is None or isinstance(error, ProviderError) and error.from_provider:
            backend_answered(_backend_of(provider))

    def warn_of_unshared_accounts(self) -> None:
        """At startup, with every provider registered (app/resilience/upstream_share.py)."""
        providers = self._registry.get_all()
        warn_of_unshared_accounts(self._upstream_shares, hosted={p.account for p in providers if not p.flat_price},
                                  known={p.provider_id for p in providers})

    def _share_of(self, provider: ProviderHealth) -> AccountShare | None:
        """The limits a call at `provider` answers to: its own when it has any set, else its account's."""
        return self._upstream_shares.get(provider.provider_id) or self._upstream_shares.get(provider.account)

    def _take_upstream_share(self, provider: ProviderHealth, plan: RoutePlan,
                             extra_headers: dict | None) -> AccountPlace | None:
        """The attempt's place in the provider account's shared limits (None: the account is not shared out).

        Raises a held-back 429 when the tenant has used its share and none is free.
        """
        share = self._share_of(provider)
        tenant = (extra_headers or {}).get(TENANT_HEADER)
        if share is None or tenant is None:
            return None
        place = share.take(tenant, float((extra_headers or {}).get(WEIGHT_HEADER) or 1),
                           lambda: plan.input_tokens_at(provider),
                           lambda: output_token_bound(plan.request, provider.adapter,
                                                      settings.budget_assumed_output_tokens))
        if not isinstance(place, AccountPlace):
            provider_id = provider.provider_id
            upstream_share_refused_total.labels(provider=provider_id).inc()
            raise ProviderError.held_back(
                provider_id, 429, f"this tenant has used its share of the {provider_id} account's rate limit "
                f"({place.limit}); the rest is for the other active tenants", code="upstream_share_exhausted",
                retry_after_s=place.retry_after_s)
        return place

    def _settle_share(self, provider: ProviderHealth, place: AccountPlace | None, usage: InferRouteUsage, *,
                      ended: bool = True) -> None:
        """The provider has counted the call's input: that is what it takes of the account's token limit.

        And its output, once the reply has `ended`. A reply that counts no
        input (a server that leaves usage out) says nothing, and the call
        keeps the bound it was let through at. Taken as a count of zero, it
        made the limit hold nothing back.
        """
        share = self._share_of(provider)
        if place is not None and share is not None and usage.input_tokens:
            free = 0 if provider.limit_counts_cache_reads else usage.cache_read_tokens
            share.settle(place, max(0, usage.input_tokens - free), usage.output_tokens if ended else None)

    def _give_back_if_unsent(self, provider: ProviderHealth, place: AccountPlace | None,
                             error: BaseException) -> None:
        """An attempt that failed before reaching the provider used none of its account: its place goes back.

        A full connection pool, a request this provider cannot take, a
        connection never made: the account was sent nothing. Kept, such
        attempts used up the tenant's share, so after a minute of pool
        pressure (each 503 retried twice by the client) it was refused for
        up to a minute though the account had room.
        """
        share = self._share_of(provider)
        if place is not None and share is not None and _never_sent(error):
            share.give_back(place)

    def _execute(self, plan: RoutePlan, action, extra_headers: dict | None,
                 goes_on: Callable[[OpenedStream, Gate], None] | None = None):
        # observed() records each attempt (span, counters, the access line's
        # provider) under the model it asks for; model_at picks the breaker.
        # journaled() writes its attempt line first, so a crash during the
        # call still leaves a usage row (app/gateway/billing_context.py).
        attempt = journaled(observed(action, model_for=plan.model_for), model_for=plan.model_for,
                            request=plan.request)
        return self._failover_chain.execute(plan.providers, attempt,
                                            caller_errors_fail_over=not plan.pinned,
                                            model_for=plan.model_at,
                                            tenant=(extra_headers or {}).get(TENANT_HEADER),
                                            max_attempts=plan.max_attempts, goes_on=goes_on)

    async def _execute_with_failover(self, plan: RoutePlan, extra_headers):
        """Execute request with failover chain across ordered providers."""
        async def action(provider):
            self._refuse_past_the_unproven(provider)
            self._refuse_past_its_share(provider)
            place = self._take_upstream_share(provider, plan, extra_headers)
            leave = self._enter(provider)
            try:
                with _own_failures_told_apart(provider.provider_id, plan.model_for(provider)):
                    response = await provider.adapter.complete(plan.request_for(provider),
                                                               extra_headers=extra_headers)
                self._note_answer(provider)
                self._settle_share(provider, place, response.usage)
                self._note_served(provider, plan)
                self._registry.update_latency(provider.provider_id, response.latency_ms)
                response.routing_tier = provider.tier  # the plan entry's: a config target's is its model's
                return response
            except Exception as error:
                self._note_answer(provider, error)
                self._give_back_if_unsent(provider, place, error)
                raise
            finally:
                leave()

        return await self._execute(plan, action, extra_headers)

    async def open_stream(self, request: InferRouteRequest, extra_headers: dict = None,
                          inputs: RouteInputs | None = None) -> OpenedStream:
        """Start the reply on the first provider in the plan that can start it.

        Failover works as for route() until a provider's stream has started
        (its StreamStart arrived). After that the client is reading the reply,
        and what it has read cannot be taken back, so a later failure ends the
        stream instead. Raises what route() raises.
        """
        plan = await self.plan(request, extra_headers, inputs=inputs)

        async def start(provider: ProviderHealth) -> OpenedStream:
            return await self._start_stream(provider, plan, extra_headers)

        def judged_by(opened: OpenedStream, gate: Gate) -> None:
            opened.gate = gate
            gate.goes_on(waiting=False)  # nobody reads it yet

        return await self._execute(plan, start, extra_headers, goes_on=judged_by)

    async def _start_stream(self, provider: ProviderHealth, plan: RoutePlan,
                            extra_headers: dict | None) -> OpenedStream:
        provider_id = provider.provider_id
        request = plan.request_for(provider)
        self._refuse_past_the_unproven(provider)
        self._refuse_past_its_share(provider)
        place = self._take_upstream_share(provider, plan, extra_headers)
        leave = self._enter(provider)
        events = provider.adapter.stream(request, extra_headers=extra_headers)
        try:
            with _own_failures_told_apart(provider_id, plan.model_for(provider)):
                first = await anext(events, None)
            if not isinstance(first, StreamStart):
                raise ProviderError.unavailable(provider_id, "the stream ended before the reply started")
        except BaseException as error:
            with anyio.CancelScope(shield=True):
                await events.aclose()
            leave()
            self._note_answer(provider, error)
            self._give_back_if_unsent(provider, place, error)
            raise
        self._note_answer(provider)

        async def on_close(error: BaseException | None) -> None:
            # No update_latency here: a stream's duration is the reply's
            # length, not the provider's speed, and would skew latency routing.
            leave()
            if error is not None:
                self._note_answer(provider, error)

        def on_end(usage: InferRouteUsage) -> None:
            self._note_served(provider, plan)  # only now: one that starts its replies and breaks them off serves none
            self._settle_share(provider, place, usage)

        if first.usage is not None:  # Claude counts the input before it replies
            self._settle_share(provider, place, first.usage, ended=False)
        return OpenedStream(provider_id, first, events, on_close, tier=provider.tier, on_usage=on_end,
                            on_event=lambda: self._note_answer(provider))

    def get_provider_status(self) -> list[dict]:
        statuses = self._registry.get_provider_status()
        for s in statuses:
            s["circuit_breaker"] = self._breakers.state_of(s["provider_id"]).name
        return statuses

    async def close(self):
        await self._registry.close()
