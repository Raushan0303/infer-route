"""A circuit breaker per deployment (one model at one provider), and each tenant's own beside it (RR-2, SEC-G1).

One breaker per provider used to be shared by every model and every tenant:
Opus overloaded five times refused Sonnet and Haiku to everyone, and one
tenant whose prompts ran past the read timeout opened the provider for all.

- The breaker registered for a provider stands for its default model, the
  one "auto" and routing configs send to. A call pinned to another model
  gets a breaker of its own, made on first use with the same settings.
- Every failure, whatever its kind, counts in two places: on a breaker of
  the calling tenant's own for the deployment, and on the deployment's,
  which all tenants share. The tenant's own opens on its failures alone, so
  a tenant whose calls keep failing is refused there for a while whatever
  the cause. The shared one opens only once other tenants' calls fail too
  (CircuitBreaker): one tenant's prompts that make a server answer 500 used
  to refuse the provider to everyone (WIRE-R1), and a provider that took
  calls and never answered stayed open for everyone, since a timeout
  counted against its own tenant only (WIRE-R3).
- A lone tenant's failures open its own breaker and not the shared one: it
  is refused all the same, and the next tenant to arrive finds out for
  itself. What operators see is the state callers meet (state_of): "open"
  too when nobody's calls are answered and a tenant's own breaker is open.

Both tables are bounded, since the model names come from callers: past the
bound the breaker used longest ago goes, a closed one first. No label
carries such a name: a pinned model's breakers are shown as its family from
the catalog, or as "other" (RUN-O7).
"""
from collections import OrderedDict
from collections.abc import Mapping

from app.observability.attempts import model_family
from app.resilience.circuit_breaker import (
    Admission,
    CircuitBreaker,
    CircuitBreakerState,
    report_state_as,
)

MAX_DEPLOYMENT_BREAKERS = 256
MAX_TENANT_BREAKERS = 4096

# Set by the route (app/gateway/routes.py _routing_headers): whose call it is.
TENANT_HEADER = "x-tenant-id"


def note_others_left(error: BaseException, others_left: bool) -> None:
    """On a failure of one replica (app/routing/replicas.py): whether the provider still has others to serve with."""
    error._others_left = others_left  # type: ignore[attr-defined]


def is_one_replicas(error: BaseException) -> bool:
    """Whether the failure shows nothing about the provider as a whole (note_others_left)."""
    return getattr(error, "_others_left", False)


class BreakerBoard:
    """The breakers of every deployment, over the per-provider ones registered (read live, so later ones count)."""

    def __init__(self, registered: Mapping[str, CircuitBreaker]):
        self._registered = registered
        self._deployments: OrderedDict[tuple[str, str], CircuitBreaker] = OrderedDict()
        self._tenants: OrderedDict[tuple[str, str, str], CircuitBreaker] = OrderedDict()
        # The same tenant breakers by deployment, so that a scrape, which asks
        # for every deployment's state, reads each breaker once and not the
        # whole table for each deployment (2 s with both tables full).
        self._tenants_of: dict[tuple[str, str], dict[str, CircuitBreaker]] = {}

    def deployment(self, provider_id: str, model: str | None = None) -> CircuitBreaker | None:
        """The breaker for `model` at the provider (None: its default model), or None when it has no breaker."""
        base = self._registered.get(provider_id)
        if base is None or model is None:
            return base
        key = (provider_id, model)
        breaker = self._deployments.get(key)
        if breaker is None:
            breaker = self._deployments[key] = base.spawn(f"{provider_id}/{model}", report_state=False)
            _evict(self._deployments, MAX_DEPLOYMENT_BREAKERS)
            family = model_family(model)
            report_state_as(f"{provider_id}/{family}", lambda: self._state_of_family(provider_id, family))
        else:
            self._deployments.move_to_end(key)
        return breaker

    def tenant(self, provider_id: str, model: str | None, tenant: str, *, create: bool) -> CircuitBreaker | None:
        """The tenant's own breaker for the deployment: made on its first failure, never a metric label."""
        key = (provider_id, model or "", tenant)
        breaker = self._tenants.get(key)
        if breaker is not None:
            self._tenants.move_to_end(key)
            return breaker
        base = self._registered.get(provider_id)
        if not create or base is None:
            return None
        breaker = self._tenants[key] = base.spawn(f"{provider_id}/{model or 'default'} for one tenant",
                                                  report_state=False)
        self._tenants_of.setdefault((provider_id, model or ""), {})[tenant] = breaker
        for provider, of_model, whose in _evict(self._tenants, MAX_TENANT_BREAKERS):
            siblings = self._tenants_of[provider, of_model]
            del siblings[whose]
            if not siblings:
                del self._tenants_of[provider, of_model]
        return breaker

    def report(self, provider_id: str) -> None:
        """Show the provider's default deployment on the gauge as its callers meet it."""
        report_state_as(provider_id, lambda: self.state_of(provider_id))

    def state_of(self, provider_id: str, model: str | None = None) -> CircuitBreakerState:
        """The state the deployment's callers meet: the shared breaker's, or a tenant's own when no call is answered.

        Half-open too: with one tenant calling a provider that is down, no
        second one's failure opens the shared breaker again, and an operator
        must hear of it all the same.

        Changes nothing, and iterates over copies: the metrics scrape asks from another thread.
        """
        shared = self._registered.get(provider_id) if model is None else self._deployments.get((provider_id, model))
        if shared is None:
            return CircuitBreakerState.CLOSED
        state = shared.state_now
        if state is CircuitBreakerState.CLOSED and shared.answering:
            return state
        own = self._tenants_of.get((provider_id, model or ""), {})
        return _worst([state, *(breaker.state_now for breaker in list(own.values()))])

    def _state_of_family(self, provider_id: str, family: str) -> CircuitBreakerState:
        return _worst([self.state_of(provider, model) for provider, model in list(self._deployments)
                       if provider == provider_id and model_family(model) == family])

    def gate(self, provider_id: str, model: str | None = None, tenant: str | None = None) -> "Gate":
        return Gate(self, provider_id, model, tenant)


def _worst(states: list[CircuitBreakerState]) -> CircuitBreakerState:
    """OPEN before HALF_OPEN before CLOSED."""
    for state in (CircuitBreakerState.OPEN, CircuitBreakerState.HALF_OPEN):
        if state in states:
            return state
    return CircuitBreakerState.CLOSED


def _evict(table: OrderedDict, bound: int) -> list:
    """Drop breakers until `table` is within `bound`; returns the keys dropped."""
    dropped = []
    while len(table) > bound:
        dropped.append(next((k for k, b in table.items() if b.state is CircuitBreakerState.CLOSED), next(iter(table))))
        del table[dropped[-1]]
    return dropped


class Gate:
    """The breakers one attempt answers to, and what each learns from how the attempt ended.

    Without a tenant (a caller outside a request) a failure counts against
    the deployment alone, and in full.
    """

    def __init__(self, board: BreakerBoard, provider_id: str, model: str | None, tenant: str | None):
        self._board = board
        self._provider_id = provider_id
        self._model = model
        self._tenant = tenant
        self._shared = board.deployment(provider_id, model)
        self._own = board.tenant(provider_id, model, tenant, create=False) if tenant else None
        self._shared_admission: Admission | None = None
        self._own_admission: Admission | None = None
        self.refused_for_tenant = False  # the tenant's own breaker refused: its calls here kept failing
        self._judged = False  # an attempt has one verdict, the first

    async def admit(self) -> bool:
        """Whether both breakers let the attempt through; when one refuses, the other's place is given back."""
        if self._own is not None:
            self._own_admission = await self._own.admit()
            if self._own_admission is None:
                self.refused_for_tenant = True
                return False
        if self._shared is not None:
            self._shared_admission = await self._shared.admit(self._tenant)
            if self._shared_admission is None:
                await self._give_back(self._own, self._own_admission)
                return False
        return True

    def seconds_until_admitted(self) -> float:
        """How long until both breakers can let an attempt through: the longer of their waits."""
        return max((breaker.seconds_until_admitted(self._tenant) for breaker in (self._shared, self._own)
                    if breaker is not None), default=0.0)

    async def no_verdict(self) -> None:
        """The attempt showed nothing: it was never sent, or was cancelled."""
        if self._is_judged():
            return
        await self._give_back(self._shared, self._shared_admission)
        await self._give_back(self._own, self._own_admission)

    async def left(self) -> None:
        """Nobody reads the reply on, and the provider had not failed: a stream counts for what it had shown."""
        if self._is_judged():
            return
        for breaker, admission in ((self._shared, self._shared_admission), (self._own, self._own_admission)):
            if breaker is not None and admission is not None:
                await breaker.record_left(admission)

    async def started(self) -> None:
        """The provider's reply has begun, as a stream. How it ends is the verdict, on this gate, once (ROUTE-C1)."""
        for breaker, admission in ((self._shared, self._shared_admission), (self._own, self._own_admission)):
            if breaker is not None and admission is not None:
                await breaker.record_start(admission)

    def goes_on(self, *, waiting: bool) -> None:
        """The gateway begins to wait for more of the reply, or (False) more has come: for each event of a stream."""
        for breaker, admission in ((self._shared, self._shared_admission), (self._own, self._own_admission)):
            if breaker is not None and admission is not None:
                breaker.record_going_on(admission, waiting=waiting)

    async def succeeded(self) -> None:
        """The provider answered: a plain call, or a stream to its end."""
        if self._is_judged():
            return
        if self._shared is not None:
            await self._shared.record_success(self._shared_admission, self._tenant)
        own = self._own_now(create=False)
        if own is not None:
            await own.record_success(self._own_admission or Admission())

    async def refused(self) -> None:
        """The provider answered that it does not take this call (a 4xx about it, a 429): the model has shown nothing."""
        if self._is_judged():
            return
        if self._shared is not None:
            await self._shared.record_refusal(self._shared_admission or Admission(), self._tenant)
        own = self._own_now(create=False)
        if own is not None:
            await own.record_refusal(self._own_admission or Admission())

    async def failed(self) -> None:
        """The provider failed: counted on the deployment's breaker as this tenant's, and on the tenant's own."""
        if self._is_judged():
            return
        if self._shared is not None:
            await self._shared.record_failure(self._shared_admission or Admission(), self._tenant)
        own = self._own_now(create=True)
        if own is not None:
            await own.record_failure(self._own_admission or Admission())

    def _own_now(self, *, create: bool) -> CircuitBreaker | None:
        """The tenant's own breaker: the one that let the attempt through, or one another call's failure has made since."""
        if self._own is not None or self._tenant is None:
            return self._own
        return self._board.tenant(self._provider_id, self._model, self._tenant, create=create)

    def _is_judged(self) -> bool:
        judged, self._judged = self._judged, True
        return judged

    @staticmethod
    async def _give_back(breaker: CircuitBreaker | None, admission: Admission | None) -> None:
        if breaker is not None and admission is not None:
            await breaker.record_no_verdict(admission)
