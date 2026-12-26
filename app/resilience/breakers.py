"""A circuit breaker per deployment (one model at one provider), and a tenant's own for its timeouts (RR-2, SEC-G1).

One breaker per provider used to be shared by every model and every tenant:
Opus overloaded five times refused Sonnet and Haiku to everyone, and one
tenant whose prompts ran past the read timeout opened the provider for all.

- The breaker registered for a provider stands for its default model, the
  one "auto" and routing configs send to. A call pinned to another model
  gets a breaker of its own, made on first use with the same settings.
- A timeout (a 504: the provider was slow on this call) says more about
  the call than about the provider, so it is counted only against the
  tenant whose call it was, on a breaker of that tenant's own for the
  deployment. A tenant whose calls keep timing out is refused there for a
  while; the others are served. Every other failure (a 5xx, a connection
  refused or not made in time) counts against the deployment's breaker, for
  everyone.

Both tables are bounded, since the model names come from callers: past the
bound the breaker used longest ago goes, a closed one first.
"""
from collections import OrderedDict
from collections.abc import Mapping

from app.adapters.errors import FailureKind, ProviderError
from app.observability.metrics import circuit_breaker_state
from app.resilience.circuit_breaker import Admission, CircuitBreaker, CircuitBreakerState

MAX_DEPLOYMENT_BREAKERS = 256
MAX_TENANT_BREAKERS = 4096


def is_timeout(error: BaseException) -> bool:
    """A provider failure that is a timeout: the provider was slow on this call.

    A 504 the provider did not answer with a usable reply: a read or write
    timeout, a stream timing out part-way, the provider's own 504. A call
    that never got a connection is not one: the adapters report it as
    ProviderUnreachable (a 502), which counts for everyone.
    """
    return (isinstance(error, ProviderError) and error.kind == FailureKind.PROVIDER and error.status == 504
            and not error.provider_answered)


class BreakerBoard:
    """The breakers of every deployment, over the per-provider ones registered (read live, so later ones count)."""

    def __init__(self, registered: Mapping[str, CircuitBreaker]):
        self._registered = registered
        self._deployments: OrderedDict[tuple[str, str], CircuitBreaker] = OrderedDict()
        self._tenants: OrderedDict[tuple[str, str, str], CircuitBreaker] = OrderedDict()

    def deployment(self, provider_id: str, model: str | None = None) -> CircuitBreaker | None:
        """The breaker for `model` at the provider (None: its default model), or None when it has no breaker."""
        base = self._registered.get(provider_id)
        if base is None or model is None:
            return base
        key = (provider_id, model)
        breaker = self._deployments.get(key)
        if breaker is None:
            breaker = self._deployments[key] = base.spawn(f"{provider_id}/{model}")
            _evict(self._deployments, MAX_DEPLOYMENT_BREAKERS, forget_gauge=True)
        else:
            self._deployments.move_to_end(key)
        return breaker

    def tenant(self, provider_id: str, model: str | None, tenant: str, *, create: bool) -> CircuitBreaker | None:
        """The tenant's own breaker for the deployment: made on its first timeout, never a metric label."""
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
        _evict(self._tenants, MAX_TENANT_BREAKERS)
        return breaker

    def gate(self, provider_id: str, model: str | None = None, tenant: str | None = None) -> "Gate":
        return Gate(self, provider_id, model, tenant)


def _evict(table: OrderedDict, bound: int, *, forget_gauge: bool = False) -> None:
    while len(table) > bound:
        key = next((k for k, b in table.items() if b.state is CircuitBreakerState.CLOSED), next(iter(table)))
        breaker = table.pop(key)
        if forget_gauge:
            try:
                circuit_breaker_state.remove(breaker.provider_id)
            except KeyError:
                pass


class Gate:
    """The breakers one attempt answers to, and what each learns from how the attempt ended.

    Without a tenant (a caller outside a request) a timeout counts against
    the deployment, as every failure used to.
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
        self.refused_for_tenant = False  # the tenant's own breaker refused: its calls here kept timing out

    async def admit(self) -> bool:
        """Whether both breakers let the attempt through; when one refuses, the other's place is given back."""
        if self._own is not None:
            self._own_admission = await self._own.admit()
            if self._own_admission is None:
                self.refused_for_tenant = True
                return False
        if self._shared is not None:
            self._shared_admission = await self._shared.admit()
            if self._shared_admission is None:
                await self._give_back(self._own, self._own_admission)
                return False
        return True

    def seconds_until_admitted(self) -> float:
        """How long until both breakers can let an attempt through: the longer of their waits."""
        return max((breaker.seconds_until_test for breaker in (self._shared, self._own) if breaker is not None),
                   default=0.0)

    async def no_verdict(self) -> None:
        """The attempt showed nothing: it was never sent, or was cancelled."""
        await self._give_back(self._shared, self._shared_admission)
        await self._give_back(self._own, self._own_admission)

    async def succeeded(self) -> None:
        """The provider answered."""
        if self._shared is not None:
            await self._shared.record_success(self._shared_admission)
        if self._own is not None:
            await self._own.record_success(self._own_admission)

    async def failed(self, error: BaseException) -> None:
        """The provider failed: a timeout against the tenant's own breaker, anything else against the deployment's."""
        if self._tenant is not None and is_timeout(error):
            await self._give_back(self._shared, self._shared_admission)
            own = self._own or self._board.tenant(self._provider_id, self._model, self._tenant, create=True)
            if own is not None:
                await own.record_failure()
            return
        if self._shared is not None:
            await self._shared.record_failure()
        await self._give_back(self._own, self._own_admission)

    @staticmethod
    async def _give_back(breaker: CircuitBreaker | None, admission: Admission | None) -> None:
        if breaker is not None and admission is not None:
            await breaker.record_no_verdict(admission)
