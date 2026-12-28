import logging
import time
from app.routing.strategies import (
    ProviderHealth,
    LoadBalancingStrategy,
    create_strategy,
)
from app.core.constants import STATUS_HEALTHY

logger = logging.getLogger("inferroute")

# The calls an unhealthy provider has at a time until one succeeds. Its list may be all that fails, or its
# calls may hang too, and then more of them would take the places other tenants' calls need.
UNPROVEN_CALLS = 4


def routable(candidates: list[ProviderHealth]) -> list[ProviderHealth]:
    """The healthy ones, or, when none is, those whose probe was answered with an error.

    A probe is a models-list call, and that can fail while chat works:
    refusing on such an answer alone made an outage of it (ROUTE-N1). Never
    after a healthy one, though: its 404 or timeout would take the place of
    the healthy one's answer (a 429 that says when to come back, say). One
    that did not answer its probe at all is left out: it would keep each call
    until the read timeout, and enough of them take every place the gateway
    has, other tenants' and other providers' too.
    """
    return ([p for p in candidates if p.status == STATUS_HEALTHY]
            or [p for p in candidates if p.may_serve])


class ProviderRegistry:

    def __init__(self, strategy_name: str = "intelligence_aware", strategy: LoadBalancingStrategy | None = None):
        self._providers: dict[str, ProviderHealth] = {}
        self._strategy = strategy if strategy is not None else create_strategy(strategy_name)

    def register(
        self,
        provider_id: str,
        adapter: object,
        base_url: str,
        weight: float = 1.0,
        cost_per_1m_input: float = 0.0,
        cost_per_1m_output: float = 0.0,
        cost_per_1m_tokens: float = None,
        tier: str = "standard",
        *,
        default_model: str = "",
        model_patterns: tuple[str, ...] | list[str] = (),
        flat_price: bool = False,
        accepts_images: bool = True,
        shares_account_of: str = "",
        limit_counts_cache_reads: bool = True,
    ):
        """Register a provider.

        Cost pricing is split into input and output rates (most providers
        charge different rates). For backward compat, cost_per_1m_tokens
        can still be passed as a single float — it sets both input and
        output to the same value.
        """
        if cost_per_1m_tokens is not None:
            cost_per_1m_input = cost_per_1m_tokens
            cost_per_1m_output = cost_per_1m_tokens

        self._providers[provider_id] = ProviderHealth(
            provider_id=provider_id,
            adapter=adapter,
            base_url=base_url,
            weight=weight,
            cost_per_1m_input=cost_per_1m_input,
            cost_per_1m_output=cost_per_1m_output,
            tier=tier,
            default_model=default_model,
            model_patterns=tuple(model_patterns),
            flat_price=flat_price,
            accepts_images=accepts_images,
            shares_account_of=shares_account_of,
            limit_counts_cache_reads=limit_counts_cache_reads,
        )
        logger.info(
            "Registered provider: %s (weight=%.2f, tier=%s, cost=$%.4f/1M in, $%.4f/1M out)",
            provider_id, weight, tier, cost_per_1m_input, cost_per_1m_output,
        )

    def get_all(self) -> list[ProviderHealth]:
        return list(self._providers.values())

    async def select(self, request: object = None) -> ProviderHealth | None:
        return await self._strategy.select(self.get_all(), request=request)

    def mark_unhealthy(self, provider_id: str, *, may_serve: bool = False):
        """may_serve: its probe was answered, with an error, so it is still a last resort (routable())."""
        if provider_id in self._providers:
            self._providers[provider_id].may_serve = may_serve
            old_status = self._providers[provider_id].status
            self._providers[provider_id].status = "UNHEALTHY"
            if old_status != "UNHEALTHY":
                self._providers[provider_id].unhealthy_since = time.monotonic()
                logger.warning("Provider %s marked UNHEALTHY", provider_id)

    def mark_healthy(self, provider_id: str):
        if provider_id in self._providers:
            old_status = self._providers[provider_id].status
            self._providers[provider_id].status = STATUS_HEALTHY
            if old_status != STATUS_HEALTHY:
                logger.info("Provider %s marked HEALTHY (recovered)", provider_id)

    def note_served(self, provider_id: str, *, default_model: bool) -> None:
        """A call to one of its models succeeded, so its calls work (takes_no_more). One to its default model is
        also better evidence than a probe, which asks after that model (HealthChecker)."""
        if provider_id in self._providers:
            provider = self._providers[provider_id]
            provider.proved_at = time.monotonic()
            if default_model:
                provider.last_served_at = provider.proved_at

    def takes_no_more(self, provider_id: str) -> bool:
        """Unhealthy, with UNPROVEN_CALLS in flight, and none has succeeded since it became so."""
        provider = self._providers.get(provider_id)
        if provider is None or provider.status == STATUS_HEALTHY or provider.in_flight < UNPROVEN_CALLS:
            return False
        return provider.proved_at is None or provider.proved_at < provider.unhealthy_since

    def account_in_flight(self, account: str) -> int:
        """The calls in flight on one provider account: of every entry that uses it."""
        return sum(p.in_flight for p in self._providers.values() if p.account == account)

    def another_may_serve(self, account: str) -> bool:
        """Whether a provider on another account may be called now (routable())."""
        return any(p.account != account and (p.status == STATUS_HEALTHY or p.may_serve)
                   for p in self._providers.values())

    def increment_in_flight(self, provider_id: str):
        if provider_id in self._providers:
            self._providers[provider_id].in_flight += 1

    def decrement_in_flight(self, provider_id: str):
        if provider_id in self._providers and self._providers[provider_id].in_flight > 0:
            self._providers[provider_id].in_flight -= 1

    def update_latency(self, provider_id: str, latency_ms: float):
        if provider_id in self._providers:
            provider = self._providers[provider_id]
            if hasattr(self._strategy, "update_latency"):
                self._strategy.update_latency(provider, latency_ms)

    def get_provider_status(self) -> list[dict]:
        return [
            {
                "provider_id": p.provider_id,
                "status": p.status,
                "in_flight": p.in_flight,
                "ewma_latency_ms": round(p.ewma_latency, 1),
                "last_latency_ms": round(p.last_latency_ms, 1),
                "weight": p.weight,
            }
            for p in self._providers.values()
        ]

    async def close(self):
        for provider in self._providers.values():
            await provider.adapter.close()

    @property
    def strategy_instance(self) -> LoadBalancingStrategy:
        return self._strategy
