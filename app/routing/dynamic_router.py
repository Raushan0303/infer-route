"""Dynamic provider router — scores providers in real-time and picks the best one.

Unlike static strategies (round_robin, cost_aware, etc.), the DynamicRouter
combines ALL signals into a single score:
  - Latency (EWMA, lower is better)
  - In-flight count (lower is better)
  - Cost per 1M tokens (lower is better)
  - Health (must be healthy; the failover chain skips an open breaker)
  - Weight (developer preference)

The developer doesn't pick a strategy. They just list acceptable providers.
The gateway picks the best one dynamically.
"""
import logging
from collections.abc import Iterable
from dataclasses import replace

from app.routing.config_registry import RoutingConfig, RoutingTarget
from app.routing.pricing import prices_for
from app.routing.provider_registry import ProviderRegistry
from app.routing.strategies import ProviderHealth
from app.core.constants import STATUS_HEALTHY

logger = logging.getLogger("inferroute")

# Scoring weights (sum to 1.0)
W_LATENCY = 0.35
W_LOAD = 0.25
W_COST = 0.20
W_WEIGHT = 0.20


def _asking_for(provider: ProviderHealth, target: RoutingTarget,
                registered: Iterable[ProviderHealth]) -> ProviderHealth:
    """`provider` as a config target: its model is the default, and its rates and tier are that model's.

    The registered rates and tier are the provider's default model's:
    scoring or ordering a Haiku target at Sonnet's rates would rank it
    wrongly, and the reply would report Sonnet's tier (premium) for Haiku.
    """
    model = target.model
    if model == provider.default_model:
        return replace(provider)
    cost_in, cost_out = prices_for(model, provider) or (provider.cost_per_1m_input, provider.cost_per_1m_output)
    return replace(provider, default_model=model, cost_per_1m_input=cost_in, cost_per_1m_output=cost_out,
                   tier=_tier_of(model, registered, target))


def _tier_of(model: str, registered: Iterable[ProviderHealth], target: RoutingTarget) -> str:
    """The tier of a model off its provider's default: the deployment's, where a provider has it as its default.

    Else the config's own label for the target (its tier field, "standard"
    unless the admin set one): nothing else on the gateway says.
    """
    return next((p.tier for p in registered if p.default_model == model), target.tier)


class DynamicRouter:
    """Scores providers in real-time and picks the best one for a given config."""

    def __init__(self, registry: ProviderRegistry):
        self._registry = registry

    def _score_provider(
        self,
        provider: ProviderHealth,
        target: RoutingTarget,
        config: RoutingConfig,
    ) -> float:
        """Score a provider from 0.0 to 1.0. Higher is better."""
        # Unhealthy = disqualified
        if provider.status != STATUS_HEALTHY:
            return -1.0

        # Latency score: lower EWMA latency = higher score
        # Normalize: 0ms → 1.0, 2000ms → 0.0
        latency = provider.ewma_latency or 0
        if config.latency_budget_ms:
            # If there's a latency budget, score relative to it
            latency_score = max(0.0, 1.0 - (latency / config.latency_budget_ms))
        else:
            latency_score = max(0.0, 1.0 - (latency / 2000.0))

        # Load score: fewer in-flight = higher score
        # Normalize: 0 in-flight → 1.0, 50 in-flight → 0.0
        load_score = max(0.0, 1.0 - (provider.in_flight / 50.0))

        # Cost score: cheaper = higher score
        # Normalize: $0 → 1.0, $50 per 1M tokens → 0.0
        cost = provider.cost_per_1m_tokens or 0
        if config.cost_ceiling:
            cost_score = max(0.0, 1.0 - (cost / config.cost_ceiling))
        else:
            cost_score = max(0.0, 1.0 - (cost / 50.0))

        # Weight score: developer preference
        weight_score = min(1.0, target.weight / 5.0) if target.weight > 0 else 0.0

        # Combined score
        score = (
            W_LATENCY * latency_score
            + W_LOAD * load_score
            + W_COST * cost_score
            + W_WEIGHT * weight_score
        )

        return score

    def targets(self, config: RoutingConfig) -> list[ProviderHealth]:
        """Every target the config lists (its targets, then its fallback targets), healthy or not.

        Each is its provider asking for the target's model as its default
        model, so whatever reads a candidate's model (the budget bound, the
        capability check, the attempt) reads the target's. The model used to be
        dropped: the request went out as "auto", to the provider's default (a
        target naming claude-haiku-5-5 was served by claude-sonnet-5-5). A
        target whose provider is not registered, or does not serve its model,
        is left out; a target listed twice counts once.
        """
        registered = {p.provider_id: p for p in self._registry.get_all()}
        entries: list[ProviderHealth] = []
        seen: set[tuple[str, str]] = set()
        for target in [*config.targets, *config.fallback_targets]:
            provider = registered.get(target.provider)
            if provider is None or not provider.serves(target.model):
                logger.debug("Routing config %s: no registered provider %s serves %s",
                             config.config_id, target.provider, target.model)
                continue
            if (target.provider, target.model) in seen:
                continue
            seen.add((target.provider, target.model))
            entries.append(_asking_for(provider, target, registered.values()))
        return entries

    def select(self, config: RoutingConfig) -> list[ProviderHealth]:
        """The config's healthy targets, best score first, then its healthy fallback targets in their order.

        Only what the config lists, ever: when none of it is healthy the list
        is empty and the request is refused (a 503), where it used to go to
        any healthy provider, so a tenant that listed one provider for data
        reasons could be sent to another. Fallback targets are health-checked
        too; they used to be added unchecked. Breakers are left to the
        failover chain, which skips an open one and says so in the trail.
        """
        entries = {(p.provider_id, p.default_model): p for p in self.targets(config)}
        scored: list[tuple[float, ProviderHealth]] = []
        for target in config.targets:
            entry = entries.pop((target.provider, target.model), None)
            if entry is not None and entry.status == STATUS_HEALTHY:
                scored.append((self._score_provider(entry, target, config), entry))
        scored.sort(key=lambda x: x[0], reverse=True)
        fallbacks = [entries.pop((t.provider, t.model)) for t in config.fallback_targets
                     if (t.provider, t.model) in entries]
        return [p for _, p in scored] + [p for p in fallbacks if p.status == STATUS_HEALTHY]
