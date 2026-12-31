from typing import Protocol
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from itertools import cycle
import random
import time
import re
import asyncio
import logging

from app.core.config import settings
from app.gateway.models import message_text

logger = logging.getLogger("inferroute")


@dataclass
class ProviderHealth:
    provider_id: str
    adapter: object
    base_url: str
    status: str = "HEALTHY"
    may_serve: bool = True  # while UNHEALTHY: its probe was answered, with an error, so calls may work (UNSURE)
    unhealthy_since: float = 0.0  # when it last became UNHEALTHY (time.monotonic)
    in_flight: int = 0
    ewma_latency: float = 0.0
    weight: float = 1.0
    last_check_time: float = field(default_factory=time.time)
    last_served_at: float | None = None  # when a call to its default model last succeeded (time.monotonic)
    proved_at: float | None = None  # when a call to any of its models last succeeded (time.monotonic)
    last_latency_ms: float = 0.0
    cost_per_1m_input: float = 0.0
    cost_per_1m_output: float = 0.0
    tier: str = "standard"  # "cheap", "standard", "premium"
    # Model catalog, for requests that name a model. default_model answers
    # "auto"/"default"; model_patterns (globs) list the other names this
    # provider serves exactly. A provider with neither forwards any name
    # unchanged, so its upstream decides (and 404s a model it lacks).
    default_model: str = ""
    model_patterns: tuple[str, ...] = ()
    # True when the registered rates cover every model it serves, cached
    # tokens included (self-hosted vLLM); otherwise prices come per model.
    flat_price: bool = False
    accepts_images: bool = True
    # The provider account its calls go out on, when another entry uses the
    # same one (one key, two default models). Empty: an account of its own.
    shares_account_of: str = ""
    # Whether prompt-cache reads count toward the account's input-token limit.
    limit_counts_cache_reads: bool = True

    @property
    def account(self) -> str:
        """Whose rate limit and Retry-After its calls answer to."""
        return self.shares_account_of or self.provider_id

    @property
    def has_catalog(self) -> bool:
        return bool(self.default_model or self.model_patterns)

    def serves(self, model: str) -> bool:
        if not self.has_catalog:
            return True
        return model == self.default_model or any(fnmatchcase(model, p) for p in self.model_patterns)

    @property
    def cost_per_1m_tokens(self) -> float:
        """Average cost per 1M tokens (for backward compat with routing strategies).

        Uses the average of input and output rates since routing doesn't know
        the token split at selection time.
        """
        return (self.cost_per_1m_input + self.cost_per_1m_output) / 2


class LoadBalancingStrategy(Protocol):

    async def select(self, providers: list[ProviderHealth], request: object = None) -> ProviderHealth | None:
        ...


class RoundRobin:

    def __init__(self):
        self._cycle = None
        self._last_providers = None

    async def select(self, providers: list[ProviderHealth], request: object = None) -> ProviderHealth | None:
        healthy = [p for p in providers if p.status == "HEALTHY"]
        if not healthy:
            return None
        healthy_ids = [p.provider_id for p in healthy]
        if self._last_providers != healthy_ids:
            self._cycle = cycle(healthy)
            self._last_providers = healthy_ids
        return next(self._cycle)


class LeastConnections:

    async def select(self, providers: list[ProviderHealth], request: object = None) -> ProviderHealth | None:
        healthy = [p for p in providers if p.status == "HEALTHY"]
        if not healthy:
            return None
        return min(healthy, key=lambda p: p.in_flight)


class Weighted:

    async def select(self, providers: list[ProviderHealth], request: object = None) -> ProviderHealth | None:
        healthy = [p for p in providers if p.status == "HEALTHY"]
        if not healthy:
            return None
        weights = [p.weight for p in healthy]
        return random.choices(healthy, weights=weights, k=1)[0]


class LatencyAware:

    def __init__(self, alpha: float = None):
        self._alpha = alpha or settings.ewma_alpha

    async def select(self, providers: list[ProviderHealth], request: object = None) -> ProviderHealth | None:
        healthy = [p for p in providers if p.status == "HEALTHY"]
        if not healthy:
            return None
        if all(p.ewma_latency == 0.0 for p in healthy):
            return random.choice(healthy)
        return min(healthy, key=lambda p: p.ewma_latency)

    def update_latency(self, provider: ProviderHealth, latency_ms: float):
        provider.ewma_latency = (
            self._alpha * latency_ms + (1 - self._alpha) * provider.ewma_latency
        )
        provider.last_latency_ms = latency_ms


class CostAware:

    async def select(self, providers: list[ProviderHealth], request: object = None) -> ProviderHealth | None:
        healthy = [p for p in providers if p.status == "HEALTHY"]
        if not healthy:
            return None
        return min(healthy, key=lambda p: p.cost_per_1m_tokens)


COMPLEXITY_KEYWORDS = {
    "complex": [
        "analyze", "reasoning", "chain of thought", "step by step",
        "explain why", "design", "architect", "implement", "debug",
        "optimize", "refactor", "compare and contrast", "evaluate",
        "derive", "prove", "synthesize", "multi-step", "plan",
        "strategy", "algorithm", "complex", "nuanced", "critical thinking",
        "write code", "write a function", "write a class", "write a script",
        "code review", "system design", "trade-off", "tradeoff",
    ],
    "simple": [
        "hi", "hello", "hey", "thanks", "thank you", "ok", "yes", "no",
        "what is", "define", "list", "summarize", "translate", "count",
        "format", "extract", "classify", "label", "sentiment",
        "what time", "what date", "how many", "calculate", "convert",
    ],
}

# Every keyword, found in one pass. Looked for ahead of each word's start, so that one inside another
# ("design" in "system design") is found too.
_KEYWORD = re.compile(r"\b(?=(" + "|".join(re.escape(keyword) for keywords in COMPLEXITY_KEYWORDS.values()
                                           for keyword in keywords) + r")\b)")
# How much of a prompt the keywords are looked for in. The search runs on the event loop, up to 0.2 ms for
# 1,000 characters: over the whole of a 28 MiB prompt it held every tenant's calls for 10 s and more (SEC-R1).
CLASSIFIED_CHARS = 64 * 1024


def classified_text(request) -> tuple[str, int]:
    """What the classifier reads of the request's prompt, and the length of all of it.

    The whole of a prompt of up to CLASSIFIED_CHARS. Of a longer one half
    that from its beginning, where the instructions are, and half from its
    end, where the question usually is.
    """
    prompt = " ".join(message_text(m) for m in request.messages)
    if len(prompt) <= CLASSIFIED_CHARS:
        return prompt, len(prompt)
    half = CLASSIFIED_CHARS // 2
    return f"{prompt[:half]} {prompt[-half:]}", len(prompt)


def heuristic_complexity(text: str, prompt_len: int, request: object) -> tuple[str, float]:
    """Keyword + signal based classification of what classified_text() gave. Returns (complexity, confidence)."""
    found = {match[1] for match in _KEYWORD.finditer(text.lower())}
    complex_score = len(found.intersection(COMPLEXITY_KEYWORDS["complex"]))
    simple_score = len(found.intersection(COMPLEXITY_KEYWORDS["simple"]))

    output_cap = getattr(request, "output_cap", None) or getattr(request, "max_tokens", None)
    if isinstance(output_cap, int) and output_cap > 2000:
        complex_score += 2

    if prompt_len > 2000:
        complex_score += 2
    elif prompt_len > 500:
        complex_score += 1
    elif prompt_len < 100:
        simple_score += 1

    # High confidence cases
    if complex_score >= 3 and simple_score == 0:
        return "complex", 0.9
    if simple_score >= 2 and complex_score == 0:
        return "simple", 0.9
    if complex_score >= 4:
        return "complex", 0.85
    if simple_score >= 3 and complex_score <= 1:
        return "simple", 0.80

    # Low confidence: needs the LLM
    if complex_score >= 3:
        return "complex", 0.5
    if simple_score >= 2:
        return "simple", 0.5
    return "medium", 0.4


class IntelligenceAware:

    COMPLEX_THRESHOLD = 3
    SIMPLE_THRESHOLD = 2

    def __init__(self, classifier=None):
        self._classifier = classifier

    async def classify_complexity(self, request: object) -> tuple[str, str]:
        """Returns (complexity, source) where source is 'heuristic', 'cache', or 'llm'."""
        if self._classifier is None:
            if request is None or not hasattr(request, "messages"):
                return "medium", "heuristic"
            complexity, _ = heuristic_complexity(*classified_text(request), request)
            return complexity, "heuristic"
        complexity, confidence, source = await self._classifier.classify(request)
        return complexity, source

    async def select(self, providers: list[ProviderHealth], request: object = None, *,
                     complexity: str | None = None) -> ProviderHealth | None:
        """The provider for `request`: the first tier tier_order(complexity) names that has one.

        `complexity` is the classifier's verdict when the caller already has
        it (the route classifies once, on the prompt as the caller sent it);
        without it the request is classified here.
        """
        healthy = [p for p in providers if p.status == "HEALTHY"]
        if not healthy:
            return None

        if complexity is None:
            complexity, source = await self.classify_complexity(request)
            # No prompt text here: the logs carry no tenant content (package 9's rule), at any level.
            logger.debug("IntelligenceAware: complexity=%s source=%s", complexity, source)

        for tier in tier_order(complexity):
            tier_providers = [p for p in healthy if p.tier == tier]
            if tier_providers:
                if tier == "premium":
                    return max(tier_providers, key=lambda p: p.weight)
                elif tier == "cheap":
                    return min(tier_providers, key=lambda p: p.cost_per_1m_tokens)
                else:
                    return min(tier_providers, key=lambda p: p.in_flight)

        return min(healthy, key=lambda p: p.in_flight)

    @staticmethod
    def failover_order(providers: list[ProviderHealth], complexity: str) -> list[ProviderHealth]:
        """Where to go after the first pick: the tiers in the order tier_order(complexity) gives, cheapest first in each.

        Registration order used to decide, so a simple prompt whose cheap
        provider failed went to the premium one whenever it was registered
        first, past a cheaper cheap or standard one (RR-5).
        """
        rank = {tier: place for place, tier in enumerate(tier_order(complexity))}
        return sorted(providers, key=lambda p: (rank.get(p.tier, len(rank)), p.cost_per_1m_tokens))


def tier_order(complexity: str) -> tuple[str, ...]:
    """The tiers a prompt of this complexity prefers, best first.

    A "medium" prompt goes to the tier INFERROUTE_ROUTING_MEDIUM_TIER names
    first, then to the others in the order medium always had (standard,
    premium, cheap). It always started at standard, which the shipped Claude
    pair lacks, so medium prompts went to premium (RR-5).
    """
    if complexity == "simple":
        return ("cheap", "standard", "premium")
    if complexity == "complex":
        return ("premium", "standard", "cheap")
    medium = settings.routing_medium_tier
    return (medium, *(tier for tier in ("standard", "premium", "cheap") if tier != medium))


STRATEGY_MAP = {
    "round_robin": RoundRobin,
    "least_connections": LeastConnections,
    "weighted": Weighted,
    "latency_aware": LatencyAware,
    "cost_aware": CostAware,
    "intelligence_aware": IntelligenceAware,
}


def create_strategy(name: str) -> LoadBalancingStrategy:
    cls = STRATEGY_MAP.get(name)
    if cls is None:
        raise ValueError(
            f"Unknown strategy: {name}. Available: {list(STRATEGY_MAP.keys())}"
        )
    return cls()
