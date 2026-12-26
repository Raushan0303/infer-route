""""auto" picks a tier by the classifier's verdict, once, and says which tier answered (RR-5).

The only eval (benchmarks/results/routing_quality.json) found "auto" sent
98.6% of GSM8K and MMLU questions to Sonnet and saved nothing: a "medium"
prompt went to standard, then premium, and the shipped Claude pair has no
standard tier. Failover then followed registration order, the reply named
the tier the classifier wanted rather than the one that answered, and the
classifier ran twice per request.
"""
import pytest
from pydantic import ValidationError

from app.core.config import Settings, settings
from app.gateway.models import InferRouteRequest
from app.routing.provider_registry import ProviderRegistry
from app.routing.routing_service import RouteInputs, RoutingService
from app.routing.strategies import IntelligenceAware, tier_order
from tests.gateway.app_harness import FakeAdapter, reply
from tests.gateway.test_streaming import sse_data

# A GSM8K item as benchmarks/routing_quality.py sends it: the heuristic calls it "medium".
GSM8K = ("Solve the problem. Show brief working, then end with a final line 'Answer: <number>'.\n\n"
         "Problem: Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes "
         "muffins for her friends every day with four. She sells the remainder at the farmers' market daily "
         "for $2 per fresh duck egg. How much in dollars does she make every day at the farmers' market?")


def _request(text: str) -> InferRouteRequest:
    return InferRouteRequest.model_validate({"model": "auto", "messages": [{"role": "user", "content": text}]})


def _claude_pair(strategy=None) -> tuple[ProviderRegistry, FakeAdapter, FakeAdapter]:
    """The production pair (app/main.py): Sonnet as premium, registered first, and Haiku as cheap."""
    registry = ProviderRegistry(strategy=strategy or IntelligenceAware())
    sonnet = FakeAdapter(reply(model="claude-sonnet-5-5", provider="anthropic"))
    haiku = FakeAdapter(reply(model="claude-haiku-5-5", provider="anthropic-cheap"))
    registry.register("anthropic", sonnet, base_url="", cost_per_1m_input=2.0, cost_per_1m_output=10.0,
                      tier="premium", default_model="claude-sonnet-5-5", model_patterns=("claude-*",))
    registry.register("anthropic-cheap", haiku, base_url="", cost_per_1m_input=0.1, cost_per_1m_output=0.5,
                      tier="cheap", default_model="claude-haiku-5-5", model_patterns=("claude-*",))
    return registry, sonnet, haiku


def _ids(plan) -> list[str]:
    return [p.provider_id for p in plan.providers]


@pytest.mark.asyncio
async def test_a_medium_prompt_goes_to_the_cheap_tier_by_default():
    registry, _, _ = _claude_pair()
    complexity, _ = await IntelligenceAware().classify_complexity(_request(GSM8K))
    assert complexity == "medium"
    plan = await RoutingService(registry).plan(_request(GSM8K))
    assert _ids(plan) == ["anthropic-cheap", "anthropic"]


@pytest.mark.asyncio
async def test_the_medium_tier_is_a_setting(monkeypatch):
    monkeypatch.setattr(settings, "routing_medium_tier", "premium")
    registry, _, _ = _claude_pair()
    assert _ids(await RoutingService(registry).plan(_request(GSM8K))) == ["anthropic", "anthropic-cheap"]


def test_the_medium_tier_setting_takes_only_a_tier(monkeypatch):
    monkeypatch.setenv("INFERROUTE_ROUTING_MEDIUM_TIER", "gold")
    with pytest.raises(ValidationError):
        Settings()


@pytest.mark.parametrize("medium,order", [
    ("cheap", ("cheap", "standard", "premium")),
    ("standard", ("standard", "premium", "cheap")),  # what medium always did
    ("premium", ("premium", "standard", "cheap")),
])
def test_medium_starts_at_its_tier_then_climbs(monkeypatch, medium, order):
    monkeypatch.setattr(settings, "routing_medium_tier", medium)
    assert tier_order("medium") == order
    assert tier_order("simple") == ("cheap", "standard", "premium")
    assert tier_order("complex") == ("premium", "standard", "cheap")


def _four_tiers() -> ProviderRegistry:
    """Premium registered first, a dearer cheap provider before the cheapest one."""
    registry = ProviderRegistry(strategy=IntelligenceAware())
    for provider_id, tier, rate in (("premium", "premium", 2.0), ("standard", "standard", 0.6),
                                    ("cheap-dear", "cheap", 0.3), ("cheap-best", "cheap", 0.1)):
        registry.register(provider_id, FakeAdapter(), base_url="", cost_per_1m_input=rate, cost_per_1m_output=rate,
                          tier=tier, default_model=f"model-{provider_id}")
    return registry


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt,order", [
    ("hi", ["cheap-best", "cheap-dear", "standard", "premium"]),
    ("Design and implement a distributed system with chain of thought reasoning. Analyze trade-offs and "
     "optimize the algorithm. Write code for the system.", ["premium", "standard", "cheap-best", "cheap-dear"]),
])
async def test_failover_follows_the_tiers_then_the_price(prompt, order):
    # At 720cead a simple prompt failed over from cheap-best to premium, the first registered.
    assert _ids(await RoutingService(_four_tiers()).plan(_request(prompt))) == order


class CountingClassifier:
    """Calls the prompt "medium" and counts each call, with the text it was given."""

    def __init__(self):
        self.prompts: list[str] = []

    async def classify(self, request):
        self.prompts.append(" ".join(str(m.content) for m in request.messages))
        return "medium", 0.4, "heuristic"


@pytest.mark.asyncio
async def test_the_router_uses_a_verdict_it_is_given_and_does_not_classify_again():
    classifier = CountingClassifier()
    registry, _, _ = _claude_pair(IntelligenceAware(classifier=classifier))
    plan = await RoutingService(registry).plan(_request("hi"), inputs=RouteInputs(complexity="complex"))
    assert _ids(plan) == ["anthropic", "anthropic-cheap"] and classifier.prompts == []


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_a_chat_call_is_classified_once(harness, stream):
    classifier = CountingClassifier()
    registry, _, _ = _claude_pair(IntelligenceAware(classifier=classifier))
    harness.set_state(registry=registry, routing_service=RoutingService(registry))
    harness.open_mode()
    r = await harness.chat(model="auto", stream=stream)
    assert r.status_code == 200, r.text
    assert len(classifier.prompts) == 1


@pytest.mark.asyncio
async def test_the_reply_names_the_tier_that_answered(harness):
    registry, sonnet, haiku = _claude_pair()
    harness.set_state(registry=registry, routing_service=RoutingService(registry))
    harness.open_mode()
    registry.mark_unhealthy("anthropic-cheap")  # a medium prompt wanted cheap; premium answers
    routing = (await harness.chat(model="auto", messages=[{"role": "user", "content": GSM8K}])).json()["x_routing"]
    assert (routing["provider"], routing["complexity"], routing["tier"]) == ("anthropic", "medium", "premium")


@pytest.mark.asyncio
async def test_a_streamed_reply_names_its_verdict_and_the_tier_that_answered(harness):
    registry, _, _ = _claude_pair()
    harness.set_state(registry=registry, routing_service=RoutingService(registry))
    harness.open_mode()
    r = await harness.chat(model="auto", stream=True, stream_options={"include_usage": True},
                           messages=[{"role": "user", "content": GSM8K}])
    *_, usage_chunk, _done = sse_data(r.text)
    routing = usage_chunk["x_routing"]
    assert (routing["provider"], routing["complexity"], routing["tier"]) == ("anthropic-cheap", "medium", "cheap")


@pytest.mark.asyncio
async def test_a_pinned_model_reports_no_verdict_and_no_tier(harness):
    registry, _, _ = _claude_pair()
    harness.set_state(registry=registry, routing_service=RoutingService(registry))
    harness.open_mode()
    routing = (await harness.chat(model="claude-haiku-5-5")).json()["x_routing"]
    assert (routing["complexity"], routing["tier"]) == (None, None)
