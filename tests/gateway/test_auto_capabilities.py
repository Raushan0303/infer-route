""""auto" chooses only among providers whose model can do what the request needs (G10).

The gateway picks the model for "auto", so it must not pick one that would
ignore the request's tools or JSON schema: a self-hosted model with no tool
parser answers in text, or fails and costs a round trip. A named model is
the caller's choice and is not filtered.
"""
import pytest

from app.gateway.models import InferRouteRequest
from app.main import app
from app.routing import model_catalog
from app.routing.config_registry import RoutingConfig, RoutingTarget
from app.routing.model_catalog import Capabilities, ModelSpec
from app.routing.provider_registry import ProviderRegistry
from app.routing.routing_service import RouteInputs, RoutingService
from tests.gateway.app_harness import FakeAdapter

TOOLS = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]
SCHEMA = {"type": "json_schema", "json_schema": {"name": "a", "schema": {
    "type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"], "additionalProperties": False}}}


def _providers(harness, **defaults) -> dict[str, FakeAdapter]:
    adapters = {pid: FakeAdapter() for pid in defaults}
    harness.providers(**{pid: (model, (), adapters[pid]) for pid, model in defaults.items()})
    harness.open_mode()
    return adapters


@pytest.mark.asyncio
@pytest.mark.parametrize("fields", [{"tools": TOOLS}, {"response_format": SCHEMA}])
async def test_auto_never_sends_tools_or_a_schema_to_a_model_not_known_to_take_them(harness, fields):
    adapters = _providers(harness, vllm="qwen-local", groq="llama-3.3-70b-versatile", anthropic="claude-sonnet-5-5")
    for _ in range(4):  # round robin would reach every provider
        assert (await harness.chat(model="auto", **fields)).status_code == 200
    assert not adapters["vllm"].requests
    if "response_format" in fields:  # Groq's llama takes tools; whether it enforces a schema is not known
        assert not adapters["groq"].requests
    assert len(adapters["anthropic"].requests) + len(adapters["groq"].requests) == 4


@pytest.mark.asyncio
async def test_with_no_model_known_to_take_tools_auto_tries_the_ones_that_may(harness):
    adapters = _providers(harness, vllm="qwen-local")
    assert (await harness.chat(model="auto", tools=TOOLS)).status_code == 200
    assert adapters["vllm"].requests


@pytest.mark.asyncio
async def test_a_model_known_not_to_take_tools_is_never_chosen_and_none_left_is_a_400(harness, monkeypatch):
    monkeypatch.setitem(model_catalog.MODEL_SPECS, "text-only-1",
                        ModelSpec(None, None, Capabilities(tools=False, json_schema=False, vision=False)))
    adapters = _providers(harness, local="text-only-1")
    r = await harness.chat(model="auto", tools=TOOLS)
    assert r.status_code == 400 and r.json()["error"]["param"] == "tools"
    assert not adapters["local"].requests


@pytest.mark.asyncio
async def test_a_named_model_is_not_filtered(harness):
    adapters = _providers(harness, vllm="qwen-local", anthropic="claude-sonnet-5-5")
    assert (await harness.chat(model="qwen-local", tools=TOOLS)).status_code == 200
    assert adapters["vllm"].requests


@pytest.mark.asyncio
async def test_a_plain_request_may_go_anywhere(harness):
    adapters = _providers(harness, vllm="qwen-local", anthropic="claude-sonnet-5-5")
    for _ in range(4):
        await harness.chat(model="auto")
    assert adapters["vllm"].requests and adapters["anthropic"].requests


class _OneConfig:
    """A tenant routing config that lists the self-hosted model first."""

    def __init__(self, config):
        self._config = config

    async def get(self, tenant_id, config_id):
        return self._config


@pytest.mark.asyncio
async def test_a_tenant_routing_config_cannot_send_tools_to_a_model_not_known_to_take_them(harness):
    _providers(harness, vllm="qwen-local", anthropic="claude-sonnet-5-5")
    config = RoutingConfig(config_id="cfg", tenant_id="acme", targets=[
        RoutingTarget(provider="vllm", model="qwen-local", tier="cheap", weight=10.0),
        RoutingTarget(provider="anthropic", model="claude-sonnet-5-5")])
    service = RoutingService(app.state.registry, config_registry=_OneConfig(config))
    request = InferRouteRequest.model_validate({"model": "auto", "tools": TOOLS,
                                                "messages": [{"role": "user", "content": "hi"}]})
    config = await service.resolve_config("acme", "cfg")  # the route looks it up once and hands it on
    plan = await service.plan(request, extra_headers={"x-tenant-id": "acme"}, inputs=RouteInputs(config=config))
    assert [p.provider_id for p in plan.providers] == ["anthropic"]


@pytest.mark.asyncio
async def test_the_tier_rule_picks_among_the_providers_that_can_take_the_tools():
    # The production order (app/main.py): premium Claude, then cheap Claude,
    # then a cost-0 self-hosted model. A simple request picks the cheapest
    # cheap-tier provider; with tools that has to be the cheap Claude model,
    # not the self-hosted one (filtered out) and not the premium one.
    registry = ProviderRegistry(strategy_name="intelligence_aware")
    registry.register("anthropic", object(), base_url="", cost_per_1m_input=2.0, cost_per_1m_output=10.0,
                      tier="premium", default_model="claude-sonnet-5-5", model_patterns=("claude-*",))
    registry.register("anthropic-cheap", object(), base_url="", cost_per_1m_input=1.0, cost_per_1m_output=5.0,
                      tier="cheap", default_model="claude-haiku-5-5", model_patterns=("claude-*",))
    registry.register("vllm", object(), base_url="", tier="cheap", default_model="qwen-local", flat_price=True)
    service = RoutingService(registry)
    simple = {"model": "auto", "messages": [{"role": "user", "content": "hi"}]}

    plain = await service.plan(InferRouteRequest.model_validate(simple))
    with_tools = await service.plan(InferRouteRequest.model_validate({**simple, "tools": TOOLS}))

    assert plain.providers[0].provider_id == "vllm"
    assert [p.provider_id for p in with_tools.providers] == ["anthropic-cheap", "anthropic"]
