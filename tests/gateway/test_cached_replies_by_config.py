"""The exact cache through the assembled app: a reply made under one X-Config-Id is not given to another."""
import dataclasses

import pytest

from app.cache.coalescer import RequestCoalescer
from app.cache.exact_cache import ExactMatchCache
from app.cache.pipeline import CachePipeline
from app.main import app
from app.routing.config_registry import RoutingTarget
from tests.gateway.test_tenant_routing_configs import CFG, _config, _providers, acme  # noqa: F401 - acme is a fixture


@pytest.mark.asyncio
async def test_an_auto_call_gets_the_reply_of_its_own_config(harness, acme):  # noqa: F811
    claude = _config(("anthropic", "claude-sonnet-5-5"))
    gpt = dataclasses.replace(claude, config_id="cfg2", targets=[RoutingTarget("openai", "gpt-4o-mini")])
    adapters = _providers(harness, claude, gpt)
    harness.set_state(cache_pipeline=CachePipeline(ExactMatchCache(harness.redis), None, RequestCoalescer(),
                                                   app.state.routing_service))

    async def ask(headers) -> tuple[str, str]:
        r = await harness.chat(acme, model="auto", headers=headers)
        assert r.status_code == 200, r.text
        return r.json()["model"], r.json()["x_routing"]["cache_status"]

    assert await ask(CFG) == ("claude-sonnet-5-5", "upstream")
    assert await ask({"X-Config-Id": "cfg2"}) == ("gpt-4o-mini", "upstream")  # it was Claude's reply, from the cache
    assert await ask(CFG) == ("claude-sonnet-5-5", "exact")
    assert len(adapters["anthropic"].requests) == len(adapters["openai"].requests) == 1
