"""A call that asks OpenAI for a web search has a fee beside its tokens, and the gateway knows no price for it (MONEY-R5-1).

Its reply used to say "priced", at the price of its tokens alone. Its cost is unknown, as for a model with
no price: a capped tenant is refused before anything is sent, and any other is served and told so.
"""
import json

import httpx
import pytest

from app.adapters.anthropic import AnthropicAdapter
from app.adapters.openai import OpenAIAdapter
from app.budget.estimate import UnpricedSearch, attempt_bound_usd
from app.gateway.models import InferRouteRequest
from app.gateway.routes import COST_STATUS_HEADER
from app.main import app
from tests.adapters.anthropic_fake import FakeAnthropic
from tests.gateway.test_budget_routes import capped_tenant
from tests.gateway.test_citations import FIRST, Search
from tests.gateway.test_true_charges import uncapped_tenant

SEARCH = {"model": "gpt-4o", "max_tokens": 100, "web_search_options": {}}


def _openai(harness, upstream, *, openai_fields: bool = True) -> OpenAIAdapter:
    adapter = OpenAIAdapter("https://api.openai.test/v1", "sk-test", openai_fields=openai_fields,
                            transport=httpx.MockTransport(upstream))
    harness.providers(openai=("gpt-4o", ("gpt-*",), adapter))
    return adapter


def _last_chunk(response) -> dict:
    return json.loads([line for line in response.text.splitlines() if line.startswith("data: {")][-1][6:])


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_a_capped_tenants_search_is_refused_before_it_is_sent_and_told_why(harness, stream):
    search = Search(FIRST)
    _openai(harness, search)
    key = await capped_tenant(harness, monthly_usd=5.0)
    r = await harness.chat(key, **SEARCH, stream=stream)
    error = r.json()["error"]
    assert (r.status_code, error["code"], error["param"]) == (400, "model_price_unknown", "web_search_options")
    assert "Leave out web_search_options" in error["message"]
    assert search.calls == 0
    plain = await harness.chat(key, model="gpt-4o", max_tokens=100)  # the same model without a search has a price
    assert plain.status_code == 200 and plain.json()["cost_usd"] > 0
    assert plain.json()["x_routing"]["cost_status"] == "priced"


@pytest.mark.asyncio
async def test_a_search_of_a_tenant_without_a_cap_is_served_at_an_unknown_cost(harness):
    _openai(harness, Search(FIRST))
    r = await harness.chat(await uncapped_tenant(harness), **SEARCH)
    assert r.status_code == 200, r.text
    assert (r.json()["cost_usd"], r.json()["x_routing"]["cost_status"]) == (None, "unknown")
    assert r.headers[COST_STATUS_HEADER] == "unknown"
    [row] = harness.usage_rows
    assert (row["cost_usd"], row["cost_status"], row["input_tokens"]) == (None, "unknown", 20)


@pytest.mark.asyncio
async def test_a_searching_stream_says_so_before_its_first_byte_and_at_its_end(harness):
    _openai(harness, Search(FIRST))
    r = await harness.chat(await uncapped_tenant(harness), **SEARCH, stream=True,
                           stream_options={"include_usage": True})
    assert r.status_code == 200 and r.headers[COST_STATUS_HEADER] == "unknown"
    assert _last_chunk(r)["x_routing"]["cost_status"] == "unknown"
    assert [(row["cost_usd"], row["cost_status"]) for row in harness.usage_rows] == [(None, "unknown")]


@pytest.mark.asyncio
@pytest.mark.parametrize("asked,cost", [({}, "estimated"), ({"web_search_options": {}}, "unknown")])
async def test_a_stream_that_breaks_off_is_estimated_only_without_a_search(harness, asked, cost):
    chunk = {"id": "c1", "model": "gpt-4o", "choices": [{"index": 0, "delta": {"content": "Sun"}, "finish_reason": None}]}
    _openai(harness, lambda request: httpx.Response(
        200, headers={"content-type": "text/event-stream"}, content=f"data: {json.dumps(chunk)}\n\n".encode()))
    await harness.chat(await uncapped_tenant(harness), model="gpt-4o", max_tokens=100, stream=True, **asked)
    [row] = harness.usage_rows
    assert row["cost_status"] == cost and (row["cost_usd"] is None) is (cost == "unknown")


@pytest.mark.asyncio
async def test_a_provider_that_runs_no_search_keeps_its_price(harness):
    # It refuses the field, so no fee can arise: a capped tenant hears that, not that a price is missing.
    search = Search()
    _openai(harness, search, openai_fields=False)
    r = await harness.chat(await capped_tenant(harness, monthly_usd=5.0), **SEARCH)
    assert (r.status_code, r.json()["error"]["param"]) == (400, "web_search_options")
    assert r.json()["error"]["code"] != "model_price_unknown" and search.calls == 0


def test_the_bound_of_a_search_is_unknown_only_where_one_can_run(harness):
    asked = InferRouteRequest.model_validate({"messages": [{"role": "user", "content": "hi"}], **SEARCH})
    sizes = {"bytes_per_token": 4.0, "tokens_per_image": 0, "assumed_output_tokens": 100}

    def bound(adapter, model: str, request=asked) -> float:
        harness.providers(one=(model, ("*",), adapter))
        [provider] = app.state.registry.get_all()
        return attempt_bound_usd(request, provider, model, **sizes)

    openai = OpenAIAdapter("https://api.openai.test/v1", "sk-test", openai_fields=True)
    with pytest.raises(UnpricedSearch, match="web search of 'gpt-4o'") as raised:
        bound(openai, "gpt-4o")
    assert (raised.value.model, raised.value.provider_id) == ("gpt-4o", "one")
    assert bound(openai, "gpt-4o", asked.model_copy(update={"web_search_options": None})) > 0
    assert bound(OpenAIAdapter("https://groq.test/v1", "k"), "gpt-4o") > 0
    claude = AnthropicAdapter("https://api.anthropic.test/v1", "k", http_client=FakeAnthropic().http_client())
    assert bound(claude, "claude-sonnet-5-5") > 0
