"""A dated snapshot is billed only at a price someone published for it.

Round 1 (MS-18): any date after a family's name took the family's price, so
gpt-4o-2024-05-13 was billed at gpt-4o's rates. Now a snapshot the table
does not list has an unknown cost: null to the caller, NULL in usage_log,
and a capped tenant may not pin it.
"""
import pytest

from app.auth.keys import Limits
from tests.gateway.app_harness import FakeAdapter, reply

GPT_4O = ("gpt-4o", ("gpt-4o*",))


@pytest.mark.asyncio
async def test_a_call_answered_by_a_snapshot_nobody_priced_reports_an_unknown_cost(harness):
    harness.providers(openai=(*GPT_4O, FakeAdapter(reply(model="gpt-4o-2024-05-13", provider="openai"))))
    r = await harness.chat(model="gpt-4o-2024-05-13", max_tokens=100)
    assert r.status_code == 200, r.text
    assert (r.json()["cost_usd"], r.json()["x_routing"]["cost_status"]) == (None, "unknown")
    [row] = harness.usage_rows
    assert (row["cost_usd"], row["cost_status"]) == (None, "unknown")


@pytest.mark.asyncio
async def test_a_listed_snapshot_answering_for_its_family_is_billed_as_the_family(harness):
    # OpenAI answers "gpt-4o" with the snapshot that served it.
    harness.providers(openai=(*GPT_4O, FakeAdapter(reply(model="gpt-4o-2024-08-06", provider="openai"))))
    r = await harness.chat(model="gpt-4o", max_tokens=100)
    assert r.json()["x_routing"]["cost_status"] == "priced"
    assert r.json()["cost_usd"] == pytest.approx((1000 * 2.50 + 200 * 10.00) / 1e6)


@pytest.mark.asyncio
async def test_a_capped_tenant_may_not_pin_a_snapshot_nobody_priced(harness):
    adapter = FakeAdapter(reply(model="gpt-4o-2024-05-13", provider="openai"))
    harness.providers(openai=(*GPT_4O, adapter))
    harness.keys_mode()
    harness.budgets()
    await harness.keys.set_tenant_limits("acme", Limits(monthly_usd=5.0))
    key = await harness.issue("acme")
    r = await harness.chat(key, model="gpt-4o-2024-05-13", max_tokens=100)
    assert (r.status_code, r.json()["error"]["code"]) == (400, "model_price_unknown")
    assert adapter.requests == []
