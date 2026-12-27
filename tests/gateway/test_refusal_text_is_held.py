"""Through the app: text in any field that goes to the provider is held against the cap (MONEY-N1).

The provider here bills what a real one would: a token for every 4.5 bytes
of the body it was sent.
"""
import asyncio
import json

import httpx
import pytest

from app.adapters.openai import OpenAIAdapter
from app.auth.keys import Limits
from app.budget.ledger import budget_scopes
from app.gateway.tenancy import tenant_id_for_name

CAP_USD = 0.10
TEXT = "lorem ipsum dolor " * 20_000  # 360 KB: 80,000 tokens at 4.5 bytes each, $0.16 of gpt-4.1 input


def billing_by_the_byte(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json={
        "id": "c", "model": "gpt-4.1",
        "usage": {"prompt_tokens": int(len(request.content) / 4.5), "completion_tokens": 5},
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}]})


@pytest.mark.asyncio
@pytest.mark.parametrize("fields", [
    {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": TEXT},
                  {"role": "user", "content": "go on"}]},
    {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": None, "refusal": TEXT},
                  {"role": "user", "content": "go on"}]},
    {"messages": [{"role": "user", "content": "q"}], "prediction": {"type": "content", "content": TEXT}},
], ids=["content", "refusal", "prediction"])
async def test_a_burst_with_text_in_any_field_cannot_overspend_a_cap(harness, fields):
    adapter = OpenAIAdapter("http://openai.test/v1", "k", provider_id="openai", openai_fields=True,
                            output_cap_field="max_completion_tokens", default_max_tokens=16384,
                            transport=httpx.MockTransport(billing_by_the_byte))
    harness.providers(openai=("gpt-4.1", ("gpt-*",), adapter))
    harness.keys_mode()
    ledger = harness.budgets()
    await harness.keys.set_tenant_limits("acme", Limits(monthly_usd=CAP_USD))
    key = await harness.issue("acme")

    replies = await asyncio.gather(*(harness.chat(key, model="gpt-4.1", max_tokens=20, seed=number, **fields)
                                     for number in range(5)))

    month = budget_scopes(tenant_id_for_name("acme"), None, tenant_monthly_usd=CAP_USD, tenant_daily_usd=None)[:1]
    [balance] = await ledger.balances(month)
    assert [reply.status_code for reply in replies] == [402] * 5
    assert balance.spent_usd == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("openai_fields,passed", [(True, 1), (False, 5)], ids=["openai", "not sent elsewhere"])
async def test_a_prediction_is_held_at_the_output_rate(harness, openai_fields, passed):
    """OpenAI bills what the answer did not use of it as output, at worst on top of the output cap (MONEY-R2)."""
    words = "a " * 5_000

    async def slow_and_unused(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.2)  # all five are in flight together
        rejected = 5_000 if "prediction" in json.loads(request.content) else 0
        return httpx.Response(200, json={
            "id": "c", "model": "gpt-4.1", "usage": {"prompt_tokens": 10, "completion_tokens": 5 + rejected},
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}]})

    adapter = OpenAIAdapter("http://openai.test/v1", "k", provider_id="openai", openai_fields=openai_fields,
                            transport=httpx.MockTransport(slow_and_unused))
    harness.providers(openai=("gpt-4.1", ("gpt-*",), adapter))
    harness.keys_mode()
    harness.budgets()
    # 10,000 bytes: $0.08 at gpt-4.1's $8 for a million output tokens, and $0.02 as input.
    await harness.keys.set_tenant_limits("acme", Limits(monthly_usd=0.15))
    key = await harness.issue("acme")
    replies = await asyncio.gather(*(harness.chat(key, model="gpt-4.1", max_tokens=20, seed=number, prediction={
        "type": "content", "content": words}) for number in range(5)))
    assert sorted(reply.status_code for reply in replies) == [200] * passed + [402] * (5 - passed)
