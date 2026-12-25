"""A reply the provider finished and billed, but the caller must not get, is paid for once.

It broke a strict schema the caller sent (the gateway checks the keywords
Claude's grammar does not enforce), or the API stopped it with
schema_enforcement_failed. Either way the provider billed it. The request is
charged its reported usage against the budget and the token quota, and
leaves a usage row; it is not sent to another provider, which would bill
again; and the error names the broken rule, never the discarded answer.
The real AnthropicAdapter on the real SDK, with canned replies.
"""
import json

import pytest

from app.adapters.anthropic import AnthropicAdapter
from app.auth.keys import Limits
from app.budget.ledger import to_nanos
from app.gateway.tenancy import tenant_id_for_name
from app.main import app
from tests.adapters.anthropic_fake import FakeAnthropic, message, text
from tests.gateway.test_budget_routes import month_ledger

SONNET = "claude-sonnet-5-5"
BILLED = {"input_tokens": 2000, "output_tokens": 900}
ANSWER = "The capital of Australia is Canberra, chosen as a compromise between Sydney and Melbourne."
STRICT = {"type": "json_schema", "json_schema": {"name": "answer", "strict": True, "schema": {
    "type": "object", "properties": {"answer": {"type": "string", "maxLength": 10}},
    "required": ["answer"], "additionalProperties": False}}}

BROKE_THE_SCHEMA = message(text(json.dumps({"answer": ANSWER})), usage=BILLED)
STOPPED_BY_THE_API = message(text('{"answer": "The capital of Austr'), usage=BILLED,
                             stop_reason="schema_enforcement_failed")


def _adapter(fake: FakeAnthropic, provider_id: str) -> AnthropicAdapter:
    return AnthropicAdapter(base_url="https://api.anthropic.test/v1", api_key="sk-ant-test",
                            provider_id=provider_id, http_client=fake.http_client(), model=SONNET,
                            refusal_fallbacks=False)


async def _capped_tenant_with_a_token_quota(harness) -> str:
    harness.keys_mode()
    harness.budgets()
    harness.quotas()
    await harness.keys.set_tenant_limits("acme", Limits(monthly_usd=5.0, daily_tokens=100_000))
    return await harness.issue("acme")


@pytest.mark.asyncio
@pytest.mark.parametrize("reply, code", [(BROKE_THE_SCHEMA, "schema_validation_failed"),
                                         (STOPPED_BY_THE_API, "schema_enforcement_failed")])
async def test_an_unusable_reply_is_charged_and_logged_once_and_never_sent_elsewhere(harness, reply, code):
    first, second = FakeAnthropic(reply), FakeAnthropic(reply)
    harness.providers(anthropic=(SONNET, ("claude-*",), _adapter(first, "anthropic")),
                      anthropic_eu=(SONNET, ("claude-*",), _adapter(second, "anthropic_eu")))
    key = await _capped_tenant_with_a_token_quota(harness)

    r = await harness.chat(key, model=SONNET, max_tokens=1000, response_format=STRICT)

    # Retryable: the model, asked again, can meet the schema; the caller decides whether to pay for that.
    assert r.status_code == 502
    error = r.json()["error"]
    assert (error["type"], error["code"], error["provider"]) == ("server_error", code, "anthropic")
    assert "billed" in error["message"] and "Canberra" not in r.text
    # Changed on purpose: the request went on to the second provider, which billed a second reply.
    assert (len(first.requests), len(second.requests)) == (1, 0)

    # Booked as the call it was: priced from its usage, in the row, the budget and the quota.
    (row,) = harness.usage_rows
    assert (row["routing_decision"], row["provider"], row["model"], row.get("finish_reason")) == (
        "attempt:unusable", "anthropic", SONNET, None)
    assert (row["input_tokens"], row["output_tokens"], row["cost_status"]) == (2000, 900, "priced")
    assert row["cost_usd"] > 0
    assert await month_ledger(harness) == (to_nanos(row["cost_usd"]), 0)
    assert await app.state.quota_enforcer.used(tenant_id_for_name("acme")) == (2900, 2900)
