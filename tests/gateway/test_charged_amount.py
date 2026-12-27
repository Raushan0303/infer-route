"""Each usage row says what the budget ledger was charged for its call (MONEY-N4).

A ledger Redis lost is rebuilt from usage_log (app/budget/rebuild.py). The
rows' costs were not what the ledger had: a capped tenant's call that got no
answer is charged its bound while its row's cost is NULL, and one whose
stream broke off is charged its whole hold while its row has a floor. After a
rebuild the cap reopened by the difference. So whatever happens to a call,
the rows' charged_usd must add up to the ledger's spend: every test here
compares the two.
"""
import json
from types import SimpleNamespace

import pytest

from app.adapters.errors import ProviderError
from app.adapters.stream_events import TextDelta
from app.auth.authenticator import Principal
from app.auth.keys import Limits
from app.budget.ledger import to_nanos
from app.core.config import settings
from app.gateway import routes, usage_writer
from app.gateway.billing_context import GatewayCall
from app.gateway.models import InferRouteUsage
from app.gateway.tenancy import tenant_id_for_name
from app.main import app
from app.routing.pricing import CallCost, PricedPart, total_cost
from tests.gateway.app_harness import FakeAdapter, reply
from tests.gateway.test_attempt_journal import REAL_LOG_USAGE, UniqueRowsDB, _dead_journal
from tests.gateway.test_budget_routes import month_ledger
from tests.gateway.test_embedding_attempts import _answers, _embeddings_from, _times_out
from tests.gateway.test_gateway_internal_usage import _classified_call
from tests.gateway.test_streaming import broke_off

NO_ANSWER = ProviderError.no_answer("anthropic", "timed out waiting for the provider", model="claude-sonnet-5-5")
CHAT = {"model": "claude-sonnet-5-5", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1000}


async def _key(harness, capped: bool) -> str:
    harness.keys_mode()
    harness.budgets()
    if capped:
        await harness.keys.set_tenant_limits("acme", Limits(monthly_usd=5.0))
    return await harness.issue("acme")


def _charged(harness) -> list:
    return [row["charged_usd"] for row in harness.usage_rows]


async def _assert_the_rows_add_up_to_the_ledger(harness) -> int:
    spent, reserved = await month_ledger(harness)
    assert reserved == 0
    # The ledger rounds a reservation up to the next nano-dollar.
    assert to_nanos(sum(charged or 0 for charged in _charged(harness))) == pytest.approx(spent, abs=1)
    return spent


@pytest.mark.asyncio
@pytest.mark.parametrize("capped", [True, False])
async def test_a_served_call_is_charged_its_cost(harness, capped):
    harness.sonnet(reply(usage=InferRouteUsage(input_tokens=1200, output_tokens=80)))
    r = await harness.chat(await _key(harness, capped), max_tokens=1000)
    assert _charged(harness) == [r.json()["cost_usd"]]
    assert await _assert_the_rows_add_up_to_the_ledger(harness) > 0


@pytest.mark.asyncio
@pytest.mark.parametrize("capped", [True, False])
async def test_a_call_nobody_answered(harness, capped):
    harness.sonnet(NO_ANSWER)
    r = await harness.request("POST", "/v1/chat/completions", key=await _key(harness, capped), json=CHAT)
    assert r.status_code == 504
    [row] = harness.usage_rows
    assert row["cost_usd"] is None  # still unknown: the charge is what the cap needed, not what the call cost
    spent = await _assert_the_rows_add_up_to_the_ledger(harness)
    assert (spent > 0, row["charged_usd"] is not None) == (capped, capped)


@pytest.mark.asyncio
async def test_a_call_nobody_answered_is_charged_the_bound_of_the_provider_that_had_it(harness):
    """The hold covers the dearest candidate; the attempt that got no answer may have been at a cheaper one."""
    class NeverAnswers(FakeAdapter):
        async def complete(self, request, extra_headers=None):
            self.requests.append(request)
            _, reserved = await month_ledger(harness)
            holds.append(reserved)
            raise ProviderError.no_answer(self.provider_id, "timed out", model=self.model)

    holds: list[int] = []
    cheap, dear = NeverAnswers(), NeverAnswers()
    cheap.provider_id, cheap.model, dear.provider_id, dear.model = "openai", "gpt-4o-mini", "anthropic", "claude-opus-5-5"
    harness.providers(openai=(cheap.model, ("gpt-*",), cheap), anthropic=(dear.model, ("claude-*",), dear))
    key = await _key(harness, True)
    for _ in range(2):  # round robin: each provider gets one
        await harness.request("POST", "/v1/chat/completions", key=key, json=CHAT | {"model": "auto"})
    assert len(cheap.requests) == len(dear.requests) == 1
    charged = {row["provider"]: to_nanos(row["charged_usd"]) for row in harness.usage_rows}
    assert 0 < charged["openai"] < charged["anthropic"] <= min(holds)
    await _assert_the_rows_add_up_to_the_ledger(harness)


@pytest.mark.asyncio
@pytest.mark.parametrize("capped", [True, False])
async def test_a_stream_that_broke_off(harness, capped):
    harness.sonnet(broke_off(TextDelta("par")))
    key = await _key(harness, capped)
    await harness.request("POST", "/v1/chat/completions", key=key, json=CHAT | {"stream": True})
    [row] = harness.usage_rows
    assert row["cost_status"] == "estimated"
    assert await _assert_the_rows_add_up_to_the_ledger(harness) > 0
    if capped:
        assert row["charged_usd"] > row["cost_usd"]  # the whole hold; the row's cost is a floor
    else:
        assert row["charged_usd"] == row["cost_usd"]


@pytest.mark.asyncio
@pytest.mark.parametrize("server", [_answers, _times_out], ids=["answered", "timed-out"])
async def test_an_embedding_call(harness, server):
    _embeddings_from(harness, server)
    await harness.request("POST", "/v1/embeddings", key=await _key(harness, True), json={"input": "where is it"})
    assert len(harness.usage_rows) == 1
    assert await _assert_the_rows_add_up_to_the_ledger(harness) > 0


@pytest.mark.asyncio
@pytest.mark.parametrize("counted", [True, False])
async def test_the_gateways_own_call_is_charged_only_when_it_counts_against_the_caps(harness, monkeypatch, counted):
    monkeypatch.setattr(settings, "gateway_internal_counts_against_caps", counted)
    await _classified_call(harness)
    internal = [row for row in harness.usage_rows if row.get("purpose") == "gateway_internal"]
    assert internal and all(row["charged_usd"] == (row["cost_usd"] if counted else 0.0) for row in internal)
    await _assert_the_rows_add_up_to_the_ledger(harness)


@pytest.mark.asyncio
@pytest.mark.parametrize("counted", [True, False])
async def test_the_gateways_own_call_two_models_billed_for(harness, monkeypatch, counted):
    """Its rows said the caps were charged each part's cost while the ledger was charged nothing."""
    monkeypatch.setattr(settings, "gateway_internal_counts_against_caps", counted)
    harness.budgets()
    tokens = InferRouteUsage(input_tokens=1000, output_tokens=100)
    parts = [PricedPart("claude-sonnet-5-5", tokens, 0.003), PricedPart("claude-haiku-4-5", tokens, 0.0015)]
    call = GatewayCall("classifier", "anthropic", "claude-haiku-4-5", tokens, total_cost(parts), parts)
    request = SimpleNamespace(state=SimpleNamespace(), app=app)
    principal = Principal(tenant_id=tenant_id_for_name("acme"), tenant="acme")
    await routes._record_gateway_call(request, principal, call)
    assert _charged(harness) == ([0.003, 0.0015] if counted else [0.0, 0.0])
    assert (await _assert_the_rows_add_up_to_the_ledger(harness) > 0) == counted


@pytest.mark.asyncio
@pytest.mark.parametrize("second_usd, charged, expected", [
    (0.002, 0.003, [0.001, 0.002]),  # each model's own cost
    (None, 0.5, [0.0, 0.5]),  # one price unknown: the whole hold was charged, once
    (None, None, [None, None]),  # uncapped: nothing known was charged
    (0.002, 0.0, [0.0, 0.0]),  # the gateway's own call, which counts against no cap
    (0.002, 0.5, [0.0, 0.5]),  # both prices known, and still the whole hold was charged
])
async def test_a_call_two_models_billed_for_splits_its_charge_over_its_rows(harness, second_usd, charged, expected):
    tokens = InferRouteUsage(input_tokens=100, output_tokens=10)
    parts = [PricedPart("claude-sonnet-5-5", tokens, 0.001), PricedPart("claude-opus-5-5", tokens, second_usd)]
    await routes._log_call(parts, tokens, CallCost(None, "unknown"), tenant_id="t", provider="anthropic",
                           model="claude-opus-5-5", row_id=None, charged_usd=charged)
    assert _charged(harness) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("capped", [True, False])
async def test_a_call_its_process_died_in_is_charged_what_its_hold_had(harness, monkeypatch, capped):
    """Nobody settles a dead process's hold: the ledger charges all of it when it expires (app/budget/ledger.py)."""
    lines = []

    class DiesMidCall(FakeAdapter):
        async def complete(self, request, extra_headers=None):
            _, reserved = await month_ledger(harness)
            usage_writer._outbox.attempts.flush()
            [begun] = [json.loads(line)["begin"] for line in usage_writer._outbox.attempts.path.read_text().splitlines()]
            lines.append((begun, reserved))
            return reply()

    harness.providers(anthropic=("claude-sonnet-5-5", ("claude-*",), DiesMidCall()))
    await harness.request("POST", "/v1/chat/completions", key=await _key(harness, capped), json=CHAT)
    [(begun, reserved)] = lines

    db = UniqueRowsDB()
    monkeypatch.setattr(usage_writer, "db", db)
    _dead_journal(usage_writer._outbox, begun)
    await usage_writer.flush_usage()
    [row] = [row for row in db.rows if row[8] == "attempt:interrupted"]
    charged = row[-2]
    if capped:
        assert to_nanos(charged) == pytest.approx(reserved, abs=1) and reserved > 0
    else:
        assert charged is None  # nothing was held: a rebuild counts the row's own cost


@pytest.mark.asyncio
async def test_the_charge_reaches_usage_log_through_the_outbox(monkeypatch):
    db = UniqueRowsDB()
    monkeypatch.setattr(usage_writer, "db", db)
    await REAL_LOG_USAGE("t_1", "openai", "gpt-4o", 0, 0, cost_usd=None, charged_usd=0.42)
    [kept] = [json.loads(line) for line in usage_writer._outbox.path.read_text().splitlines()]
    assert kept["v"] == 3 and kept["row"]["charged_usd"] == 0.42
    await usage_writer.flush_usage()
    [row] = db.rows
    assert row[6] is None and row[-2] == 0.42
