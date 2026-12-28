"""What a call holds before it is sent, and what it settles and writes down after: where the other suites left a gap."""
import asyncio
from types import SimpleNamespace
from unittest.mock import Mock

import anyio
import anyio.lowlevel
import pytest

from app.adapters.errors import ProviderError
from app.adapters.stream_events import StreamStart
from app.auth.authenticator import Principal
from app.auth.keys import Limits
from app.budget.hold import BudgetHold
from app.gateway import routes, streaming
from app.gateway.billing_context import billing_scope
from app.gateway.models import InferRouteUsage, ModelUsage
from app.gateway.tenancy import tenant_id_for_name
from app.rag.rag_service import RetrievedDocuments
from app.ratelimit.outage import LimitsUnavailable
from app.resilience.billable_attempts import report_billable_attempt
from app.routing.provider_registry import ProviderRegistry
from app.routing.routing_service import RoutingService
from tests.fake_clock import FakeClock
from tests.gateway.app_harness import OPENAI_SHAPE, FakeAdapter, reply, stream_events
from tests.gateway.test_budget_routes import Retrieval, capped_tenant, month_ledger
from tests.gateway.test_streaming import sse_data
from tests.gateway.test_usage_counters import moved, readings

ACME = tenant_id_for_name("acme")


# -- the token quota ----------------------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("refused_by", ["the key's quota", "an outage"])
async def test_a_call_refused_at_its_keys_quota_gives_the_tenants_tokens_back(harness, monkeypatch, refused_by):
    """The tenant's quota is held first. Left held, a key at its limit used up what the tenant's other keys had."""
    harness.sonnet(reply(usage=InferRouteUsage(input_tokens=60, output_tokens=10)))
    harness.keys_mode()
    quota = harness.quotas()
    key = await harness.issue("acme", limits=Limits(daily_tokens=700))
    assert (await harness.chat(key, max_tokens=50)).status_code == 200  # 70 used: the next one's 650 do not fit
    if refused_by == "an outage":
        reserve = quota.reserve

        async def away_for_the_key(scope, tokens, **options):
            if ":key:" in scope:
                raise LimitsUnavailable("quota", 5)
            return await reserve(scope, tokens, **options)

        monkeypatch.setattr(quota, "reserve", away_for_the_key)
    r = await harness.chat(key, max_tokens=150)
    assert (r.status_code, r.json()["error"]["code"]) == {
        "the key's quota": (429, "quota_exceeded"), "an outage": (503, "limits_unavailable")}[refused_by]
    assert await quota.used(ACME) == (70, 70)


@pytest.mark.asyncio
async def test_a_quota_refusal_says_whether_waiting_for_calls_in_flight_helps(harness):
    """Held by a call that is still running, it is free again in seconds; used up, not before the period ends."""
    harness.keys_mode()
    harness.quotas()
    await harness.keys.set_tenant_limits("acme", Limits(daily_tokens=1000))
    key = await harness.issue("acme")
    said = []

    class AsksAgain(FakeAdapter):
        """While its call runs, the same tenant makes another."""

        async def complete(self, request, extra_headers=None):
            if not said:
                said.append((await harness.chat(key, max_tokens=200)).json()["error"])
            return reply(usage=InferRouteUsage(input_tokens=60, output_tokens=500))

    harness.providers(anthropic=("claude-sonnet-5-5", ("claude-*",), AsksAgain()))
    assert (await harness.chat(key, max_tokens=200)).status_code == 200
    said.append((await harness.chat(key, max_tokens=200)).json()["error"])
    assert ["held by calls still in flight" in error["message"] for error in said] == [True, False]
    assert [error["code"] for error in said] == ["quota_exceeded"] * 2


@pytest.mark.asyncio
@pytest.mark.parametrize("limits, counted", [
    (Limits(), 1), (Limits(daily_tokens=90_000), 2), (Limits(monthly_tokens=90_000), 2)])
async def test_only_a_key_with_a_token_limit_is_counted_by_itself(harness, monkeypatch, limits, counted):
    """Each count is one more trip to Redis on every call, and one more reading of usage_log after Redis lost it."""
    harness.sonnet(reply())
    harness.keys_mode()
    quota, asked = harness.quotas(), []
    reserve = quota.reserve

    async def reserve_and_note(scope, tokens, **options):
        asked.append(scope)
        return await reserve(scope, tokens, **options)

    monkeypatch.setattr(quota, "reserve", reserve_and_note)
    assert (await harness.chat(await harness.issue("acme", limits=limits))).status_code == 200
    assert asked[0] == ACME and len(asked) == counted


@pytest.mark.asyncio
async def test_a_client_that_leaves_as_its_call_settles_strands_no_tokens():
    settled = []

    class Hold:
        tokens = 100

        async def settle(self, used):
            await anyio.lowlevel.checkpoint()  # Redis
            settled.append(used)

    with anyio.CancelScope() as request:
        request.cancel()
        await routes.QuotaHolds([Hold(), Hold()]).settle(InferRouteUsage(input_tokens=3, output_tokens=4))
    assert settled == [7, 7]


@pytest.mark.asyncio
@pytest.mark.parametrize("refused_by", ["the provider", "a gateway with no providers"])
async def test_a_stream_nothing_was_spent_on_gives_its_tokens_back(harness, refused_by):
    harness.sonnet(ProviderError.unsupported("anthropic", "no"))
    if refused_by == "a gateway with no providers":
        harness.set_state(routing_service=None)
    harness.keys_mode()
    quota = harness.quotas()
    r = await harness.chat(await harness.issue("acme"), stream=True, max_tokens=1000)
    assert r.status_code == {"the provider": 400, "a gateway with no providers": 503}[refused_by]
    assert await quota.used(ACME) == (0, 0)


@pytest.mark.asyncio
async def test_a_reply_from_the_cache_uses_no_quota(harness):
    class CacheHit:
        async def process(self, tenant_id, request, **kwargs):
            return reply(usage=InferRouteUsage(input_tokens=60, output_tokens=10)), "exact"

    harness.sonnet()
    harness.set_state(cache_pipeline=CacheHit())
    harness.keys_mode()
    quota = harness.quotas()
    assert (await harness.chat(await harness.issue("acme"))).status_code == 200
    assert await quota.used(ACME) == (0, 0)


# -- what an attempt is charged, and its rows ------------------------------------------------------------------


@pytest.mark.asyncio
async def test_an_unanswered_call_is_charged_at_the_model_it_named_not_the_providers_default(harness):
    held = []

    class TimesOut(FakeAdapter):
        async def complete(self, request, extra_headers=None):
            held.append((await month_ledger(harness))[1])
            raise ProviderError.no_answer("anthropic", "timed out", model="claude-opus-5-5")

    harness.providers(anthropic=("claude-sonnet-5-5", ("claude-*",), TimesOut()))
    key = await capped_tenant(harness, monthly_usd=5.0)
    assert (await harness.chat(key, model="claude-opus-5-5", max_tokens=1000)).status_code == 504
    spent, reserved = await month_ledger(harness)
    assert (spent, reserved) == (pytest.approx(held[0], abs=1), 0)  # one provider could take it: its bound is the hold


def test_an_attempt_nobody_can_find_or_price_is_charged_the_whole_hold():
    failure = ProviderError.no_answer("anthropic", "timed out", model="claude-sonnet-5-5")
    hold = SimpleNamespace(capped=True, reserved_usd=0.25)
    for found, charged in ((None, 0.25), (SimpleNamespace(bound_usd=None), 0.25),
                           (SimpleNamespace(bound_usd=0.1), 0.1), (SimpleNamespace(bound_usd=0.4), 0.25)):
        with billing_scope(Mock(failed_attempt=Mock(return_value=found))):
            assert routes._unanswered_charge(hold, failure) == charged


@pytest.mark.asyncio
async def test_an_unanswered_auto_call_is_booked_at_the_model_it_was_sent_to(harness):
    harness.sonnet(ProviderError.no_answer("anthropic", "timed out", model="claude-sonnet-5-5"))
    harness.open_mode()
    await harness.chat(model="auto")
    [row] = harness.usage_rows
    assert (row["model"], row["requested_model"], row["input_tokens"], row["output_tokens"]) == (
        "claude-sonnet-5-5", "auto", 0, 0)
    before = readings(row["tenant_id"], "claude-sonnet-5-5")
    await harness.chat(model="auto")
    assert moved(before, readings(row["tenant_id"], "claude-sonnet-5-5")) == {
        "input_tokens": 0, "output_tokens": 0, "cache_read_tokens": 0, "cache_write_tokens": 0,
        "cost_usd": 0, "cost_unknown": 1}


@pytest.mark.asyncio
async def test_a_reply_nobody_could_use_counts_in_the_spend_metrics(harness):
    """It is billed, so a dashboard of spend that left it out would be under the invoice."""
    billed = reply(usage=InferRouteUsage(input_tokens=2000, output_tokens=900))
    harness.sonnet(ProviderError.unusable_reply("anthropic", "broke the schema", code="schema_validation_failed",
                                                billed=billed))
    harness.open_mode()
    assert (await harness.chat()).status_code == 502
    [row] = harness.usage_rows
    before = readings(row["tenant_id"], "claude-sonnet-5-5")
    await harness.chat()
    change = moved(before, readings(row["tenant_id"], "claude-sonnet-5-5"))
    assert (change["input_tokens"], change["output_tokens"]) == (2000, 900)
    assert change["cost_usd"] == pytest.approx(row["cost_usd"]) and row["cost_usd"] > 0


@pytest.mark.asyncio
async def test_a_client_that_leaves_as_its_failed_attempt_is_booked_loses_no_row(harness, monkeypatch):
    rows = []

    async def write(*args, **fields):
        await anyio.lowlevel.checkpoint()  # the disk
        rows.append(fields["routing_decision"])

    monkeypatch.setattr(routes, "_log_usage", write)
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace()), state=SimpleNamespace())
    with anyio.CancelScope() as call:
        async with routes._billable_attempts_paid_for(request, Principal(ACME), "claude-sonnet-5-5",
                                                      BudgetHold.inactive(), routes.QuotaHolds([]), {}):
            report_billable_attempt(ProviderError.no_answer("anthropic", "timed out", model="claude-sonnet-5-5"))
            call.cancel()
    assert rows == ["attempt:unanswered"]


@pytest.mark.asyncio
async def test_embeddings_that_cannot_be_written_are_billed_all_the_same(harness):
    class NotANumber:
        model = "text-embedding-3-small"

        async def embed_with_usage(self, texts, **options):
            return [[float("nan")]], 3

    harness.open_mode()
    harness.set_state(rag_embedding=NotANumber())
    r = await harness.request("POST", "/v1/embeddings", json={"input": "hi"})
    assert (r.status_code, r.headers["x-inferroute-billed"]) == (500, "yes")
    [row] = harness.usage_rows
    assert (row["input_tokens"], row["output_tokens"], row["routing_decision"]) == (3, 0, "embeddings")


@pytest.mark.asyncio
async def test_a_call_two_models_billed_for_is_two_rows_and_the_answering_one_says_how_it_ended(harness):
    parts = [ModelUsage(model="claude-opus-5-5", input_tokens=500, output_tokens=5),
             ModelUsage(model="claude-sonnet-5-5", input_tokens=600, output_tokens=60)]
    harness.sonnet(reply(usage=InferRouteUsage(input_tokens=1100, output_tokens=65), billed_usage=parts,
                         finish_reason="stop"))
    key = await capped_tenant(harness, monthly_usd=5.0)
    r = await harness.chat(key, max_tokens=1000)
    first, last = harness.usage_rows
    assert [(row["model"], row["part"], row["cost_status"], row["finish_reason"]) for row in (first, last)] == [
        ("claude-opus-5-5", 0, "priced", None), ("claude-sonnet-5-5", 1, "priced", "stop")]
    assert first["row_id"] is not None and last["row_id"] is None  # the first closes the attempt's line
    assert round(first["cost_usd"] + last["cost_usd"], 8) == r.json()["cost_usd"]


@pytest.mark.asyncio
async def test_each_provider_is_priced_as_itself(harness):
    """A server of one's own has the price its operator set, whichever provider is registered beside it."""
    registry = ProviderRegistry(strategy_name="round_robin")
    usage = InferRouteUsage(input_tokens=1_000_000, output_tokens=0)
    registry.register("vllm", FakeAdapter(reply(model="llama", provider="vllm", usage=usage)), "",
                      cost_per_1m_input=0.5, cost_per_1m_output=0.5, default_model="llama", model_patterns=("llama*",),
                      flat_price=True)
    registry.register("anthropic", FakeAdapter(), "", default_model="claude-sonnet-5-5", model_patterns=("claude-*",))
    harness.set_state(registry=registry, routing_service=RoutingService(registry))
    harness.open_mode()
    assert (await harness.chat(model="llama")).json()["cost_usd"] == 0.5


@pytest.mark.asyncio
async def test_a_reply_says_about_how_many_tokens_its_documents_took(harness):
    harness.sonnet(reply())
    harness.set_state(rag_service=Retrieval(40_000))
    harness.open_mode()
    tokens = (await harness.chat(namespace="docs")).json()["x_rag"]["context_tokens"]
    assert isinstance(tokens, int) and 10_000 <= tokens < 10_200  # four bytes a token, and the fence around them


@pytest.mark.asyncio
async def test_a_stream_that_ended_before_a_word_of_it_came_is_booked_with_no_output(harness):
    broken = [StreamStart("s", "claude-sonnet-5-5"), ProviderError.unavailable("anthropic", "overloaded", status=529)]
    harness.sonnet(broken, shape=OPENAI_SHAPE)
    harness.open_mode()
    await harness.chat(stream=True)
    [row] = harness.usage_rows
    assert row["output_tokens"] == 0 and row["input_tokens"] > 0
    assert (row["cost_status"], row["cache_hit"]) == ("estimated", False)


@pytest.mark.asyncio
async def test_a_reply_speaks_of_documents_only_when_it_was_given_some(harness):
    class NoneFound:
        async def query_with_usage(self, tenant_id, namespace, query, top_k=None):
            return RetrievedDocuments([], embedding_call=None)

    harness.sonnet(reply())
    harness.open_mode()
    harness.set_state(rag_service=NoneFound())
    assert "x_rag" not in (await harness.chat(namespace="docs")).json()
    harness.set_state(rag_service=Retrieval(100))
    found = (await harness.chat(namespace="docs")).json()["x_rag"]
    assert (found["retrieved"], found["cache_hit"]) == (1, False)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_a_key_without_the_rag_scope_may_not_read_documents_through_a_chat(harness, stream):
    adapter, documents = harness.sonnet(), Retrieval(100)
    harness.set_state(rag_service=documents)
    harness.keys_mode()
    key, _ = await harness.keys.issue("acme", "test", scopes=("chat",))
    r = await harness.chat(key, namespace="docs", stream=stream)
    assert (r.status_code, r.json()["error"]["code"]) == (403, "insufficient_scope")
    assert documents.queries == 0 and not adapter.requests


# -- what the reply says of its time -------------------------------------------------------------------------


@pytest.fixture
def clock(monkeypatch) -> FakeClock:
    """The routes' and the streams' clock: only a provider's answer takes time on it."""
    clock = FakeClock()
    for module in (routes, streaming):
        monkeypatch.setattr(module, "time", SimpleNamespace(monotonic=clock, time=clock))
    return clock


@pytest.mark.asyncio
async def test_a_reply_says_how_long_it_took(harness, clock):
    class Takes(FakeAdapter):
        async def complete(self, request, extra_headers=None):
            clock.advance(2.0)
            return await super().complete(request, extra_headers)

        async def stream(self, request, extra_headers=None):
            for event in stream_events(reply()):  # the start, two pieces of text, the end
                clock.advance(0.5123456)
                yield event
                for _ in range(100):  # what was sent reaches the client before the next one comes
                    await asyncio.sleep(0)

    harness.providers(anthropic=("claude-sonnet-5-5", ("claude-*",), Takes()))
    harness.open_mode()
    assert (await harness.chat()).json()["x_routing"]["latency_ms"] == 2000.0
    r = await harness.chat(stream=True, stream_options={"include_usage": True})
    [routing] = [event["x_routing"] for event in sse_data(r.text) if isinstance(event, dict) and "x_routing" in event]
    assert (routing["latency_ms"], routing["time_to_first_token_ms"]) == (2049.4, 1024.7)  # a tenth of a ms
