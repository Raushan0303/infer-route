"""The failover chain acts on the kind of failure, not just on "an exception happened"."""
from unittest.mock import patch

import pytest

from app.adapters.errors import FailureKind, ProviderError
from app.gateway.models import InferRouteResponse, InferRouteUsage
from app.resilience.circuit_breaker import CircuitBreaker
from app.resilience.failover import FailoverChain, NoProviderAvailable, ProvidersExhausted
from app.resilience.retry_budget import RetryBudget
from app.resilience.billable_attempts import collect_billable_attempts


class P:
    def __init__(self, provider_id):
        self.provider_id = provider_id


def _chain(*ids, threshold=1):
    breakers = {i: CircuitBreaker(i, failure_threshold=threshold, cooldown_seconds=60) for i in ids}
    return FailoverChain(breakers, RetryBudget(max_concurrent=10)), breakers


@pytest.mark.asyncio
async def test_rate_limits_fail_over_without_opening_the_breaker():
    chain, breakers = _chain("a", "b")

    async def action(p):
        raise ProviderError(p.provider_id, FailureKind.RATE_LIMITED, 429, "slow", retry_after_s=4)

    with pytest.raises(ProvidersExhausted) as e:
        await chain.execute([P("a"), P("b")], action)
    assert e.value.all_rate_limited and e.value.tried == ["a", "b"]
    assert {b.state.name for b in breakers.values()} == {"CLOSED"}


@pytest.mark.asyncio
async def test_provider_failures_open_the_breaker():
    chain, breakers = _chain("a")

    async def action(p):
        raise ProviderError(p.provider_id, FailureKind.PROVIDER, 503, "down")

    with pytest.raises(ProvidersExhausted) as e:
        await chain.execute([P("a")], action)
    assert not e.value.all_rate_limited
    assert breakers["a"].state.name == "OPEN"
    with pytest.raises(NoProviderAvailable):
        await chain.execute([P("a")], action)


@pytest.mark.asyncio
async def test_a_caller_error_stops_the_chain():
    chain, breakers = _chain("a", "b")
    tried = []

    async def action(p):
        tried.append(p.provider_id)
        raise ProviderError(p.provider_id, FailureKind.CALLER, 422, "bad schema")

    with pytest.raises(ProviderError):
        await chain.execute([P("a"), P("b")], action)
    assert tried == ["a"] and breakers["a"].state.name == "CLOSED"


@pytest.mark.asyncio
async def test_failover_metric_names_the_next_provider_even_after_a_skipped_one():
    chain, breakers = _chain("a", "b", "c")
    await breakers["a"].record_failure()  # a is OPEN and skipped

    async def action(p):
        if p.provider_id == "b":
            raise ProviderError("b", FailureKind.PROVIDER, 500, "boom")
        return "ok"

    with patch("app.resilience.failover.failover_total") as metric:
        assert await chain.execute([P("a"), P("b"), P("c")], action) == "ok"
    metric.labels.assert_called_once_with(from_provider="b", to_provider="c")


@pytest.mark.asyncio
async def test_a_cancelled_call_gives_its_retry_budget_slot_back():
    import asyncio
    budget = RetryBudget(max_concurrent=1)
    chain = FailoverChain({}, budget)

    async def hang(p):
        await asyncio.sleep(10)

    task = asyncio.create_task(chain.execute([P("a")], hang))
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert budget.in_use == 0


@pytest.mark.asyncio
async def test_an_auto_request_tries_the_next_provider_after_a_4xx_about_the_chosen_model():
    # "auto": the gateway chose each provider's model, so a 404 (model not
    # loaded) or a 400 (a feature that model refuses) is not the caller's last word.
    chain, breakers = _chain("vllm", "openai")
    seen = []

    async def action(p):
        seen.append(p.provider_id)
        if p.provider_id == "vllm":
            raise ProviderError.from_status("vllm", 404, "model not found")
        return "ok"

    assert await chain.execute([P("vllm"), P("openai")], action, caller_errors_fail_over=True) == "ok"
    assert seen == ["vllm", "openai"]
    assert breakers["vllm"].state.name == "CLOSED"  # it answered: one tenant's request must not open it


@pytest.mark.asyncio
async def test_a_pinned_request_stops_at_the_first_4xx():
    chain, _ = _chain("a", "b")
    seen = []

    async def action(p):
        seen.append(p.provider_id)
        raise ProviderError.from_status(p.provider_id, 400, "bad request")

    with pytest.raises(ProviderError):
        await chain.execute([P("a"), P("b")], action)
    assert seen == ["a"]


@pytest.mark.asyncio
async def test_when_every_provider_refuses_an_auto_request_the_refusal_is_passed_on():
    chain, _ = _chain("vllm", "openai")

    async def action(p):
        status = 404 if p.provider_id == "vllm" else 400
        raise ProviderError.from_status(p.provider_id, status, f"{p.provider_id} says no")

    with pytest.raises(ProvidersExhausted) as e:
        await chain.execute([P("vllm"), P("openai")], action, caller_errors_fail_over=True)
    # The 400 is about the request; the 404 only says vllm lacks the model the gateway picked.
    assert (e.value.caller_error.provider_id, e.value.caller_error.status) == ("openai", 400)


@pytest.mark.asyncio
async def test_a_billed_reply_that_must_not_be_used_ends_the_chain_without_charging_the_breaker():
    # Changed on purpose: it failed over, and the next provider billed again for the same request.
    chain, breakers = _chain("a", "b")
    seen = []
    reply = InferRouteResponse(content='{"answer": "Canberra"}', model="m", provider="a",
                               usage=InferRouteUsage(input_tokens=2000, output_tokens=900))

    async def action(p):
        seen.append(p.provider_id)
        raise ProviderError.unusable_reply(p.provider_id, "broke the schema", code="schema_validation_failed",
                                           billed=reply)

    with collect_billable_attempts() as attempts:
        with pytest.raises(ProviderError) as e:
            await chain.execute([P("a"), P("b")], action)
    assert seen == ["a"] and attempts == [e.value]  # for the request that made it, to pay for
    assert e.value.billed.usage == reply.usage and e.value.billed.content is None  # what it cost, never the answer
    assert breakers["a"].state.name == "CLOSED"  # the provider is up


@pytest.mark.parametrize("body", [
    {"type": "insufficient_quota", "code": "insufficient_quota"},  # OpenAI: the account is out of credit
    {"type": "rate_limit_error", "code": "enforced_spend_limit_reached"},  # Anthropic: the spend cap
    {"type": None, "code": "credit_balance_exhausted"},  # OpenAI: the code alone says what ran out
    {"type": None, "code": "project_spend_limit_exceeded"},
])
def test_a_429_that_waiting_cannot_fix_is_the_providers_failure(body):
    error = ProviderError.from_status("p", 429, "no money", error_type=body["type"], code=body["code"])
    assert error.kind == FailureKind.PROVIDER


def test_an_ordinary_429_is_a_rate_limit():
    assert ProviderError.from_status("p", 429, "slow", error_type="rate_limit_error").kind == FailureKind.RATE_LIMITED


@pytest.mark.asyncio
async def test_an_attempt_sent_and_never_answered_ends_the_chain_and_is_reported():
    # The provider may still be running it and will bill it: the next one would bill again.
    chain, breakers = _chain("a", "b")
    seen = []

    async def action(p):
        seen.append(p.provider_id)
        raise ProviderError.no_answer(p.provider_id, "timed out waiting for the provider", model="m")

    with collect_billable_attempts() as unanswered:
        with pytest.raises(ProviderError) as e:
            await chain.execute([P("a"), P("b")], action, caller_errors_fail_over=True)
    assert seen == ["a"] and e.value.unanswered
    assert unanswered == [e.value]  # for the request that made it, to account for
    assert breakers["a"].state.name == "OPEN"  # a timeout is still the provider's failure


@pytest.mark.asyncio
async def test_a_provider_failure_that_was_answered_still_fails_over():
    chain, _ = _chain("a", "b")

    async def action(p):
        if p.provider_id == "a":
            raise ProviderError.unavailable("a", "unreadable reply from the provider")
        return "ok"

    with collect_billable_attempts() as unanswered:
        assert await chain.execute([P("a"), P("b")], action) == "ok"
    assert unanswered == []
