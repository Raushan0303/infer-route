"""What failover answers with, what it tells the breakers, and how many calls it makes (app/resilience/failover.py)."""
import pytest
from prometheus_client import REGISTRY

from app.adapters.errors import FailureKind, ProviderError
from app.resilience.attempts_trail import collect_attempts
from app.resilience.breakers import note_others_left
from app.resilience.circuit_breaker import CircuitBreaker, CircuitBreakerState
from app.resilience.failover import FailoverChain, NoProviderAvailable, ProvidersExhausted
from app.resilience.retry_budget import RetryBudget
from tests.fake_clock import FakeClock

CLOSED, OPEN, HALF_OPEN = CircuitBreakerState.CLOSED, CircuitBreakerState.OPEN, CircuitBreakerState.HALF_OPEN


class P:
    def __init__(self, provider_id: str):
        self.provider_id = provider_id


def refused(provider_id: str, status: int) -> ProviderError:
    return ProviderError(provider_id, FailureKind.CALLER, status, f"{provider_id} says {status}")


class Chain:
    """Providers a, b, c... that end each call as `ends` says, behind breakers that open on one failure."""

    def __init__(self, *cooldowns: int, slots: int = 10, **ends: Exception):
        self.clock = FakeClock()
        self.ends = ends
        self.providers = [P(name) for name in "abcdef"[:len(cooldowns)]]
        self.breakers = {p.provider_id: CircuitBreaker(p.provider_id, failure_threshold=1, cooldown_seconds=cooldown,
                                                       half_open_max_calls=1, clock=self.clock)
                         for p, cooldown in zip(self.providers, cooldowns, strict=True)}
        self.sent: list[str] = []
        self._chain = FailoverChain(self.breakers, RetryBudget(slots))

    async def call(self, **options) -> str:
        async def action(provider):
            self.sent.append(provider.provider_id)
            if provider.provider_id in self.ends:
                raise self.ends[provider.provider_id]
            return f"from {provider.provider_id}"

        return await self._chain.execute(self.providers, action, **options)


@pytest.mark.asyncio
@pytest.mark.parametrize("statuses, passed_on", [((422, 404), "a"), ((404, 422), "b"), ((404, 404), "b"), ((404,), "a")])
async def test_the_refusal_passed_on_is_the_one_about_the_request(statuses, passed_on):
    # A 404 says that server lacks the model the gateway chose, which the caller can do nothing about.
    ends = {name: refused(name, status) for name, status in zip("ab", statuses, strict=False)}
    chain = Chain(*[15] * len(statuses), **ends)
    with pytest.raises(ProvidersExhausted) as e:
        await chain.call(caller_errors_fail_over=True)
    assert e.value.caller_error is ends[passed_on]


@pytest.mark.asyncio
async def test_with_no_attempt_left_the_call_is_told_to_come_back_in_a_second_and_the_trail_says_so():
    chain = Chain(15, 15, slots=0)
    with collect_attempts() as trail, pytest.raises(ProvidersExhausted) as e:
        await chain.call()
    [held] = e.value.errors
    assert (held.status, held.code, held.retry_after_s) == (503, "gateway_overloaded", 1)
    assert chain.sent == [] and [attempt["outcome"] for attempt in trail] == ["held_back"]


@pytest.mark.asyncio
async def test_a_refused_call_is_told_when_the_first_provider_may_take_one_and_whose_failures_shut_it():
    chain = Chain(40, 15, 60)
    for breaker in chain.breakers.values():
        await breaker.record_failure()
    with pytest.raises(NoProviderAvailable) as e:
        await chain.call(tenant="t")
    assert e.value.retry_after_s == 15
    # The message is what the caller reads: not that its own calls were the cause, which they were not.
    assert str(e.value) == "No providers available (all circuit breakers open)"


@pytest.mark.asyncio
@pytest.mark.parametrize("most, sent", [(1, ["a"]), (2, ["a", "b"]), (3, ["a", "b", "c"]), (None, ["a", "b", "c", "d"])])
async def test_as_many_calls_are_sent_as_the_caller_allows(most, sent):
    down = {name: ProviderError.unavailable(name, "down") for name in "abcd"}
    chain = Chain(15, 15, 15, 15, **down)
    with pytest.raises(ProvidersExhausted):
        await chain.call(max_attempts=most)
    assert chain.sent == sent


@pytest.mark.asyncio
async def test_a_call_the_gateway_kept_back_is_none_of_the_calls_the_caller_allows():
    chain = Chain(15, 15, 15, a=ProviderError.pool_full("a"), b=ProviderError.unavailable("b", "down"))
    with pytest.raises(ProvidersExhausted):
        await chain.call(max_attempts=1)
    assert chain.sent == ["a", "b"]  # nothing went to "a"


@pytest.mark.asyncio
@pytest.mark.parametrize("failure, counted", [(ProviderError.pool_full("a"), 1),
                                              (ProviderError.unsupported("a", "no images"), 0)])
async def test_only_a_full_pool_counts_as_the_gateway_s_overload(failure, counted):
    def overloaded() -> float:
        return REGISTRY.get_sample_value("inferroute_gateway_overloaded_total", {"cause": "connection_pool"}) or 0

    before = overloaded()
    with pytest.raises(ProvidersExhausted):
        await Chain(15, a=failure).call()
    assert overloaded() - before == counted


async def _tested_with(failure: Exception, tenant: str | None = None) -> Chain:
    """A chain whose one provider was shut, and answers its test call with `failure`."""
    chain = Chain(15, a=failure)
    await chain.breakers["a"].record_failure()
    chain.clock.advance(15)
    with pytest.raises((ProvidersExhausted, ProviderError)):
        await chain.call(tenant=tenant)
    del chain.ends["a"]
    return chain


def _status(status: int, **fields) -> ProviderError:
    return ProviderError.from_status("a", status, "no", **fields)


def _named(value: object) -> str:
    return str(value.status if isinstance(value, ProviderError) else getattr(value, "name", value))


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [*map(_status, (400, 404, 413, 422, 429)), _status(429, retry_after_s=30)],
                         ids=_named)
async def test_a_refused_test_call_is_no_verdict_and_the_next_call_makes_the_test(failure):
    """A 400 comes from the front door: it closed the breaker to a provider whose streams still stalled (ROUTE-N3)."""
    chain = await _tested_with(failure, tenant="t")
    assert chain.breakers["a"].state is HALF_OPEN
    assert await chain.call(tenant="u") == "from a"  # at once, though there is one place only
    assert chain.breakers["a"].state is CLOSED


@pytest.mark.asyncio
@pytest.mark.parametrize("failure, state", [
    (RuntimeError("boom"), OPEN),  # nobody knows what this was: it counts
    # The gateway's own key, its credit, or a server that does not manage: no other call would do better.
    *[(_status(status), OPEN) for status in (401, 402, 403, 408, 409, 500, 503, 529)],
    (_status(429, code="insufficient_quota"), OPEN),
    (ProviderError.unusable_reply("a", "not the schema asked for", code="schema_validation_failed"), CLOSED)], ids=_named)
async def test_a_failure_opens_it_again_and_a_reply_that_must_not_be_used_closes_it(failure, state):
    chain = await _tested_with(failure)
    assert chain.breakers["a"].state is state


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", [_status(400), _status(429)], ids=_named)
async def test_while_the_breaker_is_closed_a_refusal_is_an_answer(failure):
    chain = Chain(15, a=failure)
    chain.breakers["a"]._failure_threshold = 2
    await chain.breakers["a"].record_failure()
    with pytest.raises((ProvidersExhausted, ProviderError)):
        await chain.call()
    await chain.breakers["a"].record_failure()
    assert chain.breakers["a"].state is CLOSED  # not two failures in a row


@pytest.mark.asyncio
async def test_a_test_call_one_replica_failed_leaves_the_next_test_to_the_others():
    failure = ProviderError.unavailable("a", "replica 2 is down")
    note_others_left(failure, True)
    chain = Chain(15, a=failure)
    await chain.breakers["a"].record_failure()
    chain.clock.advance(15)
    with pytest.raises(ProvidersExhausted):
        await chain.call()
    del chain.ends["a"]
    assert await chain.call() == "from a"  # at once: the failure said nothing about the provider
