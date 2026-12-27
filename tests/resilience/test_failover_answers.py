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

CLOSED, OPEN = CircuitBreakerState.CLOSED, CircuitBreakerState.OPEN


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


@pytest.mark.asyncio
@pytest.mark.parametrize("failure, state", [
    (RuntimeError("boom"), OPEN),  # nobody knows what this was: it counts
    (refused("a", 422), CLOSED), (ProviderError("a", FailureKind.RATE_LIMITED, 429, "slow down"), CLOSED)])
async def test_an_answer_is_proof_that_the_provider_is_up_and_a_crash_is_not(failure, state):
    chain = Chain(15, a=failure)
    await chain.breakers["a"].record_failure()
    chain.clock.advance(15)  # the call is the test: an answer closes the breaker, a refusal too
    with pytest.raises((ProvidersExhausted, ProviderError)):
        await chain.call()
    assert chain.breakers["a"].state is state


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
