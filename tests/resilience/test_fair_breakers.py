"""Breakers that trip on a failure rate, cool down for longer each time, and keep one per deployment (RR-2).

Before: only failures in a row counted, so a provider failing every other
call never opened; the cooldown was always 15 s; one breaker per provider
was shared by every model and every tenant; and a late success of a call let
in before the breaker opened closed it again.
"""
import httpx2
import pytest

from app.adapters.anthropic import AnthropicAdapter
from app.adapters.errors import ProviderError
from app.gateway.models import InferRouteRequest
from app.resilience.breakers import MAX_DEPLOYMENT_BREAKERS, BreakerBoard, Gate
from app.resilience.circuit_breaker import CircuitBreaker, CircuitBreakerState
from app.resilience.failover import FailoverChain, NoProviderAvailable, ProvidersExhausted
from app.resilience.retry_budget import RetryBudget

COOLDOWN_S = 15


class Clock:
    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now


def _breaker(clock: Clock, **settings) -> CircuitBreaker:
    options = dict(failure_threshold=5, cooldown_seconds=COOLDOWN_S, clock=clock, half_open_max_calls=1, failure_rate=0.5,
                   minimum_calls=10, window_s=60, max_cooldown_s=60)
    options.update(settings)
    return CircuitBreaker("fair", **options)


async def _fail_test_call(breaker: CircuitBreaker, clock: Clock) -> float:
    """Wait out the cooldown, let the test call fail, and say how long the breaker opened for."""
    clock.now += breaker.cooldown_s
    assert await breaker.admit() is not None
    await breaker.record_failure()
    assert breaker.state is CircuitBreakerState.OPEN
    return breaker.cooldown_s


@pytest.mark.asyncio
async def test_a_provider_failing_every_other_call_opens_once_the_window_has_enough_calls():
    clock = Clock()
    breaker = _breaker(clock)
    for _ in range(4):
        await breaker.record_failure()
        await breaker.record_success()
    await breaker.record_failure()
    assert breaker.state is CircuitBreakerState.CLOSED  # 9 calls: under the minimum volume
    await breaker.record_success()
    await breaker.record_failure()  # 11 calls, 6 failed
    assert breaker.state is CircuitBreakerState.OPEN


@pytest.mark.asyncio
async def test_failures_older_than_the_window_do_not_count():
    clock = Clock()
    breaker = _breaker(clock)
    for _ in range(4):
        await breaker.record_failure()
        await breaker.record_success()
    clock.now += 61
    for _ in range(4):
        await breaker.record_failure()
        await breaker.record_success()
    assert breaker.state is CircuitBreakerState.CLOSED  # 8 calls in the window, not 16


@pytest.mark.asyncio
async def test_the_cooldown_doubles_each_time_it_opens_again_up_to_the_maximum():
    clock = Clock()
    breaker = _breaker(clock)
    for _ in range(5):
        await breaker.record_failure()
    assert breaker.cooldown_s == COOLDOWN_S
    assert [await _fail_test_call(breaker, clock) for _ in range(3)] == [30, 60, 60]

    clock.now += breaker.cooldown_s - 1
    assert breaker.state is CircuitBreakerState.OPEN  # not after the base 15 s
    clock.now += 1
    assert await breaker.admit() is not None
    await breaker.record_success()
    assert breaker.state is CircuitBreakerState.CLOSED


@pytest.mark.asyncio
async def test_a_breaker_that_stayed_closed_for_a_window_starts_again_from_the_base_cooldown():
    clock = Clock()
    breaker = _breaker(clock)
    for _ in range(5):
        await breaker.record_failure()
    await _fail_test_call(breaker, clock)
    clock.now += breaker.cooldown_s
    assert await breaker.admit() is not None
    await breaker.record_success()

    for _ in range(5):  # at once: it has not been healthy for long
        await breaker.record_failure()
    assert breaker.cooldown_s == 60

    clock.now += 60
    assert await breaker.admit() is not None
    await breaker.record_success()
    clock.now += 60  # a whole window closed
    for _ in range(5):
        await breaker.record_failure()
    assert breaker.cooldown_s == COOLDOWN_S


@pytest.mark.asyncio
async def test_a_late_success_does_not_close_an_open_breaker():
    clock = Clock()
    breaker = _breaker(clock)
    long_call = await breaker.admit()
    for _ in range(5):
        await breaker.record_failure()
    await breaker.record_success(long_call)  # a call let in before it opened
    assert breaker.state is CircuitBreakerState.OPEN
    await breaker.record_success()  # the same, from a caller that keeps no admissions
    assert breaker.state is CircuitBreakerState.OPEN


@pytest.mark.asyncio
async def test_only_the_test_call_closes_a_half_open_breaker():
    """A long call let in while closed must not close the breaker while the real test call is still out."""
    clock = Clock()
    breaker = _breaker(clock)
    long_call = await breaker.admit()
    for _ in range(5):
        await breaker.record_failure()
    clock.now += COOLDOWN_S
    test_call = await breaker.admit()
    assert test_call is not None and breaker.state is CircuitBreakerState.HALF_OPEN

    await breaker.record_success(long_call)
    assert breaker.state is CircuitBreakerState.HALF_OPEN
    assert await breaker.admit() is None  # the test slot is still the test call's
    await breaker.record_success(test_call)
    assert breaker.state is CircuitBreakerState.CLOSED


async def _overdue_test_call(breaker: CircuitBreaker, clock: Clock):
    """Open the breaker, let a test call out, and keep it out past the half-open timeout."""
    for _ in range(5):
        await breaker.record_failure()
    clock.now += breaker.cooldown_s
    test_call = await breaker.admit()
    assert test_call is not None and test_call.test_round is not None
    clock.now += breaker._half_open_timeout  # still running: the breaker opens for a new test
    assert breaker.state is CircuitBreakerState.OPEN
    return test_call


@pytest.mark.asyncio
async def test_an_overdue_test_calls_success_still_closes_the_half_open_breaker():
    """A healthy reply that outlasts the half-open timeout is still the verdict (SK-P2-7)."""
    clock = Clock()
    breaker = _breaker(clock)
    first_test = await _overdue_test_call(breaker, clock)
    clock.now += breaker.cooldown_s
    assert await breaker.admit() is not None  # the next round's test call is out too

    await breaker.record_success(first_test)
    assert breaker.state is CircuitBreakerState.CLOSED


@pytest.mark.asyncio
async def test_an_overdue_test_calls_success_closes_the_breaker_it_timed_out_of():
    clock = Clock()
    breaker = _breaker(clock)
    first_test = await _overdue_test_call(breaker, clock)

    await breaker.record_success(first_test)  # before the new cooldown ends
    assert breaker.state is CircuitBreakerState.CLOSED


@pytest.mark.asyncio
async def test_an_overdue_test_calls_success_after_a_later_test_call_failed_is_no_verdict():
    clock = Clock()
    breaker = _breaker(clock)
    first_test = await _overdue_test_call(breaker, clock)
    await _fail_test_call(breaker, clock)  # the newer verdict: still failing

    await breaker.record_success(first_test)
    assert breaker.state is CircuitBreakerState.OPEN
    clock.now += breaker.cooldown_s
    assert breaker.state is CircuitBreakerState.HALF_OPEN
    await breaker.record_success(first_test)
    assert breaker.state is CircuitBreakerState.HALF_OPEN


@pytest.mark.asyncio
async def test_a_test_call_from_before_the_breaker_closed_and_opened_again_is_no_verdict():
    clock = Clock()
    breaker = _breaker(clock)
    first_test = await _overdue_test_call(breaker, clock)
    clock.now += breaker.cooldown_s
    second_test = await breaker.admit()
    await breaker.record_success(second_test)
    assert breaker.state is CircuitBreakerState.CLOSED
    for _ in range(5):  # failing again
        await breaker.record_failure()

    await breaker.record_success(first_test)
    assert breaker.state is CircuitBreakerState.OPEN


@pytest.mark.asyncio
async def test_through_a_gate_a_provider_whose_healthy_calls_outlast_the_half_open_timeout_closes():
    """Every call lasts 200 s, longer than the 150 s half-open timeout; a new one arrives every 10 s."""
    clock = Clock()
    breaker = _breaker(clock, half_open_timeout_s=150)
    board = BreakerBoard({"anthropic": breaker})
    for _ in range(5):
        await breaker.record_failure()
    running: list[tuple[float, Gate]] = []
    start = clock.now
    for step in range(0, 600, 10):
        clock.now = start + step
        for ended in [call for call in running if call[0] <= clock.now]:
            running.remove(ended)
            await ended[1].succeeded()
        gate = board.gate("anthropic", tenant=f"tenant-{step}")
        if await gate.admit():
            running.append((clock.now + 200, gate))
    assert breaker.state is CircuitBreakerState.CLOSED


@pytest.mark.asyncio
async def test_a_success_without_an_admission_closes_only_a_half_open_breaker():
    """The MCP gateway keeps no admissions: its success is taken as the test call's, but not while open."""
    clock = Clock()
    breaker = _breaker(clock)
    for _ in range(5):
        await breaker.record_failure()
    await breaker.record_success()
    assert breaker.state is CircuitBreakerState.OPEN
    clock.now += COOLDOWN_S
    assert breaker.state is CircuitBreakerState.HALF_OPEN
    await breaker.record_success()
    assert breaker.state is CircuitBreakerState.CLOSED


@pytest.mark.asyncio
async def test_through_a_gate_a_late_success_leaves_the_half_open_breaker_to_its_test_call():
    clock = Clock()
    board = BreakerBoard({"anthropic": _breaker(clock)})
    long_call = board.gate("anthropic", tenant="tenant-a")
    assert await long_call.admit()
    breaker = board.deployment("anthropic")
    for _ in range(5):
        await breaker.record_failure()
    clock.now += COOLDOWN_S
    test_call = board.gate("anthropic", tenant="tenant-b")
    assert await test_call.admit()

    await long_call.succeeded()
    assert breaker.state is CircuitBreakerState.HALF_OPEN
    await test_call.succeeded()
    assert breaker.state is CircuitBreakerState.CLOSED


class P:
    def __init__(self, provider_id: str):
        self.provider_id = provider_id


def _overloaded() -> ProviderError:
    return ProviderError.from_status("anthropic", 529, "Overloaded", error_type="overloaded_error")


@pytest.mark.asyncio
async def test_one_models_failures_leave_the_other_models_at_the_provider_alone():
    board = BreakerBoard({"anthropic": CircuitBreaker("anthropic", failure_threshold=2, cooldown_seconds=30)})
    chain = FailoverChain(board, RetryBudget(10))

    async def overloaded(provider):
        raise _overloaded()

    for _ in range(2):
        with pytest.raises(ProvidersExhausted):
            await chain.execute([P("anthropic")], overloaded, model_for=lambda p: "claude-opus-5")
    assert board.deployment("anthropic", "claude-opus-5").state is CircuitBreakerState.OPEN
    assert board.deployment("anthropic").state is CircuitBreakerState.CLOSED
    assert board.deployment("anthropic", "claude-haiku-5-5").state is CircuitBreakerState.CLOSED


@pytest.mark.asyncio
async def test_the_deployment_breakers_are_bounded_and_keep_the_open_ones():
    board = BreakerBoard({"anthropic": CircuitBreaker("anthropic", failure_threshold=1, cooldown_seconds=30)})
    await board.deployment("anthropic", "claude-opus-5").record_failure()
    for n in range(MAX_DEPLOYMENT_BREAKERS + 50):
        board.deployment("anthropic", f"claude-made-up-{n}")
    assert len(board._deployments) == MAX_DEPLOYMENT_BREAKERS
    assert board.deployment("anthropic", "claude-opus-5").state is CircuitBreakerState.OPEN


@pytest.mark.asyncio
async def test_a_full_connection_pool_never_charges_the_breaker():
    breaker = CircuitBreaker("openai", failure_threshold=1, cooldown_seconds=30)
    chain = FailoverChain({"openai": breaker}, RetryBudget(10))

    async def pool_full(provider):
        raise ProviderError.pool_full("openai")

    for _ in range(5):
        with pytest.raises(ProvidersExhausted) as refused:
            await chain.execute([P("openai")], pool_full)
        assert [e.code for e in refused.value.held_back] == ["gateway_overloaded"]
    assert breaker.state is CircuitBreakerState.CLOSED


def _no_connection_in_time(request):
    raise httpx2.ConnectTimeout("no connection within the connect timeout")


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_connect_timeouts_at_anthropic_open_the_shared_breaker_whoever_made_them(stream):
    """A connect timeout means nothing reached Anthropic, for anyone: it counts for every tenant, as a refusal does.

    It used to be a 504 like a read timeout, counted against the calling
    tenant only: a black-holed Anthropic stayed in routing, and every new
    tenant waited out five connect timeouts before its own breaker opened.
    """
    adapter = AnthropicAdapter(base_url="http://t/v1", api_key="k",
                               http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(_no_connection_in_time)))
    breaker = CircuitBreaker("anthropic", failure_threshold=5, cooldown_seconds=30)
    chain = FailoverChain({"anthropic": breaker}, RetryBudget(10))
    request = InferRouteRequest(model="claude-sonnet-5-5", messages=[{"role": "user", "content": "hi"}])
    attempts = 0

    async def call(provider):
        nonlocal attempts
        attempts += 1
        if stream:
            async for _ in adapter.stream(request):
                pass
        return await adapter.complete(request)

    for tenant in range(8):
        with pytest.raises((ProvidersExhausted, NoProviderAvailable)):
            await chain.execute([P("anthropic")], call, tenant=f"tenant-{tenant}")
    assert breaker.state is CircuitBreakerState.OPEN
    assert attempts == 5  # the sixth tenant on is refused without a connect wait
