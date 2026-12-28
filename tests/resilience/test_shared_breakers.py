"""Whose failures open the breaker every tenant shares (WIRE-R1, WIRE-R3), and what the gauge shows (RUN-O7).

Before: any five failures opened it, so one tenant whose prompts made the
server answer 500 refused the provider to everyone; and a timeout counted
only against its own tenant, so a provider that took every call and never
answered stayed open for all of them, each paying for five such calls.
"""
import asyncio

import anyio
import pytest
from prometheus_client import REGISTRY

from app.adapters.errors import FailureKind, ProviderError
from app.adapters.stream_events import StreamStart
from app.gateway.models import InferRouteRequest, InferRouteResponse, InferRouteUsage
from app.resilience.billable_attempts import collect_billable_attempts
from app.resilience import breakers as breakers_module
from app.resilience.breakers import BreakerBoard
from app.resilience.call_progress import request_went_out, tracking_attempt, tracking_progress
from app.resilience.circuit_breaker import MAX_SOURCES_PER_SLICE, CircuitBreaker, CircuitBreakerState, FailureWindow
from app.resilience.failover import FailoverChain, NoProviderAvailable, ProvidersExhausted
from app.resilience.retry_budget import RetryBudget
from app.routing.provider_registry import ProviderRegistry
from app.routing.routing_service import TENANT_HEADER, RoutingService
from tests.fake_clock import FakeClock

CLOSED, OPEN, HALF_OPEN = CircuitBreakerState.CLOSED, CircuitBreakerState.OPEN, CircuitBreakerState.HALF_OPEN
COOLDOWN_S = 15


class P:
    def __init__(self, provider_id: str = "p"):
        self.provider_id = provider_id


def _breaker(clock: FakeClock, name: str = "p", **settings) -> CircuitBreaker:
    options = dict(failure_threshold=5, cooldown_seconds=COOLDOWN_S, clock=clock, failure_rate=0.5,
                   minimum_calls=10, window_s=60, max_cooldown_s=240, half_open_timeout_s=150)
    options.update(settings)
    return CircuitBreaker(name, **options)


def _server_error() -> ProviderError:
    return ProviderError.from_status("p", 500, "boom")


def _timeout() -> ProviderError:
    return ProviderError.no_answer("p", "timed out waiting for the provider", model="m")


class Gateway:
    """One provider behind a failover chain; `fails` maps a tenant to the error its calls end in."""

    def __init__(self, **settings):
        self.clock = FakeClock()
        self.shared = _breaker(self.clock, **settings)
        self.board = BreakerBoard({"p": self.shared})
        self.chain = FailoverChain(self.board, RetryBudget(100))
        self.fails: dict[str, ProviderError] = {}
        self.sent: list[str] = []

    async def call(self, tenant: str) -> str:
        async def action(provider):
            self.sent.append(tenant)
            if tenant in self.fails:
                raise self.fails[tenant]
            return "ok"

        try:
            return await self.chain.execute([P()], action, tenant=tenant)
        except NoProviderAvailable:
            return "refused"
        except (ProvidersExhausted, ProviderError):
            return "failed"


# ----------------------------------------------------------------------
# One tenant alone
# ----------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [_server_error(), _timeout(), ProviderError.from_status("p", 529, "Overloaded")])
async def test_one_tenants_failures_open_its_own_breaker_and_never_the_shared_one(error):
    gateway = Gateway()
    gateway.fails["a"] = error
    assert [await gateway.call("a") for _ in range(7)] == ["failed"] * 5 + ["refused"] * 2
    assert gateway.shared.state is CLOSED
    assert await gateway.call("b") == "ok"
    assert gateway.sent == ["a"] * 5 + ["b"]


@pytest.mark.asyncio
async def test_a_tenants_string_of_failures_and_one_unlucky_call_of_anothers_is_not_enough():
    gateway = Gateway()
    gateway.fails["a"] = _server_error()
    for _ in range(5):
        await gateway.call("a")
    gateway.fails["b"] = _server_error()
    assert await gateway.call("b") == "failed"
    assert gateway.shared.state is CLOSED
    del gateway.fails["b"]
    assert await gateway.call("b") == "ok"


@pytest.mark.asyncio
@pytest.mark.parametrize("in_flight", [9, 10, 30, 200])
async def test_nor_is_one_unlucky_call_after_many_a_tenant_had_in_flight_at_once(in_flight):
    """Its own breaker opens at five, but calls already out still count here: with one of B's, 100% had failed."""
    gateway = Gateway()
    gates = [gateway.board.gate("p", tenant="a") for _ in range(in_flight)]
    for gate in gates:
        assert await gate.admit()
    for gate in gates:
        await gate.failed()
    gateway.fails["b"] = _server_error()
    assert await gateway.call("b") == "failed"
    assert gateway.shared.state is CLOSED
    assert await gateway.call("c") == "ok"


@pytest.mark.asyncio
@pytest.mark.parametrize("others_calls, state", [(4, CLOSED), (5, OPEN)])
async def test_by_rate_the_other_tenants_must_have_made_half_of_the_fewest_calls(others_calls, state):
    breaker = _breaker(FakeClock())
    for _ in range(20):
        await breaker.record_failure(source="a")
    for _ in range(others_calls):
        await breaker.record_success(source="a")  # breaks the string of failures, so that only the rate can open it
        await breaker.record_failure(source="b")
    assert breaker.state is state


@pytest.mark.asyncio
async def test_a_flood_of_one_tenants_failures_cannot_open_it_by_rate_while_the_others_are_served():
    """60 bad calls of one tenant, 20 good and 1 bad of the others: 75% failed, and nearly all by one tenant."""
    gateway = Gateway()
    for n in range(60):
        await gateway.shared.record_failure(source="a")
        if n % 3 == 0:
            await gateway.shared.record_success(source=f"tenant-{n % 4}")
    await gateway.shared.record_failure(source="b")
    assert gateway.shared.state is CLOSED


# ----------------------------------------------------------------------
# Several tenants
# ----------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [_server_error(), _timeout()])
async def test_failures_of_several_tenants_open_the_shared_breaker_for_everyone(error):
    gateway = Gateway()
    tenants = [f"t{n}" for n in range(20)]
    gateway.fails = dict.fromkeys(tenants, error)
    results = [await gateway.call(tenant) for tenant in tenants]
    assert results == ["failed"] * 5 + ["refused"] * 15
    assert gateway.shared.state is OPEN and len(gateway.sent) == 5


@pytest.mark.asyncio
async def test_two_tenants_are_enough():
    gateway = Gateway()
    gateway.fails = {"a": _timeout(), "b": _server_error()}
    for tenant in ("a", "b", "a", "b"):
        assert await gateway.call(tenant) == "failed"
    assert gateway.shared.state is CLOSED
    await gateway.call("a")
    assert gateway.shared.state is OPEN


@pytest.mark.asyncio
async def test_two_tenants_failing_every_other_call_open_it_by_rate():
    breaker = _breaker(FakeClock())
    for n in range(4):
        await breaker.record_failure(source="ab"[n % 2])
        await breaker.record_success(source="ab"[n % 2])
    await breaker.record_failure(source="a")
    assert breaker.state is CLOSED  # 9 calls: under the minimum
    await breaker.record_success(source="b")
    await breaker.record_failure(source="b")
    assert breaker.state is OPEN


@pytest.mark.asyncio
async def test_a_threshold_of_one_still_needs_two_tenants():
    breaker = _breaker(FakeClock(), failure_threshold=1)
    await breaker.record_failure(source="a")
    assert breaker.state is CLOSED
    await breaker.record_failure(source="b")
    assert breaker.state is OPEN


@pytest.mark.asyncio
async def test_calls_their_callers_cut_off_close_the_provider_to_nobody():
    """A written limit, kept on purpose (SK2-ROUTE-5): the chain cannot tell a hang from a model that is thinking.

    Counted as failures, the short deadlines of tenants a and b would refuse a healthy provider to c.
    """
    gateway = Gateway()

    async def thinks_for_minutes(provider):
        await asyncio.Event().wait()

    for tenant in ("a", "b") * 10:
        with anyio.move_on_after(0) as deadline:
            await gateway.chain.execute([P()], thinks_for_minutes, tenant=tenant)
        assert deadline.cancelled_caught
    assert gateway.shared.state == CLOSED
    assert [await gateway.call(tenant) for tenant in ("a", "b", "c")] == ["ok"] * 3


@pytest.mark.asyncio
async def test_failures_that_belong_to_no_tenant_count_in_full():
    """The gateway's own calls, and a tenant's own breaker: whose they are says nothing."""
    breaker = _breaker(FakeClock())
    for _ in range(5):
        await breaker.record_failure()
    assert breaker.state is OPEN


def test_the_window_counts_a_bounded_number_of_tenants_apart():
    window = FailureWindow(60, FakeClock())
    for n in range(MAX_SOURCES_PER_SLICE + 10):
        window.add(failed=True, source=f"t{n}")
    tallies = window.by_source()
    assert len(tallies) == MAX_SOURCES_PER_SLICE + 1  # the last ten together
    assert sum(t.failures for t in tallies.values()) == MAX_SOURCES_PER_SLICE + 10


def test_the_window_forgets_the_slices_it_no_longer_counts():
    window = FailureWindow(60, clock := FakeClock())
    for _ in range(100):
        window.add(failed=True, source="t")
        clock.advance(6)  # one slice
    assert len(window._slices) == 10


def test_the_window_keeps_one_slice_for_all_the_calls_in_it_and_drops_it_whole():
    window = FailureWindow(60, clock := FakeClock(1_200.0))
    for _ in range(5):
        window.add(failed=True, source="t")
        clock.advance(1)
    assert len(window._slices) == 1
    clock.advance(54)  # 59 s after the first
    assert window.total().failures == 5
    clock.advance(1)
    assert window.total().failures == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("apart_s, opens", [(54.0, True), (54.25, False)])
async def test_the_window_moves_on_by_tenths(apart_s, opens):
    # The nine failed at the end of a slice of 6 s. The tenth slice after it begins 54.25 s later, and lets them go.
    breaker = _breaker(clock := FakeClock(1_798_400_040.0 + 5.75), failure_threshold=100)
    for _ in range(9):
        await breaker.record_failure()
    clock.advance(apart_s)
    await breaker.record_failure()
    assert (breaker.state is OPEN) is opens


@pytest.mark.asyncio
async def test_what_failed_before_an_opening_does_not_open_the_breaker_again():
    breaker = _breaker(clock := FakeClock())
    for _ in range(5):
        await breaker.record_failure()
    clock.advance(COOLDOWN_S)
    await breaker.record_success(await breaker.admit())
    for _ in range(4):
        await breaker.record_success()
    await breaker.record_failure()  # 1 of 5 since it closed; with the 5 before it, 6 of 10
    assert breaker.state is CLOSED


@pytest.mark.asyncio
async def test_the_rate_counts_from_the_fewest_calls_on():
    breaker = _breaker(FakeClock(), failure_threshold=100)  # so that only the rate can open it
    for _ in range(5):
        await breaker.record_success()
    for _ in range(5):
        assert breaker.state is CLOSED
        await breaker.record_failure()
    assert breaker.state is OPEN


def test_the_total_is_the_sum_over_the_tenants_and_leaves_the_window_with_them():
    window = FailureWindow(60, clock := FakeClock())
    window.add(failed=True, source="a")
    clock.advance(30)
    window.add(failed=False, source="b")
    window.add(failed=True, source="a")
    assert (window.total().calls, window.total().failures) == (3, 2)
    clock.advance(30)  # nothing is counted after it, so the old slice is still in the table
    assert (window.total().calls, window.total().failures) == (2, 1)
    assert {source: (t.calls, t.failures) for source, t in window.by_source().items()} == {"a": (1, 1), "b": (1, 0)}


@pytest.mark.asyncio
async def test_a_failed_call_looks_at_each_tenant_only_once_the_calls_together_fail_at_the_rate(monkeypatch):
    """Each failure summed every tenant's calls: 1.4 ms of event-loop time with a thousand of them, on every one."""
    breaker = _breaker(FakeClock())
    asked, by_source = [], FailureWindow.by_source
    monkeypatch.setattr(FailureWindow, "by_source", lambda window: asked.append(1) or by_source(window))
    for n in range(20):
        await breaker.record_success(source=f"t{n}")
    for n in range(19):  # one short of half the calls
        await breaker.record_failure(source=f"t{n}")
        await breaker.record_success(source="served")
    assert asked == [] and breaker.answering and breaker.state is CLOSED


@pytest.mark.asyncio
async def test_a_tenants_own_breaker_tests_the_provider_with_one_call_and_then_waits_twice_as_long():
    gateway = Gateway()
    gateway.fails["a"] = _server_error()
    for _ in range(5):
        await gateway.call("a")
    gateway.clock.advance(COOLDOWN_S)
    assert await gateway.call("a") == "failed"  # the test call
    with pytest.raises(NoProviderAvailable, match="after its own calls failed") as refused:
        await gateway.chain.execute([P()], None, tenant="a")
    assert refused.value.retry_after_s == 2 * COOLDOWN_S


# ----------------------------------------------------------------------
# Half-open: one tenant cannot keep it shut either
# ----------------------------------------------------------------------


async def _open_for_all(gateway: Gateway) -> None:
    for source in ("x", "y", "x", "y", "x"):
        await gateway.shared.record_failure(source=source)
    assert gateway.shared.state is OPEN


@pytest.mark.asyncio
async def test_a_tenant_whose_test_call_failed_leaves_the_next_test_to_the_others():
    gateway = Gateway()
    await _open_for_all(gateway)
    gateway.fails["a"] = _server_error()
    gateway.clock.advance(COOLDOWN_S)
    assert await gateway.call("a") == "failed"  # the test call
    gateway.clock.advance(2 * COOLDOWN_S)
    assert gateway.shared.state is HALF_OPEN
    assert await gateway.call("a") == "refused"  # the next test is the others'
    assert await gateway.call("b") == "ok"
    assert gateway.shared.state is CLOSED


@pytest.mark.asyncio
async def test_with_no_other_tenant_calling_it_gets_its_turn_one_cooldown_later_and_is_told_when():
    gateway = Gateway()
    await _open_for_all(gateway)
    gateway.fails["a"] = _server_error()
    gateway.clock.advance(COOLDOWN_S)
    await gateway.call("a")
    assert gateway.shared.seconds_until_admitted("a") == 3 * COOLDOWN_S  # its 30 s cooldown, then the others' 15 s
    assert gateway.shared.seconds_until_admitted("b") == 2 * COOLDOWN_S
    gateway.clock.advance(2 * COOLDOWN_S)
    assert gateway.shared.seconds_until_admitted("a") == COOLDOWN_S
    gateway.clock.advance(COOLDOWN_S)
    del gateway.fails["a"]
    assert await gateway.call("a") == "ok"
    assert gateway.shared.state is CLOSED


@pytest.mark.asyncio
async def test_a_test_call_that_proved_nothing_does_not_cost_its_tenant_the_next_test():
    breaker = _breaker(clock := FakeClock(), failure_threshold=1)
    await breaker.record_failure()
    clock.advance(COOLDOWN_S)
    await breaker.record_no_verdict(await breaker.admit("a"))
    assert await breaker.admit("a") is not None


@pytest.mark.asyncio
async def test_a_call_let_in_before_the_breaker_opened_neither_opens_it_again_nor_lengthens_its_cooldown():
    """100 calls out at a hung provider time out one by one after it opened: each used to push the test back."""
    gateway = Gateway()
    late = [gateway.board.gate("p", tenant="a") for _ in range(2)]
    for gate in late:
        assert await gate.admit()
    await _open_for_all(gateway)
    gateway.clock.advance(COOLDOWN_S - 1)
    await late[0].failed()
    gateway.clock.advance(1)
    assert gateway.shared.state is HALF_OPEN  # on time
    await late[1].failed()
    assert gateway.shared.state is HALF_OPEN  # the test call decides, not this one


# ----------------------------------------------------------------------
# An error of the gateway's own, once a reply arrived
# ----------------------------------------------------------------------


class BreaksOnItsReply:
    """An adapter whose request reaches the provider (or not), and which then fails on its own bug."""

    def __init__(self, *, sent: bool = True, status: int = 200):
        self.sent, self.status, self.calls = sent, status, 0

    def _fail(self):
        self.calls += 1
        request = request_went_out() if self.sent else None
        if request is not None and self.status >= 400:
            request.not_billed()
        raise KeyError("a bug, reading the reply")

    async def complete(self, request, extra_headers=None):
        self._fail()

    async def stream(self, request, extra_headers=None):
        self._fail()
        yield


def _service(*adapters) -> RoutingService:
    registry = ProviderRegistry(strategy_name="round_robin")
    for n, adapter in enumerate(adapters):
        registry.register(f"p{n}", adapter, "http://p", default_model="m")
    service = RoutingService(registry)
    for provider in registry.get_all():
        service.register_circuit_breaker(provider.provider_id, CircuitBreaker(provider.provider_id))
    return service


def _request() -> InferRouteRequest:
    return InferRouteRequest(model="m", messages=[{"role": "user", "content": "hi"}])


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_the_gateways_own_failure_on_a_reply_is_charged_once_and_opens_no_breaker(stream):
    adapters = [BreaksOnItsReply(), BreaksOnItsReply()]
    service = _service(*adapters)
    call = service.open_stream if stream else service.route
    for _ in range(6):
        with tracking_progress() as progress, collect_billable_attempts() as billable:
            with pytest.raises(ProviderError) as failed:
                await call(_request(), {TENANT_HEADER: "a"})
        assert failed.value.billable and billable == [failed.value]  # charged, and sent to no second provider
        assert failed.value.model == "m" and "bug" not in failed.value.message
        assert progress.sent and progress.in_doubt == 1  # the call's own progress heard of it
    assert sum(adapter.calls for adapter in adapters) == 6
    assert {s["circuit_breaker"] for s in service.get_provider_status()} == {"CLOSED"}


@pytest.mark.asyncio
@pytest.mark.parametrize("adapter", [BreaksOnItsReply(sent=False), BreaksOnItsReply(status=503)])
async def test_an_error_before_anything_was_billed_still_moves_on_to_the_next_provider(adapter):
    class Fine:
        async def complete(self, request, extra_headers=None):
            return InferRouteResponse(content="ok", model="m", provider="p1",
                                      usage=InferRouteUsage(input_tokens=1, output_tokens=1))

    service = _service(adapter, Fine())
    for _ in range(2):  # round robin: each provider is first once
        assert (await service.route(_request(), {TENANT_HEADER: "a"})).content == "ok"
    assert adapter.calls == 1


@pytest.mark.asyncio
async def test_a_stream_the_gateway_fails_on_part_way_charges_no_breaker():
    class Streams:
        async def stream(self, request, extra_headers=None):
            yield StreamStart("s", "m")

    service = _service(Streams())
    for _ in range(6):
        opened = await service.open_stream(_request(), {TENANT_HEADER: "a"})
        await opened.aclose(KeyError("a bug, translating an event"))
    assert service.get_provider_status()[0]["circuit_breaker"] == "CLOSED"
    for _ in range(5):
        opened = await service.open_stream(_request(), {TENANT_HEADER: "a"})
        await opened.aclose(ProviderError("p0", FailureKind.PROVIDER, 502, "the connection dropped"))
    assert service._circuit_breakers["p0"]._failure_count == 1  # the provider's failure still counts


def test_an_attempts_progress_is_told_to_its_call_and_kept_apart_from_the_next_attempts():
    with tracking_progress() as call:
        with tracking_attempt() as first:
            request_went_out().not_billed()
        with tracking_attempt() as second:
            request_went_out()
    assert (first.sent, first.in_doubt) == (True, 0)
    assert (second.sent, second.in_doubt) == (True, 1)
    assert (call.sent, call.in_doubt) == (True, 1)


# ----------------------------------------------------------------------
# The gauge
# ----------------------------------------------------------------------


def _gauge(label: str) -> float | None:
    return REGISTRY.get_sample_value("inferroute_circuit_breaker_state", {"provider": label})


def _labels(provider_id: str) -> set[str]:
    return {sample.labels["provider"] for metric in REGISTRY.collect() for sample in metric.samples
            if sample.name == "inferroute_circuit_breaker_state" and sample.labels["provider"].startswith(provider_id)}


@pytest.mark.asyncio
async def test_a_breaker_nobody_calls_stops_showing_open_when_its_cooldown_ends():
    clock = FakeClock()
    breaker = _breaker(clock, "gauge_idle", failure_threshold=1)
    await breaker.record_failure()
    assert _gauge("gauge_idle") == 1
    clock.advance(COOLDOWN_S)
    assert _gauge("gauge_idle") == 2
    assert breaker._state is OPEN  # the scrape read the state and changed nothing


@pytest.mark.asyncio
async def test_no_model_name_a_caller_typed_becomes_a_label():
    service = _service(BreaksOnItsReply())
    service._registry.get_all()[0].provider_id = "gauge_names"
    board = service._breakers
    service.register_circuit_breaker("gauge_names", _breaker(FakeClock(), "gauge_names", failure_threshold=1))
    for n in range(5):
        board.deployment("gauge_names", f"claude-made-up-{n}")
    opus = board.deployment("gauge_names", "claude-opus-5")
    board.tenant("gauge_names", "claude-made-up-1", "a-tenants-id", create=True)
    assert _labels("gauge_names") == {"gauge_names", "gauge_names/other", "gauge_names/claude-opus-5"}
    await opus.record_failure()
    await board.deployment("gauge_names", "claude-made-up-3").record_failure()
    assert (_gauge("gauge_names"), _gauge("gauge_names/other"), _gauge("gauge_names/claude-opus-5")) == (0, 1, 1)


@pytest.mark.asyncio
async def test_a_lone_tenant_refused_by_its_own_breaker_shows_as_open_until_another_is_served():
    gateway = Gateway()
    gateway.board.report("p")
    gateway.fails["a"] = _server_error()
    for _ in range(5):
        await gateway.call("a")
    assert gateway.shared.state is CLOSED
    assert gateway.board.state_of("p") is OPEN and _gauge("p") == 1  # nobody is served: an operator must hear of it
    assert await gateway.call("b") == "ok"
    assert gateway.board.state_of("p") is CLOSED and _gauge("p") == 0
    assert gateway.board.state_of("p", "never-called") is CLOSED


@pytest.mark.asyncio
async def test_a_family_shows_its_own_providers_breakers_and_no_other_familys():
    board = BreakerBoard({name: _breaker(FakeClock(), name, failure_threshold=1) for name in ("fam_a", "fam_b")})
    for name in ("fam_a", "fam_b"):
        board.deployment(name, "claude-opus-5")
        board.deployment(name, "claude-haiku-5-5")
    await board.deployment("fam_a", "claude-opus-5").record_failure()
    assert _gauge("fam_a/claude-opus-5") == 1
    assert _gauge("fam_b/claude-opus-5") == 0 and _gauge("fam_a/claude-haiku-5-5") == 0


@pytest.mark.asyncio
async def test_a_scrape_reads_each_tenants_breaker_once_however_many_models_are_named(monkeypatch):
    """It read the whole table for every deployment: over 2 s with both tables full, some of it on the event loop."""
    board = BreakerBoard({"p": _breaker(FakeClock())})
    for n in range(20):
        board.deployment("p", f"m{n}")
        await board.tenant("p", f"m{n}", f"t{n}", create=True).record_failure()
    read = []
    monkeypatch.setattr(CircuitBreaker, "state_now", property(lambda self: read.append(self.provider_id) or CLOSED))
    assert board._state_of_family("p", "other") is CLOSED
    assert sum(name.endswith("for one tenant") for name in read) == 20


@pytest.mark.asyncio
async def test_a_tenants_breaker_that_was_evicted_no_longer_shows(monkeypatch):
    monkeypatch.setattr(breakers_module, "MAX_TENANT_BREAKERS", 2)
    board = BreakerBoard({"p": _breaker(FakeClock())})
    for tenant in ("a", "b"):
        await _open(board.tenant("p", None, tenant, create=True))
    board.deployment("p", "m")
    board.tenant("p", "m", "a", create=True)  # closed, so it is this one that goes, and its deployment's entry
    assert board._tenants_of == {("p", ""): {t: board.tenant("p", None, t, create=False) for t in ("a", "b")}}
    await _open(third := board.tenant("p", "m", "a", create=True))
    assert third.state is OPEN and board.state_of("p") is OPEN
    assert sum(len(tenants) for tenants in board._tenants_of.values()) == len(board._tenants) == 2


async def _open(breaker: CircuitBreaker) -> None:
    for _ in range(5):
        await breaker.record_failure()


def test_health_reports_the_state_callers_meet():
    service = _service(BreaksOnItsReply())
    own = service._breakers.tenant("p0", None, "a", create=True)
    for _ in range(5):
        asyncio.run(own.record_failure())
    assert service.get_provider_status()[0]["circuit_breaker"] == "OPEN"
