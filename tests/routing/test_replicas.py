"""Replica policies (round_robin, least_outstanding, prefix_aware) and failover."""
import asyncio
import json
import math

import anyio
import httpx
import pytest

from app.core.config import settings
from app.adapters.base import UNSURE
from app.adapters.errors import FailureKind, ProviderError, ProviderUnreachable
from app.adapters.stream_events import StreamStart

from app.adapters.vllm import VLLMAdapter
from app.gateway.errors import from_routing_failure
from app.gateway.models import InferRouteMessage, InferRouteRequest, InferRouteResponse, InferRouteUsage
from app.observability.metrics import circuit_breaker_state
from app.resilience.breakers import TENANT_HEADER, is_one_replicas
from app.resilience.circuit_breaker import CircuitBreaker, CircuitBreakerState
from app.resilience.failover import NoProviderAvailable, ProvidersExhausted
from app.routing import replicas as replicas_module
from app.routing.health_checker import HealthChecker
from app.routing.provider_registry import ProviderRegistry
from app.routing.routing_service import RoutingService
from app.routing.replicas import (
    HashRing,
    Replica,
    ReplicaPool,
    VLLMReplicaAdapter,
    prefix_key,
)
from tests.fake_clock import FakeClock


def req(system: str, user: str = "q") -> InferRouteRequest:
    return InferRouteRequest(model="auto", messages=[
        InferRouteMessage(role="system", content=system),
        InferRouteMessage(role="user", content=user),
    ])


def pool(n=4, policy="prefix_aware", **kw) -> ReplicaPool:
    return ReplicaPool(replicas=[Replica(f"r{i}", adapter=None) for i in range(n)], policy=policy, **kw)


# --- policies ---------------------------------------------------------------

def test_round_robin_cycles():
    p = pool(3, "round_robin")
    assert [p.pick(req("s")).replica_id for _ in range(6)] == ["r0", "r1", "r2"] * 2


def test_least_outstanding_picks_min():
    p = pool(3, "least_outstanding")
    p.replicas[0].in_flight, p.replicas[1].in_flight, p.replicas[2].in_flight = 5, 1, 3
    assert p.pick(req("s")).replica_id == "r1"


def test_prefix_aware_is_sticky_for_same_prefix():
    p = pool(4)
    system = "You are an agent. " * 200  # long shared prefix
    picks = {p.pick(req(system, user=f"question {i}")).replica_id for i in range(50)}
    assert len(picks) == 1  # different user turns, same replica


def test_prefix_key_ignores_text_past_prefix_chars():
    system = "x" * 5000
    assert prefix_key(req(system, "a").messages, 2048) == prefix_key(req(system, "b").messages, 2048)
    assert prefix_key(req("short", "a").messages, 2048) != prefix_key(req("short", "b").messages, 2048)


@pytest.mark.parametrize("chars", [1, 5, 20, 21, 22, 23, 40, 60, 1000])
def test_a_prefix_key_is_the_prompts_first_characters_wherever_they_are_cut(chars):
    messages = req("be brief", "what is it").messages
    whole = "<|system|>be brief\n<|user|>what is it\n"
    assert prefix_key(messages, chars) == whole[:chars]


def test_prefix_aware_spreads_different_prefixes():
    p = pool(4)
    owners = [p.owner_of(req(f"agent {i} system prompt")) for i in range(400)]
    counts = {rid: owners.count(rid) for rid in {"r0", "r1", "r2", "r3"}}
    # 100 virtual nodes per replica: each replica owns a fair share (25% ± 10 points).
    assert all(60 <= c <= 140 for c in counts.values()), counts


def test_prefix_aware_respects_load_bound():
    p = pool(4, bounded_load_eps=0.25)
    hot = req("hot prefix " * 300)
    owner = p.owner_of(hot)
    placed = []
    for _ in range(40):  # a burst on one prefix, nothing finishes
        r = p.pick(hot)
        r.in_flight += 1
        placed.append(r.replica_id)
    bound = math.ceil(1.25 * 40 / 4)
    assert max(r.in_flight for r in p.replicas) <= bound
    assert placed[0] == owner and placed.count(owner) == max(placed.count(x) for x in set(placed))


def test_ring_moves_only_about_one_nth_when_a_replica_is_removed():
    keys = [f"prefix-{i}" for i in range(2000)]
    full = HashRing(["r0", "r1", "r2", "r3"])
    reduced = HashRing(["r0", "r1", "r2"])
    moved = sum(1 for k in keys if full.owner(k) != reduced.owner(k))
    owned_by_removed = sum(1 for k in keys if full.owner(k) == "r3")
    # Only the removed replica's keys move; everyone else's cache stays warm.
    assert moved == owned_by_removed
    assert moved / len(keys) < 0.35


def test_a_prefix_goes_on_to_the_replica_that_would_own_it_without_its_owner():
    """So one that dies hands its prefixes to replicas that keep them once it is taken out of the list."""
    full, reduced = HashRing(["r0", "r1", "r2", "r3"]), HashRing(["r0", "r1", "r2"])
    for key in (f"prefix-{i}" for i in range(200)):
        order = list(full.walk(key))
        assert sorted(order) == ["r0", "r1", "r2", "r3"]  # each once
        assert [rid for rid in order if rid != "r3"] == list(reduced.walk(key))


def test_down_replica_is_skipped_until_cooldown_ends():
    now = [0.0]
    p = pool(2, "least_outstanding", cooldown_s=10, clock=lambda: now[0])
    p.mark_down(p.replicas[0])
    assert p.pick(req("s")).replica_id == "r1"
    now[0] = 9.5
    assert p.pick(req("s")).replica_id == "r1"
    now[0] = 10
    assert p.pick(req("s")).replica_id == "r0"


def test_unknown_policy_rejected():
    with pytest.raises(ValueError):
        pool(2, "random")


# --- failover (kill test) ---------------------------------------------------

def _ok_handler(name):
    def handler(request: httpx.Request):
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": []})
        return httpx.Response(200, json={
            "id": name, "model": "m",
            "choices": [{"message": {"content": f"from {name}"}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        })
    return handler


def _dead_handler(request: httpx.Request):
    raise httpx.ConnectError("connection refused", request=request)


def _replica(name, handler) -> Replica:
    adapter = VLLMAdapter(base_url=f"http://{name}/v1", provider_id="vllm")
    client = httpx.AsyncClient(base_url=f"http://{name}/v1", transport=httpx.MockTransport(handler))
    adapter._client = adapter._probe_client = client  # calls and probes have a pool each
    return Replica(replica_id=name, adapter=adapter)


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", ["round_robin", "least_outstanding", "prefix_aware"])
async def test_kill_one_replica_zero_failed_requests(policy):
    # Dead replica first, so every policy (including least-outstanding ties) hits it.
    replicas = [_replica("dead", _dead_handler), _replica("a", _ok_handler("a")), _replica("c", _ok_handler("c"))]
    adapter = VLLMReplicaAdapter(ReplicaPool(replicas=replicas, policy=policy, cooldown_s=60))

    results = await asyncio.gather(
        *(adapter.complete(req(f"agent {i % 20} prompt", f"q{i}")) for i in range(200)),
        return_exceptions=True,
    )
    failures = [r for r in results if isinstance(r, Exception)]
    assert failures == []
    assert all(r.provider == "vllm" for r in results)
    assert [r.served for r in replicas[:1]] == [0] and sum(r.served for r in replicas) == 200
    assert replicas[0].connect_errors == adapter.retries
    # Once marked down, the dead replica is skipped: retries stay small.
    assert 1 <= adapter.retries <= 10, adapter.retries
    assert all(r.in_flight == 0 for r in replicas)


@pytest.mark.asyncio
async def test_all_replicas_dead_raises():
    adapter = VLLMReplicaAdapter(ReplicaPool(
        replicas=[_replica("x", _dead_handler), _replica("y", _dead_handler)], policy="least_outstanding"))
    # Adapters report "never reached the replica" as ProviderUnreachable (a
    # ProviderError), which the gateway's failover understands.
    with pytest.raises(ProviderUnreachable):
        await adapter.complete(req("s"))


@pytest.mark.asyncio
async def test_stream_fails_over_before_first_chunk():
    # Changed on purpose: stream() yields parsed events, and a stream must
    # carry a finish_reason to count as a reply (the old body had none).
    def stream_handler(request: httpx.Request):
        chunks = [{"id": "c1", "model": "m", "choices": [{"index": 0, "delta": {"content": "hi"}}]},
                  {"id": "c1", "model": "m", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}]
        body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, content=body.encode(), headers={"content-type": "text/event-stream"})

    replicas = [_replica("dead", _dead_handler), _replica("ok", stream_handler)]
    adapter = VLLMReplicaAdapter(ReplicaPool(replicas=replicas, policy="round_robin"))
    events = [e async for e in adapter.stream(req("s"))]
    assert events[-1].reply.content == "hi" and events[-1].reply.provider == "vllm"
    assert adapter.retries == 1 and [r.served for r in replicas] == [0, 1]
    assert all(r.in_flight == 0 for r in replicas)


@pytest.mark.asyncio
async def test_stream_never_replays_on_another_replica_once_it_started():
    def broken_after_first_chunk(request: httpx.Request):
        first = {"id": "c1", "model": "m", "choices": [{"index": 0, "delta": {"content": "hi"}}]}
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              stream=_BreaksOff(f"data: {json.dumps(first)}\n\n".encode()))

    replicas = [_replica("flaky", broken_after_first_chunk), _replica("ok", _ok_handler("ok"))]
    adapter = VLLMReplicaAdapter(ReplicaPool(replicas=replicas, policy="round_robin"))
    seen = []
    with pytest.raises(ProviderError):
        async for event in adapter.stream(req("s")):
            seen.append(event)
    assert [type(e).__name__ for e in seen] == ["StreamStart", "TextDelta"]
    assert adapter.retries == 0  # the reply had started: a retry would send it twice


@pytest.mark.asyncio
async def test_a_stream_that_started_is_not_replayed_whatever_it_ends_with():
    class Vanishes(Server):
        async def stream(self, request, extra_headers=None):
            self.calls += 1
            yield StreamStart("s", "m")
            raise ProviderUnreachable("vllm")

    first, second = Vanishes(), Vanishes()
    _, adapter = _provider(first, second)
    with pytest.raises(ProviderUnreachable):
        async for _ in adapter.stream(req("s")):
            pass
    assert first.calls + second.calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_a_call_no_replica_could_be_reached_for_ends_with_the_last_ones_own_error(stream):
    server = Server(error=ProviderUnreachable("vllm", "connection refused"))
    _, adapter = _provider(server)
    with pytest.raises(ProviderUnreachable) as failed:
        if stream:
            await anext(adapter.stream(req("s")))
        else:
            await adapter.complete(req("s"))
    assert failed.value is server.error


@pytest.mark.asyncio
async def test_closing_the_provider_closes_every_replicas_connections():
    closed = []

    class Closes(Server):
        async def close(self):
            closed.append(self)

    servers = [Closes(), Closes()]
    await _provider(*servers)[1].close()
    assert closed == servers


class _BreaksOff(httpx.AsyncByteStream):
    """A body that sends its first bytes and then loses the connection."""

    def __init__(self, first: bytes):
        self._first = first

    async def __aiter__(self):
        yield self._first
        raise httpx.ReadError("connection reset")


@pytest.mark.asyncio
async def test_health_check_marks_replicas():
    replicas = [_replica("a", _ok_handler("a")), _replica("dead", _dead_handler)]
    adapter = VLLMReplicaAdapter(ReplicaPool(replicas=replicas, policy="least_outstanding"))
    assert await adapter.health_check() is True
    assert replicas[0].down_until == 0.0 and replicas[1].down_until > 0


# --- a replica's own health and breakers (WIRE-R2, WIRE-R5) ---------------------------


class Server:
    """A replica's adapter: `probe` is what its health check gives (HANG: nothing, ever), `error` what a call raises."""

    def __init__(self, probe=True, error: Exception | None = None):
        self.probe, self.error, self.calls = probe, error, 0

    async def health_check(self):
        if self.probe == HANG:
            await asyncio.Event().wait()
        return self.probe

    def _served(self):
        self.calls += 1
        if self.error is not None:
            raise self.error

    async def complete(self, request, extra_headers=None):
        self._served()
        return InferRouteResponse(content="ok", model="m", provider="replica",
                                  usage=InferRouteUsage(input_tokens=1, output_tokens=1))

    async def stream(self, request, extra_headers=None):
        self._served()
        yield StreamStart("s", "m")

    async def close(self):
        pass


HANG = "hang"


class _NeverConnects(httpx.AsyncBaseTransport):
    """A black-holed host: packets to it vanish, so the connection is neither made nor refused."""

    async def handle_async_request(self, request):
        await asyncio.Event().wait()


def _black_holed() -> VLLMAdapter:
    return VLLMAdapter(base_url="http://gone/v1", provider_id="vllm", transport=_NeverConnects())


def _provider(*adapters) -> tuple[RoutingService, VLLMReplicaAdapter]:
    """A service whose one provider, vllm, is these replicas: r0, r1, ..."""
    adapter = VLLMReplicaAdapter(ReplicaPool([Replica(f"r{n}", a) for n, a in enumerate(adapters)]))
    registry = ProviderRegistry(strategy_name="round_robin")
    registry.register("vllm", adapter, "http://r0", default_model="m")
    service = RoutingService(registry)
    service.register_circuit_breaker("vllm", CircuitBreaker("vllm"))
    return service, adapter


def _mapped_to(pool: ReplicaPool, replica_id: str) -> InferRouteRequest:
    requests = (req(f"app {n}") for n in range(1000))
    return next(r for r in requests if pool.owner_of(r) == replica_id)


@pytest.mark.asyncio
@pytest.mark.parametrize("bad", [Server(probe=HANG), _black_holed()], ids=["hangs", "black-holed"])
async def test_one_replica_that_never_answers_its_probe_leaves_the_provider_healthy(monkeypatch, bad):
    monkeypatch.setattr(replicas_module, "PROBE_SHARE", 0.0005)  # 30 ms of the checker's 60 s
    service, adapter = _provider(Server(), Server(), bad)
    checker = HealthChecker(service._registry, timeout_s=60, failure_threshold=1)
    for _ in range(3):
        await checker.check_once()
        assert service._registry.get_all()[0].status == "HEALTHY"
    assert [r.is_up(adapter.pool.clock()) for r in adapter.pool.replicas] == [True, True, False]


@pytest.mark.asyncio
async def test_a_replicas_probe_gets_less_time_than_the_checker_gives_the_whole_probe():
    with anyio.fail_after(100):
        await anyio.lowlevel.checkpoint()
        assert 79 < replicas_module._probe_limit_s() <= 80
    assert replicas_module._probe_limit_s() == 4  # no deadline to read: of the default 5 s


@pytest.mark.asyncio
@pytest.mark.parametrize("answers, expected", [
    ((True, False, None), True), ((False, None), None), ((None, None), None), ((False, False), False),
    ((False, "yes"), False), ((UNSURE, False), UNSURE), ((UNSURE, None), None), ((UNSURE, True), True),
])
async def test_the_provider_is_healthy_while_any_replica_passes(answers, expected):
    _, adapter = _provider(*[Server(probe=answer) for answer in answers])
    assert await adapter.health_check() is expected


@pytest.mark.asyncio
@pytest.mark.parametrize("policy", ["round_robin", "least_outstanding", "prefix_aware"])
async def test_a_replica_that_does_not_answer_gets_no_call_beside_one_whose_list_only_fails(policy):
    """Both had failed the probe alike, so the pool tried either: the hung one kept its calls until the timeout."""
    hung, listless = Server(probe=False), Server(probe=UNSURE)
    adapter = VLLMReplicaAdapter(ReplicaPool([Replica("hung", hung), Replica("listless", listless)], policy=policy))
    await adapter.health_check()
    for call in range(12):
        await adapter.complete(req(f"p{call}"))
    assert (hung.calls, listless.calls) == (0, 12)
    listless.probe = False
    await adapter.health_check()  # nobody answers: a connection may be possible again, so either is tried
    for call in range(12):
        await adapter.complete(req(f"p{call}"))
    assert hung.calls > 0


@pytest.mark.asyncio
async def test_a_replica_that_only_refused_a_connection_is_tried_beside_one_whose_list_fails():
    """Its cooldown is a guess and its last probe passed: it is no replica that does not answer."""
    cooling, listless = Server(), Server(probe=UNSURE)
    pool = ReplicaPool([Replica("cooling", cooling), Replica("listless", listless)], policy="round_robin")
    adapter = VLLMReplicaAdapter(pool)
    await adapter.health_check()
    pool.mark_down(pool.replicas[0])
    for call in range(4):
        await adapter.complete(req(f"p{call}"))
    assert cooling.calls > 0 and listless.calls > 0


@pytest.mark.asyncio
async def test_a_replica_that_failed_its_probe_is_out_until_it_passes_one():
    """Its 10 s cooldown ended before the next round's verdict, and a call then waited out a vanished host's connect."""
    now = [0.0]
    flaky, fine = Server(probe=False), Server()
    adapter = VLLMReplicaAdapter(ReplicaPool([Replica("flaky", flaky), Replica("fine", fine)],
                                             policy="least_outstanding", clock=lambda: now[0]))
    await adapter.health_check()
    now[0] = 1_000.0  # every cooldown is long over
    await adapter.complete(req("s"))
    flaky.probe = None
    await adapter.health_check()  # no result: still out
    await adapter.complete(req("s"))
    assert (flaky.calls, fine.calls) == (0, 2)
    flaky.probe = True
    await adapter.health_check()
    await adapter.complete(req("s"))
    assert flaky.calls == 1


def _boom() -> ProviderError:
    return ProviderError.from_status("vllm", 500, "CUDA error")


def _hung() -> ProviderError:
    return ProviderError.no_answer("vllm", "timed out waiting for the provider", model="m")


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("error", [_boom, _hung])
async def test_a_failing_replica_is_skipped_and_the_provider_stays_open(error, stream):
    broken = Server(error=error())
    service, adapter = _provider(Server(), Server(), broken)
    request = _mapped_to(adapter.pool, "r2")
    call = service.open_stream if stream else service.route
    for _ in range(5):
        with pytest.raises((ProvidersExhausted, ProviderError, NoProviderAvailable)):
            await call(request, {TENANT_HEADER: "a"})
    for _ in range(3):  # the same prompt, now served by a healthy replica
        assert (await call(request, {TENANT_HEADER: "a"})) is not None
    assert broken.calls == 5
    assert service.get_provider_status()[0]["circuit_breaker"] == "CLOSED"
    assert all(r.in_flight == 0 for r in adapter.pool.replicas) or stream


@pytest.mark.asyncio
async def test_the_provider_is_charged_only_when_no_other_replica_is_left():
    replicas = [Server(error=_boom()), Server(error=_boom())]
    service, _ = _provider(*replicas)
    for n in range(40):
        others_left = all(server.calls < 5 for server in replicas)  # five failures shut a replica
        with pytest.raises(ProviderError) as failed:
            await service._registry.get_all()[0].adapter.complete(req(f"prompt {n}"), {TENANT_HEADER: f"t{n}"})
        others_left_after = others_left and sum(server.calls >= 5 for server in replicas) <= 1
        assert is_one_replicas(failed.value) is others_left_after
    assert [server.calls for server in replicas] == [5, 5]  # and then nothing is sent


async def _shut(p: ReplicaPool, replica: Replica) -> list[float]:
    """Open the replica's breaker with failures of no one tenant. Returns its clock, to move."""
    now = [1000.0]
    breaker = p.gate(replica, None)._shared
    breaker._clock = lambda: now[0]
    for _ in range(settings.circuit_breaker_failure_threshold):
        await breaker.record_failure()
    return now


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_a_shut_replica_gets_its_test_call_and_serves_again_once_it_answers(stream, monkeypatch):
    monkeypatch.setattr(settings, "circuit_breaker_half_open_max_calls", 1)
    answers = asyncio.Event()

    class Recovering(Server):
        async def complete(self, request, extra_headers=None):
            await answers.wait()
            return await super().complete(request)

        async def stream(self, request, extra_headers=None):
            await answers.wait()
            async for event in super().stream(request):
                yield event

    server = Recovering()
    _, adapter = _provider(server)

    async def call():
        if not stream:
            return await adapter.complete(req("x"))
        return [event async for event in adapter.stream(req("x"))]

    now = await _shut(adapter.pool, adapter.pool.replicas[0])
    with pytest.raises(ProviderUnreachable):
        await call()
    now[0] += settings.circuit_breaker_cooldown_seconds
    test_call = asyncio.create_task(call())
    await asyncio.sleep(0)
    second = asyncio.create_task(call())  # a second one, while the test call is out
    await asyncio.sleep(0)
    answers.set()
    with pytest.raises(ProviderUnreachable):
        await second
    await test_call
    await call()
    assert server.calls == 2


@pytest.mark.asyncio
async def test_a_shut_replica_that_refuses_its_test_call_as_bad_serves_the_next_call_at_once():
    server = Server(error=ProviderError.from_status("vllm", 400, "bad request"))
    _, adapter = _provider(server)
    now = await _shut(adapter.pool, adapter.pool.replicas[0])
    now[0] += settings.circuit_breaker_cooldown_seconds
    with pytest.raises(ProviderError):
        await adapter.complete(req("x"))
    server.error = None
    await adapter.complete(req("x"))
    assert server.calls == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("error, state", [
    (ProviderError.from_status("vllm", 400, "bad request"), CircuitBreakerState.HALF_OPEN),
    (ProviderError.from_status("vllm", 429, "full"), CircuitBreakerState.HALF_OPEN),
    (ProviderUnreachable("vllm"), CircuitBreakerState.HALF_OPEN),
    (ProviderError.unusable_reply("vllm", "no JSON", code="schema_validation_failed"), CircuitBreakerState.CLOSED),
])
async def test_a_test_call_that_was_refused_or_never_sent_holds_no_slot(error, state):
    """The next call may make the test. A reply that must not be used is the model's all the same."""
    _, adapter = _provider(Server(error=error))
    [replica] = adapter.pool.replicas
    now = await _shut(adapter.pool, replica)
    now[0] += settings.circuit_breaker_cooldown_seconds
    with pytest.raises(ProviderError):
        await adapter.complete(req("x"))
    breaker = adapter.pool.gate(replica, None)._shared
    assert breaker.state is state
    assert state is CircuitBreakerState.CLOSED or breaker._tests == []


@pytest.mark.asyncio
async def test_a_replica_whose_test_call_is_out_is_not_one_left_to_serve_with(monkeypatch):
    monkeypatch.setattr(settings, "circuit_breaker_half_open_max_calls", 1)
    p = pool(2)
    now = await _shut(p, p.replicas[1])
    gate = p.gate(p.replicas[1], None)
    now[0] += settings.circuit_breaker_cooldown_seconds
    assert p.seconds_until_another(None, than=p.replicas[0]) == 0
    assert await gate.admit()  # its one test call
    assert p.seconds_until_another(None, than=p.replicas[0]) == 1  # it may answer at any moment


@pytest.mark.asyncio
async def test_a_replica_whose_stream_breaks_off_is_charged_and_the_provider_is_not():
    class BreaksOff(Server):
        async def stream(self, request, extra_headers=None):
            self.calls += 1
            yield StreamStart("s", "m")
            raise ProviderError("vllm", FailureKind.PROVIDER, 502, "the connection dropped")

    broken = BreaksOff()
    service, adapter = _provider(Server(), broken)
    request = _mapped_to(adapter.pool, "r1")
    for _ in range(12):
        opened = await service.open_stream(request, {TENANT_HEADER: "a"})
        try:
            await anext(opened, None)
        except ProviderError as error:
            await opened.aclose(error)
        else:
            await opened.aclose()
    assert broken.calls == 5  # each counted once, by how it ended: then its prompts go to the healthy one
    provider = service._circuit_breakers["vllm"]
    every = provider._window.total()
    assert every.failures == 0 and every.calls <= 7  # nor a success of the provider's: only the healthy one's are
    assert service._breakers.tenant("vllm", None, "a", create=False) is None


@pytest.mark.asyncio
async def test_with_every_replica_failing_the_shared_breaker_opens():
    service, _ = _provider(Server(error=_boom()), Server(error=_boom()))
    for n in range(20):
        with pytest.raises((ProvidersExhausted, ProviderError, NoProviderAvailable)):
            await service.route(req(f"prompt {n}"), {TENANT_HEADER: f"t{n}"})
    assert service._circuit_breakers["vllm"].state is CircuitBreakerState.OPEN


@pytest.mark.asyncio
async def test_one_tenants_bad_calls_do_not_take_a_replica_from_the_others():
    poisoned = Server(error=_boom())
    service, adapter = _provider(Server(), poisoned)
    request = _mapped_to(adapter.pool, "r1")
    for _ in range(6):
        try:
            await service.route(request, {TENANT_HEADER: "a"})
        except Exception:
            pass
    poisoned.error = None
    await service.route(request, {TENANT_HEADER: "b"})
    assert poisoned.calls == 6  # five of a's, whose sixth went elsewhere, and b's


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [
    ProviderError("vllm", FailureKind.CALLER, 400, "too long"),
    ProviderError.unsupported("vllm", "seed"),
    ProviderError.pool_full("vllm"),
    KeyError("a bug of the gateway's own"),
])
async def test_what_is_not_the_replicas_failure_does_not_count_against_it(error):
    server = Server(error=error)
    _, adapter = _provider(server, Server())
    request = _mapped_to(adapter.pool, "r0")
    for _ in range(12):
        with pytest.raises(type(error)):
            await adapter.complete(request, {TENANT_HEADER: "a"})
    assert server.calls == 12


@pytest.mark.asyncio
async def test_a_cancelled_call_gives_its_replicas_test_slot_back():
    started = asyncio.Event()

    class Slow(Server):
        async def complete(self, request, extra_headers=None):
            started.set()
            await asyncio.Event().wait()

    _, adapter = _provider(Slow())
    breaker = adapter.pool._breakers.deployment("r0")
    clock = [0.0]
    breaker._clock = lambda: clock[0]
    for _ in range(5):
        await breaker.record_failure()
    clock[0] += breaker.cooldown_s
    call = asyncio.ensure_future(adapter.complete(req("s")))
    await started.wait()
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call
    assert breaker.seconds_until_admitted() == 0 and adapter.pool.replicas[0].in_flight == 0


# ----------------------------------------------------------------------
# A replica that asks to be left alone for a while (WIRE-R5 and WIRE-R6 together)
# ----------------------------------------------------------------------


class Busy(Server):
    """Answers "wait" with a fresh error each time, as a real one does, while `wait_s` is set."""

    def __init__(self, status: int, wait_s: float | None):
        super().__init__()
        self.status, self.wait_s = status, wait_s

    def _served(self):
        self.error = None if self.wait_s is None else ProviderError.from_status(
            "vllm", self.status, "busy", retry_after_s=self.wait_s)
        super()._served()


async def _status(service: RoutingService, request: InferRouteRequest, tenant: str, *,
                  stream: bool = False) -> tuple[int, str | None]:
    """The status and Retry-After a caller gets."""
    try:
        if stream:
            opened = await service.open_stream(request, {TENANT_HEADER: tenant})
            await opened.aclose()
        else:
            await service.route(request, {TENANT_HEADER: tenant})
        return 200, None
    except Exception as failure:
        error = from_routing_failure(failure)
        assert error.billed == "no"
        return error.status, error.headers.get("Retry-After")


def _on_a_fake_clock(service: RoutingService, adapter: VLLMReplicaAdapter) -> FakeClock:
    """One clock for the replicas' waits and the provider's."""
    clock = FakeClock()
    adapter.pool.clock = service._failover_chain._retry_after._clock = clock
    return clock


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("status", [503, 429])
async def test_one_replica_that_asks_for_a_wait_is_skipped_and_the_others_serve_everyone(status, stream):
    """Its Retry-After was kept for the provider: every tenant was refused for a minute, the good replicas idle."""
    busy = Busy(status, 60)
    service, adapter = _provider(Server(), Server(), busy)
    clock = _on_a_fake_clock(service, adapter)
    on_busy = _mapped_to(adapter.pool, "r2")
    # The others are ready now, so the caller is not told to stay away for a minute.
    assert await _status(service, on_busy, "a", stream=stream) == (status, "1")
    assert await _status(service, on_busy, "a", stream=stream) == (200, None)
    for tenant in ("b", "c", "d"):
        assert await _status(service, _mapped_to(adapter.pool, "r0"), tenant, stream=stream) == (200, None)
    assert busy.calls == 1
    clock.advance(adapter.pool.cooldown_s)  # the replica no longer comes last
    assert (await _status(service, on_busy, "b", stream=stream))[0] == status  # b has not been told yet
    assert await _status(service, on_busy, "c", stream=stream) == (200, None)  # two have: nobody asks it now
    assert busy.calls == 2
    busy.wait_s = None
    clock.advance(60)
    assert await _status(service, on_busy, "a", stream=stream) == (200, None) and busy.calls == 3


@pytest.mark.asyncio
async def test_one_replicas_wait_does_not_skip_the_accounts_other_entry():
    """Another entry of the account asks the same servers, and the others among them are free."""
    busy, fine = Busy(429, 60), Server()
    service, adapter = _provider(fine, busy)
    service._registry.register("vllm-again", adapter, "http://r0", default_model="m", shares_account_of="vllm")
    request = _mapped_to(adapter.pool, "r1").model_copy(update={"model": "m"})
    assert await _status(service, request, "a") == (200, None)
    assert (busy.calls, fine.calls) == (1, 1)


@pytest.mark.asyncio
async def test_with_every_replica_asking_the_provider_waits_for_the_first_to_be_back():
    replicas = [Busy(503, 20), Busy(429, 60)]
    service, adapter = _provider(*replicas)
    clock = _on_a_fake_clock(service, adapter)
    assert await _status(service, _mapped_to(adapter.pool, "r0"), "a") == (503, "1")
    assert await _status(service, _mapped_to(adapter.pool, "r1"), "a") == (429, "20")  # r0 is back first
    assert (await _status(service, _mapped_to(adapter.pool, "r1"), "a"))[1] == "20"
    assert [r.calls for r in replicas] == [1, 1]
    replicas[0].wait_s = None
    clock.advance(20)
    assert await _status(service, _mapped_to(adapter.pool, "r1"), "a") == (200, None)
    assert [r.calls for r in replicas] == [2, 1]


@pytest.mark.asyncio
@pytest.mark.parametrize("waits", [(20, 60), (60, 20)])
async def test_a_call_no_replica_may_take_yet_is_held_back_and_charges_nobody(waits):
    """Under another model name the provider keeps no wait, but the servers are the same ones."""
    replicas = [Busy(503, wait_s) for wait_s in waits]
    service, adapter = _provider(*replicas)
    _on_a_fake_clock(service, adapter)
    for request in (_mapped_to(adapter.pool, "r0"), _mapped_to(adapter.pool, "r1")):
        await _status(service, request, "a")
    with pytest.raises(ProviderError) as refused:
        await adapter.complete(req("s"), {TENANT_HEADER: "a"})
    assert (refused.value.kind, refused.value.code, refused.value.retry_after_s) == (
        FailureKind.HELD_BACK, "provider_overloaded", 20)
    assert [r.calls for r in replicas] == [1, 1]


@pytest.mark.asyncio
@pytest.mark.parametrize("first", [0, 1])
async def test_a_call_held_back_gets_the_answer_of_the_replica_that_is_back_first(first):
    replicas = [Busy(503, 60), Busy(429, 20)]
    service, adapter = _provider(*(replicas if first else reversed(replicas)))
    _on_a_fake_clock(service, adapter)
    for request in (_mapped_to(adapter.pool, "r0"), _mapped_to(adapter.pool, "r1")):
        await _status(service, request, "a")
    with pytest.raises(ProviderError) as refused:
        await adapter.complete(req("s"), {TENANT_HEADER: "a"})
    assert (refused.value.status, refused.value.retry_after_s) == (429, 20)


@pytest.mark.asyncio
async def test_a_shut_replicas_wait_is_not_told_as_the_reason():
    """Its breaker keeps the call from it, to its last second, and that counts against the provider: a wait does not."""
    _, adapter = _provider(Server())
    [replica] = adapter.pool.replicas
    adapter.pool.note_wait(replica, "a", ProviderError.from_status("vllm", 503, "busy", retry_after_s=60))
    now = await _shut(adapter.pool, replica)
    now[0] += settings.circuit_breaker_cooldown_seconds - 0.5
    with pytest.raises(ProviderUnreachable):
        await adapter.complete(req("s"), {TENANT_HEADER: "a"})
    now[0] += 0.5
    with pytest.raises(ProviderError) as refused:
        await adapter.complete(req("s"), {TENANT_HEADER: "a"})
    assert refused.value.kind == FailureKind.HELD_BACK


@pytest.mark.asyncio
async def test_a_replicas_breaker_is_no_series_of_the_breaker_gauge():
    """The gauge and its alert are by provider: a replica's name is an internal address, and its breaker is not one's."""
    p = pool(1)
    await _shut(p, p.replicas[0])
    assert not [sample for metric in circuit_breaker_state.collect() for sample in metric.samples
                if "r0" in sample.labels["provider"]]


@pytest.mark.asyncio
async def test_one_replica_ready_among_others_that_are_not_is_enough():
    busy = Busy(503, 60)
    service, adapter = _provider(Server(), Server(), busy)
    _on_a_fake_clock(service, adapter)
    adapter.pool.mark_down(adapter.pool.replicas[0])
    assert await _status(service, _mapped_to(adapter.pool, "r2"), "a") == (503, "1")
    assert await _status(service, _mapped_to(adapter.pool, "r2"), "a") == (200, None)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("status", [503, 429])
@pytest.mark.parametrize("wait_s", [None, 0, 1])
async def test_a_busy_replica_comes_last_for_a_cooldown_whatever_time_it_names(status, wait_s, stream):
    """The prompt's prefix sent a caller that waited its second back to the busy replica each time, the others idle."""
    busy = Server(error=ProviderError.from_status("vllm", status, "busy", retry_after_s=wait_s))
    service, adapter = _provider(Server(), Server(), busy)
    clock = _on_a_fake_clock(service, adapter)
    on_busy = _mapped_to(adapter.pool, "r2")
    assert await _status(service, on_busy, "a", stream=stream) == (status, "1")
    for tenant in ("a", "b") * 4:
        assert await _status(service, on_busy, tenant, stream=stream) == (200, None)
        clock.advance(1.2)  # 9.6 s in all
    assert busy.calls == 1
    busy.error = None
    clock.advance(0.4)
    assert await _status(service, on_busy, "a", stream=stream) == (200, None) and busy.calls == 2


@pytest.mark.asyncio
async def test_a_busy_answer_that_names_no_time_refuses_no_call_when_there_is_no_better_replica():
    """The cooldown is a guess: with the others down or busy too, the replica is asked and answers for itself."""
    busy = [Server(error=ProviderError.from_status("vllm", 429, "busy")) for _ in range(2)]
    service, adapter = _provider(*busy, Server())
    _on_a_fake_clock(service, adapter)  # first: marked down by the machine's own clock, it was back for a young machine
    adapter.pool.mark_down(adapter.pool.replicas[2])
    for _ in range(6):
        assert await _status(service, req("s"), "a") == (429, "1")
    assert sum(r.calls for r in busy) == 6 and adapter.pool.replicas[2].adapter.calls == 0


@pytest.mark.parametrize("policy", ["prefix_aware", "least_outstanding", "round_robin"])
def test_a_busy_replica_comes_last_only_while_the_others_have_room(policy):
    """Past the load bound its share goes back to it: the others would be the next to refuse (SK3-ROUTE-1)."""
    p = pool(3, policy)
    p.clock = FakeClock()
    busy, *others = p.replicas
    p.note_wait(busy, "a", ProviderError.from_status("vllm", 429, "busy"))
    chosen = []
    for _ in range(9):
        replica = p.pick(_mapped_to(p, "r0"), tenant="b")
        replica.in_flight += 1
        chosen.append(replica.replica_id)
    assert set(chosen[:2]) == {"r1", "r2"}  # they have room: the busy one waits
    assert max(r.in_flight for r in others) <= math.ceil(1.25 * 9 / 3) and busy.in_flight >= 1


def test_a_busy_replica_is_as_good_as_any_the_moment_its_cooldown_ends():
    p = pool(2, "least_outstanding")
    clock = p.clock = FakeClock()
    later, sooner = p.replicas
    p.note_wait(sooner, "a", ProviderError.from_status("vllm", 429, "busy"))
    clock.advance(1)
    p.note_wait(later, "a", ProviderError.from_status("vllm", 429, "busy"))
    assert p.pick(req("s"), tenant="b") is later  # both are busy: the first of the least loaded
    clock.advance(p.cooldown_s - 1)
    assert p.pick(req("s"), tenant="b") is sooner


@pytest.mark.parametrize("policy, chosen", [("prefix_aware", "r2"), ("round_robin", "r1"), ("least_outstanding", "r0")])
def test_with_no_replica_busy_the_policy_alone_decides(policy, chosen):
    """r1 is over the load bound. Leaving it out lowered the bound for the others, and r2 lost its prefix (SK4-ROUTE-1)."""
    p = pool(3, policy)
    clock = p.clock = FakeClock()
    p.note_wait(p.replicas[0], "a", ProviderError.from_status("vllm", 429, "busy"))
    clock.advance(p.cooldown_s)  # and one that was busy a while ago is not
    for replica, in_flight in zip(p.replicas, (2, 8, 6), strict=True):
        replica.in_flight = in_flight
    p._rr_next = 1
    assert p.pick(_mapped_to(p, "r2"), tenant="b").replica_id == chosen


@pytest.mark.asyncio
async def test_a_shut_replica_whose_test_call_cannot_connect_keeps_its_test_for_the_next_call():
    server = Server(error=ProviderUnreachable("vllm"))
    _, adapter = _provider(server)
    now = await _shut(adapter.pool, adapter.pool.replicas[0])
    now[0] += settings.circuit_breaker_cooldown_seconds
    with pytest.raises(ProviderUnreachable):
        await adapter.complete(req("x"))
    server.error = None
    await adapter.complete(req("x"))
    assert server.calls == 2


@pytest.mark.asyncio
async def test_the_wait_left_counts_the_others_cooldowns_too():
    busy = Busy(503, 60)
    service, adapter = _provider(Server(), busy)
    _on_a_fake_clock(service, adapter)
    adapter.pool.mark_down(adapter.pool.replicas[0])  # its host refused a connection: 10 s
    assert await _status(service, _mapped_to(adapter.pool, "r1"), "a") == (503, "10")
    adapter.pool.replicas[0].failed_probe = True  # only a probe that passes brings it back
    assert await _status(service, _mapped_to(adapter.pool, "r1"), "b") == (503, "60")


@pytest.mark.asyncio
async def test_a_call_held_back_is_told_when_the_first_replica_may_take_it_not_only_when_a_wait_ends():
    """SK3-ROUTE-3: r1 asked for 60 s, and r0's breaker lets a test call through in 15 s."""
    failing, busy = Server(), Busy(503, 60)
    service, adapter = _provider(failing, busy)
    clock = _on_a_fake_clock(service, adapter)
    breaker = adapter.pool._breakers.deployment("r0")
    breaker._clock = clock
    for tenant in ("a", "b"):
        assert await _status(service, _mapped_to(adapter.pool, "r1"), tenant) == (503, "1")  # r0 is ready
        clock.advance(adapter.pool.cooldown_s)  # r1 no longer comes last: it is asked again
    for _ in range(3):
        for tenant in ("a", "b"):
            await breaker.record_failure(await breaker.admit(tenant), tenant)
    left_s = breaker.seconds_until_admitted()
    assert 0 < left_s < 60
    for tenant in ("a", "b", "c"):
        assert await _status(service, _mapped_to(adapter.pool, "r0"), tenant) == (503, str(math.ceil(left_s)))
    clock.advance(left_s)
    assert await _status(service, _mapped_to(adapter.pool, "r1"), "c") == (200, None)
    assert (failing.calls, busy.calls) == (1, 2)


@pytest.mark.asyncio
@pytest.mark.parametrize("named_s, told", [(60, 1), (None, None)])
async def test_a_busy_replica_beside_one_that_is_back_in_a_second_is_told_as_the_providers(named_s, told):
    busy = Server(error=ProviderError.from_status("vllm", 429, "busy", retry_after_s=named_s))
    _, adapter = _provider(Server(), busy)
    adapter.pool.clock = FakeClock()
    adapter.pool.cooldown_s = 1.0
    adapter.pool.mark_down(adapter.pool.replicas[0])
    with pytest.raises(ProviderError) as failed:
        await adapter.complete(_mapped_to(adapter.pool, "r1"), {TENANT_HEADER: "a"})
    assert failed.value is busy.error and failed.value.retry_after_s == told
    assert not is_one_replicas(failed.value)  # no other would take the call now, so the provider hears of it


@pytest.mark.asyncio
@pytest.mark.parametrize("a_probe_failed, told", [(False, "10"), (True, "60")])
async def test_a_call_held_back_counts_the_cooldown_of_a_replica_that_refused_its_connection(a_probe_failed, told):
    gone, busy = Server(error=ProviderUnreachable("vllm")), Busy(503, 60)
    service, adapter = _provider(gone, busy)
    _on_a_fake_clock(service, adapter)
    for tenant in ("a", "b"):
        await _status(service, _mapped_to(adapter.pool, "r1"), tenant)
    adapter.pool.replicas[0].failed_probe = a_probe_failed  # then only a probe that passes brings it back
    assert await _status(service, _mapped_to(adapter.pool, "r0"), "c") == (503, told)
    assert (gone.calls, busy.calls) == (2, 2)  # r0 was tried once more, and could not be reached
