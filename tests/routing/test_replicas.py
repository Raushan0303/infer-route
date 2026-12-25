"""Replica policies (round_robin, least_outstanding, prefix_aware) and failover."""
import asyncio
import json
import math

import httpx
import pytest

from app.adapters.errors import ProviderError, ProviderUnreachable

from app.adapters.vllm import VLLMAdapter
from app.gateway.models import InferRouteMessage, InferRouteRequest
from app.routing.replicas import (
    HashRing,
    Replica,
    ReplicaPool,
    VLLMReplicaAdapter,
    prefix_key,
)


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


def test_down_replica_is_skipped_until_cooldown_ends():
    now = [0.0]
    p = pool(2, "least_outstanding", cooldown_s=10, clock=lambda: now[0])
    p.mark_down(p.replicas[0])
    assert p.pick(req("s")).replica_id == "r1"
    now[0] = 11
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
    adapter._client = httpx.AsyncClient(base_url=f"http://{name}/v1", transport=httpx.MockTransport(handler))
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
    assert replicas[0].served == 0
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
    assert adapter.retries == 1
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
