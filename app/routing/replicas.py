"""Several model-server replicas behind one provider, and how to pick one.

InferRoute's provider routing (strategies.py) chooses WHICH provider serves a
request. This module chooses WHICH REPLICA of a self-hosted provider (vLLM)
serves it. Three policies:

round_robin
    Next replica in turn. The baseline: ignores load and cache contents.

least_outstanding
    The replica with the fewest requests in flight. Fixes round-robin's
    problem with uneven request lengths, where long requests pile up on one
    replica while others sit idle.

prefix_aware
    Requests whose prompts start with the same text go to the same replica,
    because that replica already holds the KV cache for the shared prefix
    (vLLM's automatic prefix caching) and can skip recomputing it.

    Mechanism: consistent hashing with bounded loads (Mirrokni, Thorup and
    Zadimoghaddam, 2018). The prefix key is hashed onto a ring of virtual
    nodes; its owner is the first replica clockwise. If the owner already has
    more than its fair share of in-flight requests, the request walks the
    ring to the next replica under the bound. Pure hashing would send a hot
    prefix's whole burst to one replica; the bound trades a few cache misses
    for never letting one replica's queue run away.

    bound = ceil((1 + eps) * (in_flight_total + 1) / healthy_replicas)

    The least-loaded replica is always under the bound, so the walk always
    finds one. eps = 0.25 means no replica takes more than 25% above the
    average load. Consistent hashing also means that removing one of N
    replicas only moves about 1/N of the prefixes, so the other replicas'
    caches stay warm when one dies.

Failover: a connection error (the request never reached the server) marks
the replica down for `cooldown_s` and the request is retried on another
replica. Errors after the server accepted the request are not retried here,
because the request may already have been processed.
"""

import asyncio
import bisect
import hashlib
import logging
import math
import time
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass, field

import httpx

from app.adapters.errors import ProviderUnreachable
from app.adapters.stream_events import StreamEnd, StreamEvent

from app.gateway.models import InferRouteMessage, InferRouteRequest, InferRouteResponse, message_text

logger = logging.getLogger("inferroute.replicas")

POLICIES = ("round_robin", "least_outstanding", "prefix_aware")

# Errors where the request provably never reached the replica: safe to retry.
# Adapters report them as ProviderUnreachable, streams included; the raw
# httpx errors stay for adapters written before that.
RETRYABLE_CONNECT_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout, ProviderUnreachable)


class NoReplicaAvailable(RuntimeError):
    pass


@dataclass
class Replica:
    replica_id: str
    adapter: object
    in_flight: int = 0
    down_until: float = 0.0
    served: int = 0
    connect_errors: int = 0

    def is_up(self, now: float) -> bool:
        return now >= self.down_until


def prefix_key(messages: Sequence[InferRouteMessage], prefix_chars: int) -> str:
    """Canonical text of the prompt's leading messages, cut to prefix_chars.

    The role is part of the key: the same words as a system prompt and as a
    user message are different token sequences to the server.
    """
    parts, length = [], 0
    for m in messages:
        piece = f"<|{m.role}|>{message_text(m)}\n"
        parts.append(piece)
        length += len(piece)
        if length >= prefix_chars:
            break
    return "".join(parts)[:prefix_chars]


def _hash64(text: str) -> int:
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")


class HashRing:
    """Consistent-hash ring with virtual nodes."""

    def __init__(self, replica_ids: Sequence[str], vnodes: int = 100):
        points = []
        for rid in replica_ids:
            for v in range(vnodes):
                points.append((_hash64(f"{rid}#{v}"), rid))
        points.sort()
        self._keys = [p for p, _ in points]
        self._owners = [rid for _, rid in points]
        self._n = len(set(replica_ids))

    def walk(self, key: str):
        """Distinct replica IDs in ring order, starting at the key's owner."""
        if not self._keys:
            return
        start = bisect.bisect(self._keys, _hash64(key)) % len(self._keys)
        seen = set()
        for i in range(len(self._keys)):
            rid = self._owners[(start + i) % len(self._keys)]
            if rid not in seen:
                seen.add(rid)
                yield rid
                if len(seen) == self._n:
                    return

    def owner(self, key: str) -> str | None:
        return next(self.walk(key), None)


@dataclass
class ReplicaPool:
    replicas: list[Replica]
    policy: str = "prefix_aware"
    prefix_chars: int = 2048
    bounded_load_eps: float = 0.25
    cooldown_s: float = 10.0
    vnodes: int = 100
    clock: Callable[[], float] = time.monotonic
    _rr_next: int = field(default=0, init=False)
    _ring: HashRing = field(init=False)
    _by_id: dict = field(init=False)

    def __post_init__(self):
        if self.policy not in POLICIES:
            raise ValueError(f"unknown policy {self.policy!r}; expected one of {POLICIES}")
        if not self.replicas:
            raise ValueError("ReplicaPool needs at least one replica")
        self._by_id = {r.replica_id: r for r in self.replicas}
        self._ring = HashRing([r.replica_id for r in self.replicas], self.vnodes)

    # --- health ---------------------------------------------------------

    def mark_down(self, replica: Replica) -> None:
        replica.down_until = self.clock() + self.cooldown_s
        replica.connect_errors += 1
        logger.warning("replica %s marked down for %.0fs", replica.replica_id, self.cooldown_s)

    def mark_up(self, replica: Replica) -> None:
        replica.down_until = 0.0

    def _candidates(self, exclude: set[str]) -> list[Replica]:
        now = self.clock()
        up = [r for r in self.replicas if r.replica_id not in exclude and r.is_up(now)]
        if up:
            return up
        # Everything is cooling down: probe the rest rather than fail outright.
        return [r for r in self.replicas if r.replica_id not in exclude]

    # --- policies -------------------------------------------------------

    def pick(self, request: InferRouteRequest | None = None,
             exclude: set[str] | None = None) -> Replica | None:
        candidates = self._candidates(exclude or set())
        if not candidates:
            return None
        if self.policy == "round_robin":
            return self._round_robin(candidates)
        if self.policy == "least_outstanding" or request is None:
            return self._least_outstanding(candidates)
        return self._prefix_aware(candidates, request)

    def _round_robin(self, candidates: list[Replica]) -> Replica:
        allowed = {r.replica_id for r in candidates}
        for _ in range(len(self.replicas)):
            r = self.replicas[self._rr_next % len(self.replicas)]
            self._rr_next += 1
            if r.replica_id in allowed:
                return r
        return candidates[0]

    @staticmethod
    def _least_outstanding(candidates: list[Replica]) -> Replica:
        # Ties go to the earliest replica: deterministic, easy to test.
        return min(candidates, key=lambda r: r.in_flight)

    def load_bound(self, candidates: list[Replica]) -> int:
        total = sum(r.in_flight for r in candidates) + 1  # +1: the request being placed
        return math.ceil((1 + self.bounded_load_eps) * total / len(candidates))

    def _prefix_aware(self, candidates: list[Replica], request: InferRouteRequest) -> Replica:
        allowed = {r.replica_id: r for r in candidates}
        bound = self.load_bound(candidates)
        key = prefix_key(request.messages, self.prefix_chars)
        for rid in self._ring.walk(key):
            r = allowed.get(rid)
            if r is not None and r.in_flight + 1 <= bound:
                return r
        return self._least_outstanding(candidates)  # unreachable in practice

    def owner_of(self, request: InferRouteRequest) -> str | None:
        """The replica a prefix maps to when nothing is overloaded (for tests and benchmarks)."""
        return self._ring.owner(prefix_key(request.messages, self.prefix_chars))


class VLLMReplicaAdapter:
    """One provider ("vllm") backed by several replicas.

    Implements the adapter interface (complete, stream, health_check,
    close), so the rest of InferRoute is unchanged.
    """

    def __init__(self, pool: ReplicaPool, provider_id: str = "vllm",
                 max_attempts: int | None = None):
        self.pool = pool
        self._provider_id = provider_id
        self._max_attempts = max_attempts or len(pool.replicas)
        self.retries = 0

    async def complete(self, request: InferRouteRequest, extra_headers: dict = None) -> InferRouteResponse:
        tried: set[str] = set()
        last_error: Exception | None = None
        for _ in range(self._max_attempts):
            replica = self.pool.pick(request, exclude=tried)
            if replica is None:
                break
            tried.add(replica.replica_id)
            replica.in_flight += 1
            try:
                response = await replica.adapter.complete(request, extra_headers=extra_headers)
            except RETRYABLE_CONNECT_ERRORS as e:
                self.pool.mark_down(replica)
                self.retries += 1
                last_error = e
                continue
            finally:
                replica.in_flight -= 1
            replica.served += 1
            response.provider = self._provider_id
            return response
        raise last_error or NoReplicaAvailable("no vLLM replica available")

    async def stream(self, request: InferRouteRequest, extra_headers: dict = None) -> AsyncIterator[StreamEvent]:
        tried: set[str] = set()
        last_error: Exception | None = None
        for _ in range(self._max_attempts):
            replica = self.pool.pick(request, exclude=tried)
            if replica is None:
                break
            tried.add(replica.replica_id)
            replica.in_flight += 1
            started = False
            try:
                async for event in replica.adapter.stream(request, extra_headers=extra_headers):
                    started = True
                    if isinstance(event, StreamEnd):
                        event.reply.provider = self._provider_id
                    yield event
                replica.served += 1
                return
            except RETRYABLE_CONNECT_ERRORS as e:
                if started:  # never replay a half-sent stream
                    raise
                self.pool.mark_down(replica)
                self.retries += 1
                last_error = e
            finally:
                replica.in_flight -= 1
        raise last_error or NoReplicaAvailable("no vLLM replica available")

    async def health_check(self) -> bool:
        results = await asyncio.gather(
            *(r.adapter.health_check() for r in self.pool.replicas), return_exceptions=True
        )
        any_up = False
        for replica, ok in zip(self.pool.replicas, results):
            if ok is True:
                self.pool.mark_up(replica)
                any_up = True
            else:
                self.pool.mark_down(replica)
        return any_up

    async def close(self) -> None:
        for r in self.pool.replicas:
            await r.adapter.close()
