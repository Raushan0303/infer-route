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

A replica that takes requests and fails them (a 500, a timeout) has breakers
of its own, one shared and one per tenant (app/resilience/breakers.py), and
is skipped while they refuse. Its failures count against the provider only
when no other replica would take the call. Before, prefix-aware routing kept
sending the same prompts to the broken replica, and five failures there took
the healthy ones away too (WIRE-R5).

A replica that answers "wait" (a 429 or a 503 with a Retry-After) is skipped
until the wait has passed, by the rules of app/resilience/retry_after.py. The
others go on serving; only when none is left does the provider ask its
callers to wait, for as long as its first replica to be back needs. Whatever
time it names, or none, a busy replica also comes last for `cooldown_s`: its
caller is told to come back in a second, and the prompt's prefix sent it to
the same busy replica each time, with the others idle. It comes last only
while the others have room under the load bound: they used to take its whole
share however full they were, so one refusal pushed the next replica over its
limit, then the next, and went round all of them (SK3-ROUTE-1).

Health: each replica's probe has its own limit, inside the checker's, and
the provider is healthy while any replica passes; one hung replica used to
fail the whole probe (WIRE-R2). A replica that failed its probe gets no call
until it passes one, so that a host that vanished does not cost a call its
connect timeout each time a cooldown ends.
"""

import asyncio
import bisect
import hashlib
import logging
import math
import time
from collections.abc import AsyncIterator, Callable, Sequence
from dataclasses import dataclass, field

import anyio
import httpx

from app.adapters.base import UNSURE, Verdict
from app.adapters.errors import FailureKind, ProviderError, ProviderUnreachable
from app.adapters.stream_events import StreamEnd, StreamEvent
from app.core.config import settings
from app.core.constants import DEFAULT_HEALTH_CHECK_TIMEOUT
from app.resilience.breakers import TENANT_HEADER, BreakerBoard, Gate, note_others_left
from app.resilience.circuit_breaker import CircuitBreaker
from app.resilience.retry_after import RetryAfterBook, asks_to_wait

from app.gateway.models import InferRouteMessage, InferRouteRequest, InferRouteResponse, message_text

logger = logging.getLogger("inferroute.replicas")

POLICIES = ("round_robin", "least_outstanding", "prefix_aware")

# Errors where the request provably never reached the replica: safe to retry.
# Adapters report them as ProviderUnreachable, streams included; the raw
# httpx errors stay for adapters written before that.
RETRYABLE_CONNECT_ERRORS = (httpx.ConnectError, httpx.ConnectTimeout, ProviderUnreachable)


# How much of the checker's time each replica's probe may take: the rest is for reporting on the others.
PROBE_SHARE = 0.8


@dataclass
class Replica:
    replica_id: str
    adapter: object
    in_flight: int = 0
    down_until: float = 0.0
    served: int = 0
    connect_errors: int = 0
    failed_probe: bool = False  # its last health probe failed: down until one passes
    may_serve: bool = False  # and was answered, with an error, so that its calls may work (UNSURE)
    busy_until: float = 0.0  # it comes last until then, while the others have room: a guess, so it refuses no call

    def is_up(self, now: float) -> bool:
        return self.seconds_down(now) <= 0

    def seconds_down(self, now: float) -> float:
        """How long until it is up again: infinity when only a passing probe can tell."""
        return math.inf if self.failed_probe else max(0.0, self.down_until - now)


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
    _breakers: BreakerBoard = field(init=False)
    _waits: RetryAfterBook = field(init=False)  # by replica: a server is busy as a whole, whatever the model

    def __post_init__(self):
        if self.policy not in POLICIES:
            raise ValueError(f"unknown policy {self.policy!r}; expected one of {POLICIES}")
        if not self.replicas:
            raise ValueError("ReplicaPool needs at least one replica")
        self._by_id = {r.replica_id: r for r in self.replicas}
        self._ring = HashRing([r.replica_id for r in self.replicas], self.vnodes)
        self._breakers = BreakerBoard({r.replica_id: CircuitBreaker(f"replica {r.replica_id}", report_state=False)
                                       for r in self.replicas})
        self._waits = RetryAfterBook(settings.upstream_retry_after_max_s, clock=lambda: self.clock())

    # --- health ---------------------------------------------------------

    def mark_down(self, replica: Replica) -> None:
        replica.down_until = self.clock() + self.cooldown_s
        replica.connect_errors += 1
        logger.warning("replica %s marked down for %.0fs", replica.replica_id, self.cooldown_s)

    def mark_up(self, replica: Replica) -> None:
        replica.down_until = 0.0
        replica.failed_probe = False

    def gate(self, replica: Replica, tenant: str | None) -> Gate:
        """The breakers of one replica that a call of `tenant` answers to."""
        return self._breakers.gate(replica.replica_id, tenant=tenant)

    def note_wait(self, replica: Replica, tenant: str | None, error: ProviderError) -> None:
        """Keep the wait the replica's answer asks for, when it asks for one, and put the others first for a while."""
        if asks_to_wait(error):
            replica.busy_until = self.clock() + self.cooldown_s
        self._waits.note(replica.replica_id, None, error, tenant)

    def waiting(self, provider_id: str, tenant: str | None) -> ProviderError | None:
        """What a call of `tenant` gets when the replicas left have asked it to wait, or None when none has.

        The time it names is until any replica may take the call: one whose
        breaker is open may be tested, or one that was down tried, before
        the wait that was asked for is over (SK3-ROUTE-3).
        """
        refusals = [self._waits.refusal(provider_id, r.replica_id, None, tenant) for r in self.replicas
                    if self.gate(r, tenant).seconds_until_admitted() <= 0]
        refusal = min((r for r in refusals if r is not None), key=lambda r: r.retry_after_s or 0, default=None)
        if refusal is not None:
            refusal.retry_after_s = min(refusal.retry_after_s or 0, self._seconds_until_any(self.replicas, tenant))
        return refusal

    def _seconds_until_admitted(self, replica: Replica, tenant: str | None) -> float:
        """How long until the replica's breakers and its Retry-After let a call of `tenant` through."""
        return max(self.gate(replica, tenant).seconds_until_admitted(),
                   self._waits.seconds_left(replica.replica_id, None, tenant))

    def _admitted(self, tenant: str | None) -> list[Replica]:
        """The replicas whose breakers and waits would let a call of `tenant` through now."""
        return [r for r in self.replicas if self._seconds_until_admitted(r, tenant) <= 0]

    def seconds_until_another(self, tenant: str | None, than: Replica) -> float:
        """How long until a replica other than `than` would take a call of `tenant`: 0 when one would now."""
        return self._seconds_until_any([r for r in self.replicas if r is not than], tenant)

    def _seconds_until_any(self, replicas: list[Replica], tenant: str | None) -> float:
        now = self.clock()
        return min((max(r.seconds_down(now), self._seconds_until_admitted(r, tenant)) for r in replicas),
                   default=math.inf)

    def _candidates(self, exclude: set[str], tenant: str | None) -> list[Replica]:
        now = self.clock()
        admitted = [r for r in self._admitted(tenant) if r.replica_id not in exclude]
        # With every one of them down, try them rather than fail outright: a
        # connection may be possible again. A replica whose breaker is open
        # is not tried (it fails the calls it is given), nor is one that has
        # asked for no more calls yet. Nor, while the probe of any was answered
        # with an error, is one whose probe was not: it would keep the call.
        reachable = [r for r in admitted if r.is_up(now)]
        if not reachable:
            some_answer = any(r.failed_probe and r.may_serve for r in self.replicas)
            reachable = [r for r in admitted if r.may_serve or not r.failed_probe] if some_answer else admitted
        return self._not_busy_with_room(reachable, now) or reachable

    def _not_busy_with_room(self, reachable: list[Replica], now: float) -> list[Replica]:
        """Those that did not just answer "busy", as long as they can take a busy one's share.

        Measured by the load bound over all of them, the busy ones too: past
        it the call goes to the busy replica, which may refuse it. That is
        one refusal; filling the others past what they can hold is a wave.
        With nobody busy there is no share to take, and the policy alone
        decides: this rule used to keep a prefix from its owner, under the
        bound as it was, whenever a fuller replica had been left out
        (SK4-ROUTE-1).
        """
        if not any(r.busy_until > now for r in reachable):
            return reachable
        bound = self.load_bound(reachable)
        return [r for r in reachable if r.busy_until <= now and r.in_flight + 1 <= bound]

    # --- policies -------------------------------------------------------

    def pick(self, request: InferRouteRequest | None = None,
             exclude: set[str] | None = None, tenant: str | None = None) -> Replica | None:
        candidates = self._candidates(exclude or set(), tenant)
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


def _probe_limit_s() -> float:
    """Each replica's limit: a share of the time the health checker gives the whole probe."""
    left_s = anyio.current_effective_deadline() - anyio.current_time()
    return PROBE_SHARE * (left_s if math.isfinite(left_s) else DEFAULT_HEALTH_CHECK_TIMEOUT)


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

    async def _next(self, request: InferRouteRequest, tried: set[str], tenant: str | None) -> tuple[Replica, Gate]:
        """A replica not tried yet that will take the call, let through its breakers.

        When there is none, nothing was sent: a call held back while those
        left have asked for a wait, else ProviderUnreachable, which does count
        against the provider.
        """
        replica = self.pool.pick(request, exclude=tried, tenant=tenant) if len(tried) < self._max_attempts else None
        if replica is None:
            raise (self.pool.waiting(self._provider_id, tenant)
                   or ProviderUnreachable(self._provider_id, "no replica is taking calls"))
        tried.add(replica.replica_id)
        gate = self.pool.gate(replica, tenant)
        await gate.admit()  # pick() chose one that admits, and nothing ran in between
        return replica, gate

    async def _judge(self, replica: Replica, gate: Gate, error: BaseException, tenant: str | None) -> None:
        """What a call's failure says about the replica, and whether the provider hears of it."""
        if isinstance(error, RETRYABLE_CONNECT_ERRORS):
            self.pool.mark_down(replica)
            await gate.no_verdict()
        elif not isinstance(error, ProviderError):
            await gate.left()  # cancelled, or a failure of the gateway's own
        elif error.kind in (FailureKind.UNSUPPORTED, FailureKind.HELD_BACK):
            await gate.no_verdict()  # never sent
        else:
            if error.kind != FailureKind.PROVIDER:
                await gate.refused()
            elif error.provider_answered:
                await gate.succeeded()
            else:
                await gate.failed()
            self.pool.note_wait(replica, tenant, error)
            self._tell_the_provider(replica, error, tenant)

    def _tell_the_provider(self, replica: Replica, error: ProviderError, tenant: str | None) -> None:
        """What the failure of one replica means for the provider: nothing while another would take the call.

        The Retry-After it leaves with is the provider's: none while another
        replica is ready, so the caller asks again at once, else the time
        until the first of them is. One replica's own wait, taken for the
        provider's, kept every tenant from the healthy ones for up to a minute.
        """
        another_in_s = self.pool.seconds_until_another(tenant, than=replica)
        note_others_left(error, another_in_s <= 0)
        if asks_to_wait(error) and error.retry_after_s is not None:
            error.retry_after_s = min(error.retry_after_s, another_in_s) if another_in_s > 0 else None

    async def complete(self, request: InferRouteRequest, extra_headers: dict = None) -> InferRouteResponse:
        tenant = (extra_headers or {}).get(TENANT_HEADER)
        tried: set[str] = set()
        while True:
            replica, gate = await self._next(request, tried, tenant)
            replica.in_flight += 1
            try:
                response = await replica.adapter.complete(request, extra_headers=extra_headers)
            except BaseException as error:
                await self._judge(replica, gate, error, tenant)
                if not self._goes_elsewhere(error, tried):
                    raise
                continue
            finally:
                replica.in_flight -= 1
            await gate.succeeded()
            replica.served += 1
            response.provider = self._provider_id
            return response

    def _goes_elsewhere(self, error: BaseException, tried: set[str]) -> bool:
        """Whether the call may be tried on another replica: it never reached this one, and there is another."""
        if not isinstance(error, RETRYABLE_CONNECT_ERRORS):
            return False
        self.retries += 1
        return len(tried) < self._max_attempts

    async def stream(self, request: InferRouteRequest, extra_headers: dict = None) -> AsyncIterator[StreamEvent]:
        tenant = (extra_headers or {}).get(TENANT_HEADER)
        tried: set[str] = set()
        while True:
            replica, gate = await self._next(request, tried, tenant)
            replica.in_flight += 1
            started = False
            try:
                async for event in replica.adapter.stream(request, extra_headers=extra_headers):
                    if not started:
                        started = True
                        await gate.started()  # how it ends is the verdict (ROUTE-C1)
                    if isinstance(event, StreamEnd):
                        event.reply.provider = self._provider_id
                        await gate.succeeded()
                    gate.goes_on(waiting=False)
                    yield event
                    gate.goes_on(waiting=True)
                replica.served += 1
                return
            except BaseException as error:
                await self._judge(replica, gate, error, tenant)
                if started or not self._goes_elsewhere(error, tried):  # never replay a half-sent stream
                    raise
            finally:
                replica.in_flight -= 1

    async def health_check(self) -> Verdict:
        """True while any replica passes, None when none did and some gave no result, then UNSURE if any was, else False."""
        results = await asyncio.gather(*(self._probe(r, _probe_limit_s()) for r in self.pool.replicas))
        for replica, ok in zip(self.pool.replicas, results):
            if ok is True:
                self.pool.mark_up(replica)
            elif ok is not None:
                self.pool.mark_down(replica)
                replica.failed_probe, replica.may_serve = True, ok is UNSURE
        if True in results:
            return True
        if None in results:
            return None
        return UNSURE if UNSURE in results else False

    @staticmethod
    async def _probe(replica: Replica, limit_s: float) -> Verdict:
        """One replica's own probe, cut off at its own limit: a hung one costs the others nothing."""
        try:
            with anyio.fail_after(limit_s):
                answer = await replica.adapter.health_check()
        except Exception as e:  # a TimeoutError: it hangs, or its host is gone
            logger.debug("Health check failed for replica %s: %s", replica.replica_id, type(e).__name__)
            return False
        return answer if answer is None or answer is UNSURE else answer is True

    async def close(self) -> None:
        for r in self.pool.replicas:
            await r.adapter.close()
