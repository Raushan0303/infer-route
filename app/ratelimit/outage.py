"""What a rate limit and a token quota do while Redis cannot be asked: count in this process, or refuse.

They used to let every call through uncounted (SEC-G2): a tenant limited by
rpm or by tokens alone ran without limit for as long as Redis was down,
hung, or out of connections. Now each check that Redis cannot answer
either:
- counts in this process ("local"): the limit still holds, per process, so
  at worst N times looser with N gateway processes; or
- refuses ("closed"): a 503 limits_unavailable with a Retry-After, which
  meshloop waits out and retries.

The gateway-wide defaults are INFERROUTE_RATE_LIMIT_ON_STORE_OUTAGE (local)
and INFERROUTE_QUOTA_ON_STORE_OUTAGE (closed); a plan's (or a key's)
rate_limit_on_outage and quota_on_outage choose for it. USD budgets always
refuse: a dollar cap counted from zero in each process is no cap.
"""
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

OutageMode = Literal["local", "closed"]
OUTAGE_MODES: tuple[str, ...] = ("local", "closed")

# Buckets and counters one process keeps at most; the least recently used go
# first (a bucket forgotten is a full one: the limit loosens, never tightens).
_MAX_LOCAL_ENTRIES = 100_000


class LimitsUnavailable(Exception):
    """A limit could not be checked and its plan refuses to run unchecked: a 503 limits_unavailable."""

    def __init__(self, limit: str, retry_after_s: int):
        super().__init__(f"the {limit} store is unavailable")
        self.limit = limit  # "rate", "quota" or "budget"
        self.retry_after_s = retry_after_s


def outage_mode(field: str, default: OutageMode | None, *plans) -> OutageMode | None:
    """The first plan (a key's limits, then its tenant's) that sets `field`, else `default`."""
    for plan in plans:
        value = getattr(plan, field, None) if plan is not None else None
        if value is not None:
            return value
    return default


class _Lru(OrderedDict):
    def touch(self, key, value) -> None:
        self[key] = value
        self.move_to_end(key)
        if len(self) > _MAX_LOCAL_ENTRIES:
            self.popitem(last=False)


class LocalTokenBuckets:
    """The rate limiter's token buckets, kept in this process: the same arithmetic as its Lua script."""

    def __init__(self, clock: Callable[[], float] = time.time):
        self._clock = clock
        self._buckets: _Lru = _Lru()  # key -> (tokens, last refill time)

    def take(self, key: str, capacity: float, refill_per_s: float, cost: float) -> tuple[bool, int, int]:
        """(allowed, tokens left, seconds until `cost` would fit)."""
        now = self._clock()
        tokens, last = self._buckets.get(key, (capacity, now))
        tokens = min(capacity, tokens + max(0.0, now - last) * refill_per_s)
        allowed = tokens >= cost
        retry_after = 0
        if allowed:
            tokens -= cost
        else:
            retry_after = int(-(-(cost - tokens) // refill_per_s))  # ceil, as the script does
        self._buckets.touch(key, (tokens, now))
        return allowed, int(tokens), retry_after


@dataclass(frozen=True)
class LocalFit:
    allowed: bool
    used: tuple[int, int]  # (daily, monthly) before this call, as this process counts them


class LocalQuotaCounters:
    """Token counts per quota counter key while Redis cannot be asked.

    A counter starts from the last count Redis gave this process for it, not
    from zero: a tenant near its limit when Redis went away stays near it.
    What calls held here used is kept per quota scope, to add to Redis on the
    scope's next reservation that Redis answers (take_unsynced), so the
    outage's tokens are not lost from the counters: every counter of the
    scope then, a past day's or month's included (an outage across midnight).
    Each map is bounded: a scope that never calls again, past the
    _MAX_LOCAL_ENTRIES most recent, loses its outage use (the limit loosens).
    """

    def __init__(self):
        self._known: _Lru = _Lru()  # counter key -> Redis's last count
        self._counted: _Lru = _Lru()  # counter key -> tokens counted here since then
        self._unsynced: _Lru = _Lru()  # quota scope -> {counter key: tokens used here, not yet in Redis}

    def observe(self, key: str, count: int) -> None:
        """Redis answered with `count` for `key`: count from there next time."""
        self._known.touch(key, count)
        self._counted.pop(key, None)

    def _used(self, key: str) -> int:
        return self._known.get(key, 0) + self._counted.get(key, 0)

    def reserve(self, keys: tuple[str, str], tokens: int, limits: tuple[int, int]) -> LocalFit:
        """Hold `tokens` in both counters when they fit under both limits, as the Redis script does."""
        used = (self._used(keys[0]), self._used(keys[1]))
        fits = all(u < limit and u + tokens <= limit for u, limit in zip(used, limits, strict=True))
        if fits:
            for key in keys:
                self._counted.touch(key, self._counted.get(key, 0) + tokens)
        return LocalFit(allowed=fits, used=used)

    def settle(self, scope: str, keys: tuple[str, str], held: int, used: int) -> None:
        for key in keys:
            # Never below zero: a hold taken before Redis answered again (observe) gives back
            # tokens this count no longer has.
            self._counted.touch(key, max(0, self._counted.get(key, 0) + used - held))
        if used > 0:
            self.restore_unsynced(scope, dict.fromkeys(keys, used))

    def take_unsynced(self, scope: str) -> dict[str, int]:
        """Every counter of `scope` with use not yet in Redis, and how much; forgotten here until restored."""
        return self._unsynced.pop(scope, {})

    def restore_unsynced(self, scope: str, pending: dict[str, int]) -> None:
        unsynced = self._unsynced.get(scope, {})
        for key, tokens in pending.items():
            unsynced[key] = unsynced.get(key, 0) + tokens
        self._unsynced.touch(scope, unsynced)
