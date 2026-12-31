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


class Lru(OrderedDict):
    """A dict bounded to the _MAX_LOCAL_ENTRIES keys written last."""

    def touch(self, key, value) -> None:
        self[key] = value
        self.move_to_end(key)
        if len(self) > _MAX_LOCAL_ENTRIES:
            self.popitem(last=False)


class LocalTokenBuckets:
    """The rate limiter's token buckets, kept in this process: the same arithmetic as its Lua script."""

    def __init__(self, clock: Callable[[], float] = time.time):
        self._clock = clock
        self._buckets: Lru = Lru()  # key -> (tokens, last refill time)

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


# No counter has this build.
IN_DOUBT = ""


@dataclass(frozen=True)
class OutageUse:
    """Tokens calls used while Redis was away, for one of its counters that is not known to have them.

    `build` says which build of the counter (app/ratelimit/quota.py) this
    process had last seen when the first of the calls took its hold: one with
    a later build may have the tokens, from usage_log. IN_DOUBT when that
    cannot be told apart any more.
    """

    tokens: int
    build: str

    def plus(self, tokens: int, build: str) -> "OutageUse":
        return OutageUse(self.tokens + tokens, build if build == self.build else IN_DOUBT)


class LocalQuotaCounters:
    """Token counts per quota counter key while Redis cannot be asked.

    A counter starts from the last count Redis gave this process for it, not
    from zero: a tenant near its limit when Redis went away stays near it.
    What calls held here used is kept per quota scope until Redis has it
    (unsynced), every counter of the scope's: a past day's or month's too, for
    an outage across midnight. Until then this process counts it itself, on
    top of what Redis says (kept). Each map is bounded: past the
    _MAX_LOCAL_ENTRIES most recent scopes, one loses its outage use (the limit
    loosens).
    """

    def __init__(self):
        self._known: Lru = Lru()  # counter key -> Redis's last count, and the use kept here then
        self._builds: Lru = Lru()  # counter key -> the build Redis's last count was of
        self._counted: Lru = Lru()  # counter key -> tokens counted here since then
        self._unsynced: Lru = Lru()  # quota scope -> {counter key: OutageUse}

    def observe(self, key: str, count: int, build: str) -> None:
        """Redis answered with `count` for `key`, which was of `build`: count from there next time."""
        self._known.touch(key, count)
        self._builds.touch(key, build)
        self._counted.pop(key, None)

    def build(self, key: str) -> str:
        """The build of the counter that Redis last answered with."""
        return self._builds.get(key, IN_DOUBT)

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

    def settle(self, scope: str, keys: tuple[str, str], held: int, used: int, *, builds: tuple[str, str]) -> None:
        """A call held here used `used`. `builds`: of each counter, as this process knew them when it took the hold."""
        for key in keys:
            # Never below zero: a hold taken before Redis answered again (observe) gives back
            # tokens this count no longer has.
            self._counted.touch(key, max(0, self._counted.get(key, 0) + used - held))
        if used > 0:
            uses = dict(self._unsynced.get(scope, {}))
            for key, build in zip(keys, builds, strict=True):
                uses[key] = uses[key].plus(used, build) if key in uses else OutageUse(used, build)
            self._unsynced.touch(scope, uses)

    def kept(self, scope: str, keys: tuple[str, str]) -> tuple[int, int]:
        """What calls used here that Redis's count of each key is not known to have."""
        uses = self._unsynced.get(scope, {})
        daily, monthly = (uses[key].tokens if key in uses else 0 for key in keys)
        return daily, monthly

    def in_redis_too(self, scope: str, keys: tuple[str, str], kept: tuple[int, int], *,
                     builds: tuple[str, str]) -> tuple[int, int]:
        """The part of `kept`, read before Redis answered, that its counts, of `builds`, may have as well.

        None of it when the counter is still of the build this process last
        saw before those calls: no sum of usage_log was read into it since.
        """
        uses = self._unsynced.get(scope, {})

        def maybe(key: str, tokens: int, build: str) -> int:
            use = uses.get(key)  # none: it was handed in while Redis answered
            return 0 if use is not None and use.build == build != IN_DOUBT else tokens

        daily, monthly = map(maybe, keys, kept, builds)
        return daily, monthly

    def unsynced(self) -> list[tuple[str, dict[str, OutageUse]]]:
        """Every scope's use that Redis is not known to have."""
        return list(self._unsynced.items())

    def sending(self, scope: str) -> None:
        """The scope's use is on its way to Redis: from now until its answer, Redis may have it or not."""
        uses = self._unsynced.get(scope, {})
        self._unsynced[scope] = {key: OutageUse(use.tokens, IN_DOUBT) for key, use in uses.items()}

    def synced(self, scope: str, sent: dict[str, OutageUse]) -> None:
        """Redis has what was `sent`. Use that came in meanwhile stays."""
        left = {}
        for key, use in self._unsynced.pop(scope, {}).items():
            tokens = use.tokens - (sent[key].tokens if key in sent else 0)
            if tokens > 0:
                left[key] = OutageUse(tokens, use.build)
        if left:
            self._unsynced.touch(scope, left)
