"""Set a tenant's counters in Redis to what usage_log has, plus the holds of calls still running.

An operator's repair (python -m app.admin ledger reset). The ledgers and the
token quotas err on the tenant's side of the limit: an unknown cost is
charged at its bound, a hold nobody settled stays charged, and nothing that
runs by itself ever lowers a counter (app/budget/rebuild.py raises only). So
a counter that is too high (lost replies on a release before MONEY-N2, a
crash that left large holds) stays too high until its period ends. This
lowers it, on purpose and by hand.

Calls go on while it runs. A call that settles just before the log is read
may have its row still on its way there (rows are written in batches), so a
counter set to the log's sum would lose it. Each counter is therefore read
first, then the log after `wait_s`, and what settled in between is added on
top. A call that settles during the wait and whose row lands in it is counted
twice: that errs on the safe side, by those few calls.

A hold that expired unsettled is dropped, not kept: it is what makes a
counter too high. A stream still running past its hold's expiry is counted
when it settles.
"""
import asyncio
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Protocol

from app.budget.ledger import CLOCK_LUA, EPOCH_LUA, NANOS_PER_USD, BudgetScope, SpendLog, budget_scopes
from app.ratelimit.quota import HELD_LUA, WHOLE_LUA, QuotaCounter, TokenLog

_HELD_LUA = CLOCK_LUA + HELD_LUA

# What calls have settled, apart from every hold, live or expired: the figure that only moves when a call
# settles. An expiry moves a hold from `reserved` to `spent`, so an expired hold's charge is taken out.
_SETTLED_USD_LUA = """
local spent = tonumber(redis.call('HGET', KEYS[1], 'spent') or '0')
local settled = spent - held_in(KEYS[3], '-inf')
"""
_SETTLED_TOKENS_LUA = """
local spent = tonumber(redis.call('GET', KEYS[1]) or '0')
local settled = spent - held_in(KEYS[2], '-inf')
"""

# Both kinds return {counted (holds included), settled}.
_READ_USD = _HELD_LUA + _SETTLED_USD_LUA + """
return {spent + tonumber(redis.call('HGET', KEYS[1], 'reserved') or '0'), settled}
"""
_READ_TOKENS = _HELD_LUA + _SETTLED_TOKENS_LUA + "return {spent, settled}"

# ARGV: what usage_log has, `settled` as it was read before the log, ttl_s. Returns {counted now, of which held}.
_NEW_SPEND_LUA = """
local new_spent = tonumber(ARGV[1]) + math.max(0, settled - tonumber(ARGV[2]))
"""
# Both resets record the counter as whole in the tenant's epoch, which epoch_since() makes, with its
# expiry, for a tenant this Redis has not seen.
# KEYS: ledger, pending, expired, epoch
_RESET_USD = _HELD_LUA + EPOCH_LUA + _SETTLED_USD_LUA + _NEW_SPEND_LUA + """
local held = held_in(KEYS[2], '(' .. now_ms)
redis.call('ZREMRANGEBYSCORE', KEYS[2], '-inf', now_ms)
redis.call('DEL', KEYS[3])
redis.call('HSET', KEYS[1], 'spent', string.format('%.0f', new_spent), 'reserved', string.format('%.0f', held),
           'rebuilt', '1')
redis.call('EXPIRE', KEYS[1], ARGV[3])
epoch_since(KEYS[4])
redis.call('HSET', KEYS[4], KEYS[1], now_ms + tonumber(ARGV[3]) * 1000)
return {new_spent + held, held}
"""
# KEYS: counter, its holds, epoch
_RESET_TOKENS = CLOCK_LUA + WHOLE_LUA + EPOCH_LUA + _SETTLED_TOKENS_LUA + _NEW_SPEND_LUA + """
local held = held_in(KEYS[2], '(' .. now_ms)
redis.call('ZREMRANGEBYSCORE', KEYS[2], '-inf', now_ms)
redis.call('SET', KEYS[1], string.format('%.0f', new_spent + held), 'EX', ARGV[3])
epoch_since(KEYS[3])
note_rebuilt(KEYS[3], KEYS[1], ARGV[3])  -- so that use still to come from another instance's outage is not added again
return {new_spent + held, held}
"""


class Counter(Protocol):
    """One counter in Redis that usage_log can be summed for."""

    name: str  # its key in Redis
    unit: float  # what one count is worth in what the operator reads (USD, tokens)

    async def read(self) -> tuple[int, int]:
        """(counted, settled): with every hold in it, and without."""

    async def in_log(self) -> int: ...

    async def set_to(self, logged: int, settled_before: int) -> tuple[int, int]:
        """(counted now, of which held by calls still running)."""


class SpendCounter:
    unit: float = 1 / NANOS_PER_USD

    def __init__(self, redis, scope: BudgetScope, spend_log: SpendLog):
        self._redis, self._scope, self._spend_log = redis, scope, spend_log
        self.name = scope.ledger_key
        self._keys = [scope.ledger_key, scope.pending_key, scope.expired_key, scope.epoch_key]

    async def read(self) -> tuple[int, int]:
        return _pair(await self._redis.eval(_READ_USD, 4, *self._keys))

    async def in_log(self) -> int:
        return await self._spend_log(self._scope)

    async def set_to(self, logged: int, settled_before: int) -> tuple[int, int]:
        return _pair(await self._redis.eval(_RESET_USD, 4, *self._keys, logged, settled_before, self._scope.ttl_s))


class TokenCounter:
    unit: float = 1

    def __init__(self, redis, counter: QuotaCounter, token_log: TokenLog):
        self._redis, self._counter, self._token_log = redis, counter, token_log
        self.name = counter.key
        self._keys = [counter.key, counter.holds_key, counter.epoch_key]

    async def read(self) -> tuple[int, int]:
        return _pair(await self._redis.eval(_READ_TOKENS, 3, *self._keys))

    async def in_log(self) -> int:
        since = datetime.fromtimestamp(self._counter.starts_ms / 1000, timezone.utc)
        return await self._token_log(self._counter.tenant_id, self._counter.key_id, since)

    async def set_to(self, logged: int, settled_before: int) -> tuple[int, int]:
        return _pair(await self._redis.eval(_RESET_TOKENS, 3, *self._keys, logged, settled_before,
                                            self._counter.ttl_s))


def _pair(result) -> tuple[int, int]:
    first, second = result
    return int(first), int(second)


@dataclass(frozen=True)
class Planned:
    """A counter, what Redis had in it, and what usage_log has for it."""

    counter: Counter
    counted: int
    settled: int
    logged: int

    def to_dict(self) -> dict:
        return {"counter": self.counter.name, "before": self._shown(self.counted), "usage_log": self._shown(self.logged)}

    def _shown(self, count: int) -> float:
        return round(count * self.counter.unit, 9)

    async def apply(self) -> dict:
        after, held = await self.counter.set_to(self.logged, self.settled)
        return {**self.to_dict(), "after": self._shown(after), "held_by_running_calls": self._shown(held)}


async def plan_reset(counters: Sequence[Counter], *, wait_s: float,
                     sleep: Callable[[float], Awaitable[None]] = asyncio.sleep) -> list[Planned]:
    """What a reset would do. `wait_s`: how long a settled call's row may take to reach usage_log."""
    read = [await counter.read() for counter in counters]
    await sleep(wait_s)
    logged = [await counter.in_log() for counter in counters]
    return [Planned(counter, counted, settled, in_log)
            for counter, (counted, settled), in_log in zip(counters, read, logged, strict=True)]


def spend_scopes(tenant_id: str, key_ids: Sequence[str]) -> list[BudgetScope]:
    """The tenant's month and day, and those of each of its keys."""
    now = datetime.now(timezone.utc)
    scopes: dict[str, BudgetScope] = {}
    for key_id in (None, *key_ids):
        for scope in budget_scopes(tenant_id, key_id, tenant_monthly_usd=None, tenant_daily_usd=None, now=now):
            scopes.setdefault(scope.ledger_key, scope)
    return list(scopes.values())
