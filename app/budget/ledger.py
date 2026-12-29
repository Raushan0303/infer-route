"""USD spend per tenant and period in Redis, with reservations that keep a cap honest under concurrency.

Reserve, then settle:
1. Before a provider is called, reserve an upper bound of what the call can
   cost. One Lua script checks every cap the request falls under (the
   tenant's month and day, the key's month and day) and holds the amount in
   all of them, or in none. Two requests racing for the last dollars cannot
   both get in: Redis runs the script as one step.
2. After the call, settle: give the reservation back and add the true cost.
   Errors, cancellations and timeouts settle at zero, which releases it all.

Amounts are integer nano-dollars: exact in Redis's 64-bit counters and in
Lua's doubles (up to about $9M per counter), and fine enough for a
one-token Haiku call.

Every reservation is also an entry in its scope's sorted set, scored by when
it expires (Redis server time, so instances with skewed clocks agree). A
reservation that outlives its TTL unsettled is presumed spent: its holder may
still be running (a stream longer than the TTL) or its settle was lost (Redis
was down at that moment), and either way money may have gone out. The next
reservation in that scope moves the expired amount from reserved to spent,
so it never frees room under the cap. A settle that does arrive later swaps
that presumed charge for the true cost. A crash costs its tenant the call's
upper bound, never the cap.

A reserve or a settle that Redis did not answer in time may have run or not,
and may still run later. Its reservation is closed again in the background
until Redis answers (app/budget/late_closes.py, MONEY-N2): the hold is swapped for
what the call cost ($0 for a refused reserve) only if it is there, and the
member is noted in the tenant's `closed` set, where a late copy of the
original command finds it and does nothing.

usage_log is the record of truth; the ledger is rebuilt from it when Redis
has lost it (MON-01). Each tenant has an epoch record: since when this
Redis has every charge of the tenant (Redis's time when first seen), and
every scope it has seen since then, by a reservation or by a settle (a
key with no cap is written by settles alone). A FLUSHALL or a restart without
persistence takes the record with it, and the next reservation or settle starts it
again from now. A scope is rebuilt before its cap is read when its period
began before the epoch, or when its ledger is gone although the record has
seen it (the ledger alone was evicted). Its spend becomes the larger of the
ledger's and usage_log's for that period, through `spend_log`
(app/budget/rebuild.py). A scope first seen in a period that began after
the epoch was seen whole and needs no query, so Postgres is asked only
after a loss, or once for a tenant this Redis has never seen. What no key
shows is a rollback (a restore from an older snapshot, a failover to a
replica that lagged): keys come back older, not missing, and only the
nightly reconcile raises them. A reservation the loss took with it is no longer held: when its
call settles, only the true cost is added (a hold that expired is charged in
full and kept in the scope's `expired` set, so its late settle still swaps
that charge for the true cost). An eviction can take a ledger and leave its
pending set: the rebuild then sets 'reserved' from the holds that set still
has, so they keep taking room until they settle, and the reconcile leaves
such a ledger's expired holds for that rebuild to charge.
"""
import asyncio
import logging
import math
import secrets
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Sequence

from app.budget.late_closes import LateCloses
from app.budget.shared_runs import SharedRuns, StillRunning, rebuilds_at_once
from app.core.loop_lateness import LoopLateness
from app.core.redis_store import RedisUnavailable, retry_after_s
from app.observability.metrics import budget_ledger_rebuilds_total

logger = logging.getLogger("inferroute")

NANOS_PER_USD = 1_000_000_000
_LEDGER_GRACE_S = 7 * 86_400  # ledgers outlive their period by this much (late settles still land)
# A tenant's epoch outlives its last reservation or settle by this much: an idle tenant
# whose epoch expired is rebuilt once from usage_log, and costs nothing meanwhile.
EPOCH_TTL_S = 62 * 86_400
# How long an expired hold stays known after its expiry: a settle later than
# this no longer takes back the presumed charge (the tenant keeps paying the bound).
EXPIRED_MEMORY_MS = 86_400_000

# How often a reservation that records a new scope in its tenant's epoch also
# drops the scopes whose ledgers have expired: the record stays as small as
# the tenant's live scopes, for one HGETALL an hour at most.
_EPOCH_PRUNE_EVERY_MS = 3_600_000

# Redis's time in ms, so that instances with skewed clocks agree.
CLOCK_LUA = """
local clock = redis.call('TIME')
local now_ms = tonumber(clock[1]) * 1000 + math.floor(tonumber(clock[2]) / 1000)
"""

# The reservations whose books a retry closed (`closed`, one sorted set per
# tenant, scored by when). Redis runs commands of different connections in any
# order, so the reserve or settle that got no answer may run after the retry
# that made up for it: without this note a refused call would take its hold
# then, or a settled one be charged twice.
# Needs now_ms (CLOCK_LUA).
CLOSED_LUA = """
local function is_closed(closed, member)
  return redis.call('ZSCORE', closed, member) ~= false
end

local function note_closed(closed, member)
  redis.call('ZADD', closed, now_ms, member)
  redis.call('ZREMRANGEBYSCORE', closed, '-inf', now_ms - """ + str(EXPIRED_MEMORY_MS) + """)
  redis.call('PEXPIRE', closed, """ + str(EXPIRED_MEMORY_MS) + """)
end
"""

# charge_expired: reservations whose holders never settled in time are
# charged as spent (they may still be spending), each kept in its scope's
# `expired` set so a late settle takes that charge back.
# Shared by the reserve script and the reconcile's (CHARGE_EXPIRED_SCRIPT).
_EXPIRY_LUA = CLOCK_LUA + """
local function charge_expired(ledger, pending, expired, ledger_ttl_s)
  local stale = redis.call('ZRANGEBYSCORE', pending, '-inf', now_ms, 'WITHSCORES')
  for j = 1, #stale, 2 do
    local entry = stale[j]
    local held = string.match(entry, '|(%d+)$')
    redis.call('HINCRBY', ledger, 'reserved', '-' .. held)
    redis.call('HINCRBY', ledger, 'spent', held)
    redis.call('ZADD', expired, stale[j + 1], entry)  -- a late settle takes this charge back
  end
  if #stale > 0 then
    redis.call('ZREMRANGEBYSCORE', pending, '-inf', now_ms)
    redis.call('ZREMRANGEBYSCORE', expired, '-inf', now_ms - """ + str(EXPIRED_MEMORY_MS) + """)
    redis.call('EXPIRE', expired, ledger_ttl_s)
  end
end
"""

# The tenant's epoch record, one hash so that it is lost whole or not at
# all: 'since' is when this Redis began to have every charge of the tenant
# (gone, after a flush, a restart without persistence or a first sight:
# from now), and one field per scope it has seen since then, holding when
# that scope's ledger expires. A ledger missing although its field is here
# was lost (an evicted key), not never created.
# Every script that writes a ledger notes its scope here, a settle as much as
# a reservation: a key spending with no cap writes its ledger through settles
# alone, and once a cap is set mid-period, a ledger evicted meanwhile must
# still read as lost (NEW-R1-01: it read as never created, and the key got
# its whole cap again on top of what it had spent).
# Needs now_ms (CLOCK_LUA).
EPOCH_LUA = """
local function epoch_since(epoch_key)
  local since = tonumber(redis.call('HGET', epoch_key, 'since') or '')
  if not since then
    since = now_ms
    redis.call('HSET', epoch_key, 'since', now_ms)
  end
  redis.call('EXPIRE', epoch_key, """ + str(EPOCH_TTL_S) + """)
  return since
end

-- Returns whether the scope must be rebuilt from usage_log before its cap is
-- read, and whether the record saw it for the first time. A first sight of a
-- period that began after 'since' was seen whole: marked rebuilt, no query.
local function note_scope(epoch_key, since, ledger, ttl, period_start_ms)
  if redis.call('HEXISTS', ledger, 'rebuilt') == 1 then
    return false, false
  end
  if redis.call('HEXISTS', epoch_key, ledger) == 1 then
    return true, false  -- seen before, and its ledger is gone or was never rebuilt
  end
  redis.call('HSET', epoch_key, ledger, now_ms + ttl * 1000)  -- from now on, gone means lost
  if period_start_ms >= since then
    redis.call('HSET', ledger, 'rebuilt', '1')
    redis.call('EXPIRE', ledger, ttl)
    return false, true
  end
  return true, true
end

-- Drops the fields of scopes whose ledgers have expired with their periods,
-- at most once per """ + str(_EPOCH_PRUNE_EVERY_MS) + """ ms, so the record stays as small as the
-- tenant's live scopes.
local function prune_epoch(epoch_key)
  if now_ms - tonumber(redis.call('HGET', epoch_key, 'pruned_at') or '0') <= """ + \
    str(_EPOCH_PRUNE_EVERY_MS) + """ then
    return
  end
  local record = redis.call('HGETALL', epoch_key)
  for j = 1, #record, 2 do
    local field = record[j]
    if field ~= 'since' and field ~= 'pruned_at' and tonumber(record[j + 1]) < now_ms then
      redis.call('HDEL', epoch_key, field)
    end
  end
  redis.call('HSET', epoch_key, 'pruned_at', now_ms)
end
"""

# KEYS: ledger_1, pending_1, expired_1, ..., ledger_n, pending_n, expired_n, epoch, closed
# ARGV: amount, reservation_id, reservation_ttl_ms, then per scope: cap, ledger_ttl_s, period_start_ms
# Returns {1} when held everywhere, {0, scope_index, spent, reserved} for the
# first full scope, {2, scope_index, ...} for the scopes to rebuild from
# usage_log first (nothing is held then), or {3} for a call already refused:
# it stopped waiting for this answer and closed the reservation, so nobody
# reads the {3}.
RESERVE_SCRIPT = _EXPIRY_LUA + EPOCH_LUA + CLOSED_LUA + """
local amount = tonumber(ARGV[1])
local member = ARGV[2] .. '|' .. ARGV[1]
local n = (#KEYS - 2) / 3
local epoch_key = KEYS[#KEYS - 1]
if is_closed(KEYS[#KEYS], member) then
  return {3}
end

-- Pass 0: a scope this Redis may not have whole is rebuilt from usage_log
-- before any cap is read from it.
local since = epoch_since(epoch_key)
local missing = {2}
local recorded = false
for i = 1, n do
  local rebuild, new = note_scope(epoch_key, since, KEYS[3 * i - 2], tonumber(ARGV[2 + 3 * i]),
                                  tonumber(ARGV[3 + 3 * i]))
  recorded = recorded or new
  if rebuild then
    missing[#missing + 1] = i
  end
end
if recorded then
  prune_epoch(epoch_key)
end
if #missing > 1 then
  return missing
end

-- Pass 1: charge expired reservations as spent, then check every cap.
-- Nothing is held until every scope has room.
for i = 1, n do
  local ledger, pending, expired = KEYS[3 * i - 2], KEYS[3 * i - 1], KEYS[3 * i]
  charge_expired(ledger, pending, expired, ARGV[2 + 3 * i])
  local cap = tonumber(ARGV[1 + 3 * i])
  local spent = tonumber(redis.call('HGET', ledger, 'spent') or '0')
  local reserved = tonumber(redis.call('HGET', ledger, 'reserved') or '0')
  if spent + reserved + amount > cap then
    return {0, i, spent, reserved}
  end
end

-- Pass 2: hold the amount in every scope.
local expires_ms = now_ms + tonumber(ARGV[3])
for i = 1, n do
  local ledger, pending = KEYS[3 * i - 2], KEYS[3 * i - 1]
  local ttl = ARGV[2 + 3 * i]
  redis.call('HINCRBY', ledger, 'reserved', ARGV[1])
  redis.call('ZADD', pending, expires_ms, member)
  redis.call('EXPIRE', ledger, ttl)
  redis.call('EXPIRE', pending, ttl)
end
return {1}
"""

# KEYS: ledger_1, pending_1, expired_1, ..., ledger_n, pending_n, expired_n (every scope the request
#       is counted in), epoch, closed
# ARGV: member ('' when nothing was reserved), held amount, actual amount,
#       again ('1': a retry of a reserve or settle that got no answer. It acts only when the hold is
#       still there, live or expired: gone, the first settle ran, or the reserve never did),
#       then per scope: ledger_ttl_s, held_here ('1' when the reservation was taken in that scope, '2' when
#       it was and the cost is charged elsewhere: its period ended first), period_start_ms
# Returns 1 when it acted, else 0.
SETTLE_SCRIPT = CLOCK_LUA + EPOCH_LUA + CLOSED_LUA + """
local member, held, actual, again = ARGV[1], ARGV[2], ARGV[3], ARGV[4] == '1'
local n = (#KEYS - 2) / 3
local epoch_key, closed = KEYS[#KEYS - 1], KEYS[#KEYS]
if member ~= '' and is_closed(closed, member) then
  return 0
end
if again then
  note_closed(closed, member)
  local there = false
  for i = 1, n do
    there = there or redis.call('ZSCORE', KEYS[3 * i - 1], member) ~= false
        or redis.call('ZSCORE', KEYS[3 * i], member) ~= false
  end
  if not there then
    return 0
  end
end
local since = epoch_since(epoch_key)
local recorded = false
for i = 1, n do
  local ledger, pending, expired = KEYS[3 * i - 2], KEYS[3 * i - 1], KEYS[3 * i]
  -- Noted before it is written: an uncapped scope's ledger is written here alone.
  local _, new = note_scope(epoch_key, since, ledger, tonumber(ARGV[2 + 3 * i]), tonumber(ARGV[4 + 3 * i]))
  recorded = recorded or new
  if member ~= '' and ARGV[3 + 3 * i] ~= '0' then
    if redis.call('ZREM', pending, member) == 1 then
      -- Still live: the hold is given back. Below zero only when an eviction took the hash and left
      -- :pending (NEW-R2-01): the hold went with the hash, and the next reservation rebuilds the rest.
      if redis.call('HINCRBY', ledger, 'reserved', '-' .. held) < 0 then
        redis.call('HSET', ledger, 'reserved', 0)
      end
    elseif redis.call('ZREM', expired, member) == 1 then
      -- It expired first, and the expiry charged it in full as spent:
      -- that presumed charge is taken back, the true cost replaces it.
      redis.call('HINCRBY', ledger, 'spent', '-' .. held)
    end
    -- Neither: Redis lost the hold (a flush), so there is nothing to give back.
  end
  if actual ~= '0' and ARGV[3 + 3 * i] ~= '2' then
    redis.call('HINCRBY', ledger, 'spent', actual)
  end
  redis.call('EXPIRE', ledger, ARGV[2 + 3 * i])
end
if recorded then
  prune_epoch(epoch_key)
end
return 1
"""

# Charge each scope's expired reservations as spent, as a reservation would,
# and return each ledger's spend after: what the reconcile compares with
# usage_log, so a call whose row is in the log and whose hold expired
# unsettled is counted once, not raised for and then charged again.
# A ledger with no 'rebuilt' mark is skipped (SK-AM-1): every reservation marks
# its scope first and an uncapped scope holds nothing, so holds under an
# unmarked ledger mean an eviction took its hash. Charged here, they would
# leave :pending, and the next reservation's rebuild (spent = max(ledger,
# usage_log)) would drop the presumed charge; left there, it counts them in
# 'reserved' and then charges the expired ones.
# KEYS: ledger_1, pending_1, expired_1, ..., ledger_n, pending_n, expired_n
# ARGV: per scope: ledger_ttl_s
CHARGE_EXPIRED_SCRIPT = _EXPIRY_LUA + """
local out = {}
for i = 1, #KEYS / 3 do
  local ledger = KEYS[3 * i - 2]
  if redis.call('HEXISTS', ledger, 'rebuilt') == 1 then
    charge_expired(ledger, KEYS[3 * i - 1], KEYS[3 * i], ARGV[i])
  end
  out[i] = tonumber(redis.call('HGET', ledger, 'spent') or '0')
end
return out
"""

# Raise each ledger's spend to what usage_log has for its period, never lower it.
# A rebuild also sets 'reserved' to the holds its :pending set still has
# (NEW-R2-01): an eviction can take the hash and leave that set, and its
# live holds must still take room. Their settles give each back once; left
# at 0, the first settle drove 'reserved' negative for the rest of the period.
# 'raised' counts how often that was done: a `ledger reset` that is reading usage_log meanwhile (app/budget/reset.py)
# must not take what the log gave for calls that settled.
# KEYS: ledger_1, pending_1, ..., ledger_n, pending_n
# ARGV: mark ('1': a rebuild, which marks the scope rebuilt and skips one
#       another request rebuilt first), then per scope: spent in the log (nanos), ledger_ttl_s
# Returns each ledger's spend before, or -1 for one skipped.
RAISE_TO_LOG_SCRIPT = """
local function held_in(pending)
  local total = 0
  for _, entry in ipairs(redis.call('ZRANGE', pending, 0, -1)) do
    total = total + tonumber(string.match(entry, '|(%d+)$'))
  end
  return total
end

local out = {}
for i = 1, #KEYS / 2 do
  local ledger, pending, logged = KEYS[2 * i - 1], KEYS[2 * i], ARGV[2 * i]
  if ARGV[1] == '1' and redis.call('HEXISTS', ledger, 'rebuilt') == 1 then
    out[i] = -1
  else
    local spent = tonumber(redis.call('HGET', ledger, 'spent') or '0')
    if tonumber(logged) > spent then
      redis.call('HSET', ledger, 'spent', logged)
      redis.call('HINCRBY', ledger, 'raised', 1)
    end
    if ARGV[1] == '1' then
      redis.call('HSET', ledger, 'reserved', held_in(pending))
      redis.call('HSET', ledger, 'rebuilt', '1')
    end
    redis.call('EXPIRE', ledger, ARGV[2 * i + 1])
    out[i] = spent
  end
end
return out
"""

# KEYS: ledgers. Returns the ones (1, 2, ...) that are still to be rebuilt.
MISSING_SCRIPT = """
local missing = {}
for i, ledger in ipairs(KEYS) do
  if redis.call('HEXISTS', ledger, 'rebuilt') == 0 then
    missing[#missing + 1] = i
  end
end
return missing
"""


def to_nanos(usd: float, *, round_up: bool = False) -> int:
    scaled = usd * NANOS_PER_USD
    return max(0, math.ceil(scaled) if round_up else round(scaled))


def to_usd(nanos: int) -> float:
    return round(nanos / NANOS_PER_USD, 9)


@dataclass(frozen=True)
class BudgetScope:
    """One counter a request is charged to: a tenant's or a key's spend in one period."""

    level: str  # "tenant" | "key"
    period: str  # "month" | "day"
    cap_usd: float | None  # None = counted, not capped
    ledger_key: str
    pending_key: str
    ttl_s: int
    resets_at: int  # unix seconds when the period ends
    # Whose spend in usage_log this is, from when: what a rebuild sums.
    tenant_id: str = ""
    key_id: str | None = None  # a key's scope; None for the tenant's
    starts_at: int = 0  # unix seconds when the period began

    @property
    def capped(self) -> bool:
        return self.cap_usd is not None

    @property
    def expired_key(self) -> str:
        """The holds that expired unsettled and were charged in full, so a late settle can take that back."""
        return self.ledger_key + ":expired"

    @property
    def epoch_key(self) -> str:
        """The tenant's epoch record: since when (Redis time, ms) this Redis has its every charge, and the scopes seen whole since."""
        return f"budget:{{{self.tenant_id}}}:epoch"

    @property
    def closed_key(self) -> str:
        """The tenant's reservations whose books a retry closed (CLOSED_LUA)."""
        return f"budget:{{{self.tenant_id}}}:closed"

    @property
    def summed_with(self) -> tuple:
        """What it has in common with the scopes of its tenant that one query sums with it (rebuild.spent_in_log).

        The tenant's month and day: whoever has a cap on both needs both. A
        tenant's keys only over the same period: one with a cap on its day
        alone must not wait for the month of the others.
        """
        return (self.level, self.starts_at, self.resets_at) if self.key_id else (self.level,)

    @property
    def period_word(self) -> str:
        """"monthly" or "daily", for messages."""
        return "daily" if self.period == "day" else "monthly"


@dataclass(frozen=True)
class Reservation:
    member: str
    amount_nanos: int
    scopes: tuple[BudgetScope, ...]  # the capped scopes holding it

    @property
    def amount_usd(self) -> float:
        return to_usd(self.amount_nanos)


@dataclass(frozen=True)
class Balance:
    scope: BudgetScope
    spent_usd: float
    reserved_usd: float

    @property
    def remaining_usd(self) -> float | None:
        if self.scope.cap_usd is None:
            return None
        return max(0.0, round(self.scope.cap_usd - self.spent_usd - self.reserved_usd, 9))


class BudgetExceeded(Exception):
    """The request's upper bound does not fit in one of its caps."""

    def __init__(self, scope: BudgetScope, *, spent_usd: float, reserved_usd: float, requested_usd: float):
        super().__init__(f"{scope.level} {scope.period_word} budget exceeded")
        self.scope = scope
        self.spent_usd = spent_usd
        self.reserved_usd = reserved_usd
        self.requested_usd = requested_usd


class BudgetStoreUnavailable(Exception):
    """Redis could not be reached, or did not answer in time (or usage_log, for a rebuild)."""

    def __init__(self, message: str, *, retry_after_s: int = 1, asked: bool = True):
        super().__init__(message)
        self.retry_after_s = retry_after_s  # the Retry-After its 503 carries
        self.asked = asked  # False: the breaker kept the command back, so Redis cannot have run it


# What a scope's period spent according to usage_log, in nano-dollars (app/budget/rebuild.py).
SpendLog = Callable[[BudgetScope], Awaitable[int]]

# A reservation rebuilds what it finds missing, then tries again; a third
# miss means Redis loses keys as fast as they are rebuilt.
_RESERVE_ATTEMPTS = 3
# How long a reservation waits for its scopes' rebuild, their turn among the tenant's others included. Longer than one
# sum may take (app/budget/rebuild.py), since they are up to four sums.
_REBUILD_WAIT_S = 10.0


class BudgetLedger:

    def __init__(self, redis, *, reservation_ttl_s: float = 900, timeout_s: float = 2.0,
                 spend_log: SpendLog | None = None):
        """`spend_log` None: nothing to rebuild from, so a missing scope starts from what Redis has."""
        self._redis = redis
        self._reservation_ttl_ms = int(reservation_ttl_s * 1000)
        self._timeout_s = timeout_s
        self._lateness = LoopLateness()
        self._spend_log = spend_log
        # A hold's expiry is known for EXPIRED_MEMORY_MS after it: later than that, no close can take it back.
        self.late_closes = LateCloses("budget hold", keep_s=reservation_ttl_s + EXPIRED_MEMORY_MS / 1000)
        self._reserve = redis.register_script(RESERVE_SCRIPT)
        self._settle = redis.register_script(SETTLE_SCRIPT)
        self._raise_to_log = redis.register_script(RAISE_TO_LOG_SCRIPT)
        self._charge_expired = redis.register_script(CHARGE_EXPIRED_SCRIPT)
        self._missing = redis.register_script(MISSING_SCRIPT)
        self._rebuilds = SharedRuns(rebuilds_at_once(), self._rebuild)

    async def reserve(self, scopes: Sequence[BudgetScope], amount_usd: float) -> Reservation:
        """Hold `amount_usd` in every scope, or raise BudgetExceeded naming the first one without room."""
        capped = tuple(s for s in scopes if s.capped)
        amount = to_nanos(amount_usd, round_up=True)
        reservation = Reservation(member=f"{secrets.token_hex(8)}|{amount}", amount_nanos=amount, scopes=capped)
        if not capped:
            return reservation
        args = [amount, reservation.member.split("|")[0], self._reservation_ttl_ms]
        for scope in capped:
            args += [to_nanos(scope.cap_usd), scope.ttl_s, scope.starts_at * 1000]
        keys = _keys(capped) + [capped[0].epoch_key, capped[0].closed_key]
        for _ in range(_RESERVE_ATTEMPTS):
            try:
                result = await self._run(self._reserve, keys, args)
            except (BudgetStoreUnavailable, asyncio.CancelledError) as e:
                # No answer (or nobody left to hear it): Redis may hold the amount for a call that never goes out.
                if getattr(e, "asked", True):
                    self.settle_late(capped, reservation, 0.0)
                raise
            if int(result[0]) != 2:
                break
            await self._rebuild_once([capped[int(i) - 1] for i in result[1:]])
        else:
            raise BudgetStoreUnavailable("the budget ledger lost its keys again while they were rebuilt")
        if int(result[0]) == 0:
            full = capped[int(result[1]) - 1]
            raise BudgetExceeded(full, spent_usd=to_usd(int(result[2])), reserved_usd=to_usd(int(result[3])),
                                 requested_usd=to_usd(amount))
        return reservation

    async def _rebuild_once(self, scopes: list[BudgetScope]) -> None:
        """Have each scope rebuilt, once for every reservation that waits for it."""
        try:
            await asyncio.gather(*(self._rebuilds.run(scope.ledger_key, scope, tenant_id=scope.tenant_id,
                                                      sum_of=scope.summed_with, within_s=_REBUILD_WAIT_S)
                                   for scope in scopes))
        except StillRunning as e:
            raise BudgetStoreUnavailable(f"the budget ledger is still being rebuilt ({e})") from None

    async def _rebuild(self, waiting: list[BudgetScope]) -> None:
        """Give each scope Redis may not have whole the larger of its spend and usage_log's, and mark it rebuilt."""
        # Another instance, or the run before this one, may have rebuilt some while they waited for their turn.
        missing = await self._run(self._missing, [scope.ledger_key for scope in waiting], [])
        scopes = [waiting[int(i) - 1] for i in missing]
        try:
            logged = await asyncio.gather(*(self._logged(scope) for scope in scopes))
        except Exception as e:  # usage_log is the record of truth: without it, the cap cannot be known
            raise BudgetStoreUnavailable(f"usage_log could not be read to rebuild the budget ledger "
                                         f"({type(e).__name__}: {e})", retry_after_s=retry_after_s(e)) from None
        before = await self.raise_to_log(list(zip(scopes, logged)), rebuild=True)
        for scope, in_log, spent in zip(scopes, logged, before):
            if spent is not None and in_log > spent:
                budget_ledger_rebuilds_total.labels(reason="missing").inc()
                logger.warning("Budget ledger %s had $%.6f of the $%.6f usage_log has for its period: rebuilt "
                               "from usage_log (Redis lost it)", scope.ledger_key, to_usd(spent), to_usd(in_log))

    async def _logged(self, scope: BudgetScope) -> int:
        return await self._spend_log(scope) if self._spend_log else 0

    async def raise_to_log(self, logged: list[tuple[BudgetScope, int]], *, rebuild: bool = False) -> list[int | None]:
        """Raise each scope's spend to `logged` nanos where it is below, never lower; return the spend before.

        `rebuild`: also mark each scope rebuilt, and skip (None) one another
        request already rebuilt.
        """
        if not logged:
            return []
        args: list = ["1" if rebuild else "0"]
        for scope, nanos in logged:
            args += [nanos, scope.ttl_s]
        keys = [key for scope, _ in logged for key in (scope.ledger_key, scope.pending_key)]
        before = await self._run(self._raise_to_log, keys, args)
        return [None if int(value) < 0 else int(value) for value in before]

    async def charge_expired(self, scopes: Sequence[BudgetScope]) -> list[int]:
        """Charge each scope's expired reservations as spent, as the next reservation would; return each spend after.

        One tenant's scopes per call (a Redis Cluster slot).
        """
        if not scopes:
            return []
        spent = await self._run(self._charge_expired, _keys(scopes), [scope.ttl_s for scope in scopes])
        return [int(value) for value in spent]

    async def settle(self, scopes: Sequence[BudgetScope], reservation: Reservation | None,
                     actual_usd: float) -> None:
        """Release the reservation (if any) and add `actual_usd` to every one of `scopes`.

        A scope that only the reservation has (a day that ended while the call
        ran) gives its hold back and is charged nothing.

        When Redis does not answer, raises BudgetStoreUnavailable, and settles
        the reservation in the background once it does (settle_late).
        """
        try:
            await self._settle_once(scopes, reservation, actual_usd, again=False)
        except (BudgetStoreUnavailable, asyncio.CancelledError):
            self.settle_late(scopes, reservation, actual_usd)
            raise

    def settle_late(self, scopes: Sequence[BudgetScope], reservation: Reservation | None, actual_usd: float) -> None:
        """Settle the reservation once Redis answers, in the background, if its hold is still there then.

        Without a hold there is nothing that says whether the first settle
        ran, so an uncapped tenant's spend is not tried again: it could be
        added twice. The nightly reconcile adds it from usage_log.
        """
        if reservation is not None and reservation.scopes:
            self.late_closes.add(lambda: self._settle_once(scopes, reservation, actual_usd, again=True))

    async def _settle_once(self, scopes: Sequence[BudgetScope], reservation: Reservation | None, actual_usd: float,
                           *, again: bool) -> None:
        counted = _unique(list(scopes) + list(reservation.scopes if reservation else ()))
        if not counted:
            return
        actual = to_nanos(actual_usd)
        args = [reservation.member if reservation else "", reservation.amount_nanos if reservation else 0, actual,
                1 if again else 0]
        held_in = {scope.ledger_key for scope in reservation.scopes} if reservation else set()
        charged = {scope.ledger_key for scope in scopes}
        for scope in counted:
            role = 0 if scope.ledger_key not in held_in else 1 if scope.ledger_key in charged else 2
            args += [scope.ttl_s, role, scope.starts_at * 1000]
        # One request's scopes are all one tenant's, so one epoch record (and one Cluster slot).
        await self._run(self._settle, _keys(counted) + [counted[0].epoch_key, counted[0].closed_key], args)

    async def balances(self, scopes: Sequence[BudgetScope]) -> list[Balance]:
        async def read() -> list[Balance]:
            pipe = self._redis.pipeline()
            for scope in scopes:
                pipe.hmget(scope.ledger_key, ["spent", "reserved"])
            rows = await pipe.execute()
            return [Balance(scope, to_usd(int(spent or 0)), to_usd(int(reserved or 0)))
                    for scope, (spent, reserved) in zip(scopes, rows)]

        try:
            async with asyncio.timeout(self._timeout_s):
                return await read()
        except Exception as e:
            raise BudgetStoreUnavailable(f"{type(e).__name__}: {e}") from None

    async def _run(self, script, keys: list[str], args: list):
        try:
            # Not asyncio's: a late event loop used it up, and refused holds that still waited for a connection.
            async with self._lateness.timeout(self._timeout_s):
                return await script(keys=keys, args=[str(a) for a in args])
        except Exception as e:  # connection refused, timeouts, script errors alike
            raise BudgetStoreUnavailable(f"{type(e).__name__}: {e}", retry_after_s=retry_after_s(e),
                                         asked=not isinstance(e, RedisUnavailable)) from None


def _keys(scopes: Sequence[BudgetScope]) -> list[str]:
    keys: list[str] = []
    for scope in scopes:
        keys += [scope.ledger_key, scope.pending_key, scope.expired_key]
    return keys


def _unique(scopes: list[BudgetScope]) -> list[BudgetScope]:
    seen: dict[str, BudgetScope] = {}
    for scope in scopes:
        seen.setdefault(scope.ledger_key, scope)
    return list(seen.values())


# --------------------------------------------------------------------------
# Which counters a request is charged to
# --------------------------------------------------------------------------


def _period_end(period: str, now: datetime) -> datetime:
    if period == "day":
        return datetime(now.year, now.month, now.day, tzinfo=timezone.utc) + timedelta(days=1)
    year, month = (now.year + 1, 1) if now.month == 12 else (now.year, now.month + 1)
    return datetime(year, month, 1, tzinfo=timezone.utc)


def _period_start(period: str, now: datetime) -> datetime:
    if period == "day":
        return datetime(now.year, now.month, now.day, tzinfo=timezone.utc)
    return datetime(now.year, now.month, 1, tzinfo=timezone.utc)


def _period_label(period: str, now: datetime) -> str:
    return now.strftime("%Y%m%d" if period == "day" else "%Y%m")


def _scope(level: str, owner: str, tenant_id: str, period: str, cap_usd: float | None,
           now: datetime, key_id: str | None = None) -> BudgetScope:
    # The {tenant_id} hash tag keeps all of one request's keys in one Redis
    # Cluster slot, which a multi-key script needs.
    ledger = f"budget:{{{tenant_id}}}:{owner}:{period}:{_period_label(period, now)}"
    ends = _period_end(period, now)
    return BudgetScope(
        level=level, period=period, cap_usd=cap_usd,
        ledger_key=ledger, pending_key=ledger + ":pending",
        ttl_s=int((ends - now).total_seconds()) + _LEDGER_GRACE_S,
        resets_at=int(ends.timestamp()),
        tenant_id=tenant_id, key_id=key_id, starts_at=int(_period_start(period, now).timestamp()),
    )


def scopes_at(scopes: Sequence[BudgetScope], now: datetime) -> list[BudgetScope]:
    """`scopes`, with each period that is over by `now` replaced by the one that `now` is in."""
    return [scope if now.timestamp() < scope.resets_at else
            _scope(scope.level, f"key:{scope.key_id}" if scope.level == "key" else "tenant", scope.tenant_id,
                   scope.period, scope.cap_usd, now, scope.key_id)
            for scope in scopes]


def budget_scopes(tenant_id: str, key_id: str | None, *, tenant_monthly_usd: float | None,
                  tenant_daily_usd: float | None, key_monthly_usd: float | None = None,
                  key_daily_usd: float | None = None, now: datetime | None = None) -> list[BudgetScope]:
    """Every counter a request is charged to. Uncapped ones are counted too, so a cap
    set in the middle of a month starts from what the tenant already spent."""
    now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    scopes = [
        _scope("tenant", "tenant", tenant_id, "month", tenant_monthly_usd, now),
        _scope("tenant", "tenant", tenant_id, "day", tenant_daily_usd, now),
    ]
    if key_id:
        scopes += [
            _scope("key", f"key:{key_id}", tenant_id, "month", key_monthly_usd, now, key_id),
            _scope("key", f"key:{key_id}", tenant_id, "day", key_daily_usd, now, key_id),
        ]
    return scopes
