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
"""
import asyncio
import math
import secrets
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Sequence

NANOS_PER_USD = 1_000_000_000
_LEDGER_GRACE_S = 7 * 86_400  # ledgers outlive their period by this much (late settles still land)

# KEYS: ledger_1, pending_1, ..., ledger_n, pending_n
# ARGV: amount, reservation_id, reservation_ttl_ms, then per scope: cap, ledger_ttl_s
# Returns {1} when held everywhere, or {0, scope_index, spent, reserved} for the first full scope.
RESERVE_SCRIPT = """
local amount = tonumber(ARGV[1])
local member = ARGV[2] .. '|' .. ARGV[1]
local clock = redis.call('TIME')
local now_ms = tonumber(clock[1]) * 1000 + math.floor(tonumber(clock[2]) / 1000)
local n = #KEYS / 2

-- Pass 1: charge reservations whose holders never settled in time as spent
-- (they may still be spending), then check every cap. Nothing is held
-- until every scope has room.
for i = 1, n do
  local ledger, pending = KEYS[2 * i - 1], KEYS[2 * i]
  local stale = redis.call('ZRANGEBYSCORE', pending, '-inf', now_ms)
  for _, entry in ipairs(stale) do
    local held = string.match(entry, '|(%d+)$')
    redis.call('HINCRBY', ledger, 'reserved', '-' .. held)
    redis.call('HINCRBY', ledger, 'spent', held)
  end
  if #stale > 0 then
    redis.call('ZREMRANGEBYSCORE', pending, '-inf', now_ms)
  end
  local cap = tonumber(ARGV[2 + 2 * i])
  local spent = tonumber(redis.call('HGET', ledger, 'spent') or '0')
  local reserved = tonumber(redis.call('HGET', ledger, 'reserved') or '0')
  if spent + reserved + amount > cap then
    return {0, i, spent, reserved}
  end
end

-- Pass 2: hold the amount in every scope.
local expires_ms = now_ms + tonumber(ARGV[3])
for i = 1, n do
  local ledger, pending = KEYS[2 * i - 1], KEYS[2 * i]
  local ttl = ARGV[3 + 2 * i]
  redis.call('HINCRBY', ledger, 'reserved', ARGV[1])
  redis.call('ZADD', pending, expires_ms, member)
  redis.call('EXPIRE', ledger, ttl)
  redis.call('EXPIRE', pending, ttl)
end
return {1}
"""

# KEYS: ledger_1, pending_1, ..., ledger_n, pending_n (every scope the request is counted in)
# ARGV: member ('' when nothing was reserved), held amount, actual amount,
#       then per scope: ledger_ttl_s, held_here ('1' when the reservation was taken in that scope)
SETTLE_SCRIPT = """
local member, held, actual = ARGV[1], ARGV[2], ARGV[3]
local n = #KEYS / 2
for i = 1, n do
  local ledger, pending = KEYS[2 * i - 1], KEYS[2 * i]
  if member ~= '' and ARGV[3 + 2 * i] == '1' then
    if redis.call('ZREM', pending, member) == 1 then
      -- Still live: the hold is given back.
      redis.call('HINCRBY', ledger, 'reserved', '-' .. held)
    else
      -- It expired first, and the expiry charged it in full as spent:
      -- that presumed charge is taken back, the true cost replaces it.
      redis.call('HINCRBY', ledger, 'spent', '-' .. held)
    end
  end
  if actual ~= '0' then
    redis.call('HINCRBY', ledger, 'spent', actual)
  end
  redis.call('EXPIRE', ledger, ARGV[2 + 2 * i])
end
return 1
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

    @property
    def capped(self) -> bool:
        return self.cap_usd is not None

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
    """Redis could not be reached, or did not answer in time."""


class BudgetLedger:

    def __init__(self, redis, *, reservation_ttl_s: float = 900, timeout_s: float = 2.0):
        self._redis = redis
        self._reservation_ttl_ms = int(reservation_ttl_s * 1000)
        self._timeout_s = timeout_s
        self._reserve = redis.register_script(RESERVE_SCRIPT)
        self._settle = redis.register_script(SETTLE_SCRIPT)

    async def reserve(self, scopes: Sequence[BudgetScope], amount_usd: float) -> Reservation:
        """Hold `amount_usd` in every scope, or raise BudgetExceeded naming the first one without room."""
        capped = tuple(s for s in scopes if s.capped)
        amount = to_nanos(amount_usd, round_up=True)
        reservation = Reservation(member=f"{secrets.token_hex(8)}|{amount}", amount_nanos=amount, scopes=capped)
        if not capped:
            return reservation
        args = [amount, reservation.member.split("|")[0], self._reservation_ttl_ms]
        for scope in capped:
            args += [to_nanos(scope.cap_usd), scope.ttl_s]
        result = await self._run(self._reserve, _keys(capped), args)
        if int(result[0]) != 1:
            full = capped[int(result[1]) - 1]
            raise BudgetExceeded(full, spent_usd=to_usd(int(result[2])), reserved_usd=to_usd(int(result[3])),
                                 requested_usd=to_usd(amount))
        return reservation

    async def settle(self, scopes: Sequence[BudgetScope], reservation: Reservation | None,
                     actual_usd: float) -> None:
        """Release the reservation (if any) and add `actual_usd` to every scope."""
        counted = _unique(list(scopes) + list(reservation.scopes if reservation else ()))
        if not counted:
            return
        actual = to_nanos(actual_usd)
        args = [reservation.member if reservation else "", reservation.amount_nanos if reservation else 0, actual]
        held_in = {scope.ledger_key for scope in reservation.scopes} if reservation else set()
        for scope in counted:
            args += [scope.ttl_s, 1 if scope.ledger_key in held_in else 0]
        await self._run(self._settle, _keys(counted), args)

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
            async with asyncio.timeout(self._timeout_s):
                return await script(keys=keys, args=[str(a) for a in args])
        except Exception as e:  # connection refused, timeouts, script errors alike
            raise BudgetStoreUnavailable(f"{type(e).__name__}: {e}") from None


def _keys(scopes: Sequence[BudgetScope]) -> list[str]:
    keys: list[str] = []
    for scope in scopes:
        keys += [scope.ledger_key, scope.pending_key]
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


def _period_label(period: str, now: datetime) -> str:
    return now.strftime("%Y%m%d" if period == "day" else "%Y%m")


def _scope(level: str, owner: str, tenant_id: str, period: str, cap_usd: float | None,
           now: datetime) -> BudgetScope:
    # The {tenant_id} hash tag keeps all of one request's keys in one Redis
    # Cluster slot, which a multi-key script needs.
    ledger = f"budget:{{{tenant_id}}}:{owner}:{period}:{_period_label(period, now)}"
    ends = _period_end(period, now)
    return BudgetScope(
        level=level, period=period, cap_usd=cap_usd,
        ledger_key=ledger, pending_key=ledger + ":pending",
        ttl_s=int((ends - now).total_seconds()) + _LEDGER_GRACE_S,
        resets_at=int(ends.timestamp()),
    )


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
            _scope("key", f"key:{key_id}", tenant_id, "month", key_monthly_usd, now),
            _scope("key", f"key:{key_id}", tenant_id, "day", key_daily_usd, now),
        ]
    return scopes
