import time
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from app.core.config import settings
from app.core.constants import QUOTA_DAILY_KEY_PREFIX, QUOTA_MONTHLY_KEY_PREFIX
from app.core.redis_store import retry_after_s
from app.observability.metrics import limit_checks_failed_open_total, limit_checks_without_store_total
from app.ratelimit.outage import LimitsUnavailable, LocalQuotaCounters, OutageMode

logger = logging.getLogger("inferroute")


@dataclass
class QuotaResult:
    allowed: bool
    daily_remaining: int
    monthly_remaining: int
    reset_at: int  # unix time when the exhausted window resets
    # Refused because the call alone is larger than a limit: no reset makes
    # room for it, so asking again later cannot help.
    exceeds_limit: bool = False
    # Refused only for the tokens calls still in flight hold: the call fits
    # once they settle, which they do in seconds, to what they used.
    held_by_calls_in_flight: bool = False

    @property
    def retry_after_s(self) -> int:
        """Seconds to wait, for a Retry-After header (a delay, never a timestamp).

        Until the window resets, or (when only calls in flight are in the way)
        about the length of one call, whichever is sooner.
        """
        until_reset = max(1, self.reset_at - int(time.time()))
        return min(HELD_RETRY_AFTER_S, until_reset) if self.held_by_calls_in_flight else until_reset

    @property
    def retry_at(self) -> int:
        """Unix time to ask again: Retry-After as a timestamp, for a client that reads the body.

        It equals reset_at unless only calls in flight are in the way: then
        reset_at still says when the window resets, hours away, while the room
        is back in seconds.
        """
        return int(time.time()) + self.retry_after_s


# How long a call refused only for the holds of calls in flight waits: about
# the length of one long call. A hold is pessimistic (a token per input byte,
# plus the whole output cap) and settles to what its call used, so the room
# is usually back by then; meshloop's two retries wait 30 s in all.
HELD_RETRY_AFTER_S = 15


# Counters outlive their window by a margin, then expire: an idle tenant's
# old days and months cost no memory.
_DAILY_TTL_S = 2 * 86_400
_MONTHLY_TTL_S = 35 * 86_400

# A limit no counter reaches: for a scope that caps only one of its windows.
UNLIMITED = 2**62

# KEYS: daily counter, monthly counter, the tokens of each held by calls in flight (daily, monthly)
# ARGV: tokens to hold, daily limit, monthly limit, daily ttl_s, monthly ttl_s
# Returns {allowed, daily_used, monthly_used, daily_held, monthly_held}; when
# allowed, the counts include the tokens just held. A counter counts used and
# held tokens together (that is what a call must fit under); the held keys
# say how much of it calls in flight hold, so a refusal can tell whether
# waiting for them is enough (_refusal).
# A call is let in only when its upper bound fits under both limits, counting
# the tokens held by calls still in flight, and holds that bound at once: two
# concurrent calls cannot both see the same room, and no call can take a
# scope past its limit. (Checking only that the scope was under its limit let
# one call through with room for a token, to spend its whole bound past it.)
RESERVE_SCRIPT = """
local daily = tonumber(redis.call('GET', KEYS[1]) or '0')
local monthly = tonumber(redis.call('GET', KEYS[2]) or '0')
local tokens = tonumber(ARGV[1])
local daily_limit, monthly_limit = tonumber(ARGV[2]), tonumber(ARGV[3])
local daily_held = math.max(0, tonumber(redis.call('GET', KEYS[3]) or '0'))
local monthly_held = math.max(0, tonumber(redis.call('GET', KEYS[4]) or '0'))
if daily >= daily_limit or monthly >= monthly_limit
    or daily + tokens > daily_limit or monthly + tokens > monthly_limit then
  return {0, daily, monthly, daily_held, monthly_held}
end
daily = redis.call('INCRBY', KEYS[1], ARGV[1])
monthly = redis.call('INCRBY', KEYS[2], ARGV[1])
daily_held = redis.call('INCRBY', KEYS[3], ARGV[1])
monthly_held = redis.call('INCRBY', KEYS[4], ARGV[1])
redis.call('EXPIRE', KEYS[1], ARGV[4])
redis.call('EXPIRE', KEYS[2], ARGV[5])
redis.call('EXPIRE', KEYS[3], ARGV[4])
redis.call('EXPIRE', KEYS[4], ARGV[5])
return {1, daily, monthly, daily_held, monthly_held}
"""

# Gives a settled hold's tokens back to the held keys of the day and month it
# was taken in, never below zero.
# KEYS: daily held, monthly held. ARGV: tokens.
UNHOLD_SCRIPT = """
for _, key in ipairs(KEYS) do
  local held = tonumber(redis.call('GET', key) or '0')
  if held > 0 then
    redis.call('SET', key, math.max(0, held - tonumber(ARGV[1])), 'KEEPTTL')
  end
end
return 1
"""


@dataclass(frozen=True)
class QuotaPeriod:
    """The day's and the month's counters a hold was added to."""

    daily_key: str
    monthly_key: str


@dataclass
class QuotaHold:
    """Tokens held against one scope for a call in flight: settled to what the call used, or released.

    It settles into the counters it was added to (`period`), not the ones
    the clock names at settle time: a call held before midnight and settled
    after it used to give its unused tokens back to the new day (MON-07).
    """

    enforcer: "QuotaEnforcer"
    scope: str
    tokens: int
    _done: bool = False
    period: QuotaPeriod | None = None  # None: today's counters when it settles
    # The keys that count this hold as in flight, fixed when it was taken, so
    # that a hold settled after midnight gives back the day it was taken in.
    held_keys: tuple[str, ...] = ()
    # Taken in this process's own counters while Redis could not be asked.
    local: bool = False

    async def settle(self, used_tokens: int) -> None:
        """Replace the held tokens with the ones used. Never raises: the reply is already paid for."""
        if self._done:
            return
        self._done = True
        if self.local and self.period is not None:
            self.enforcer.settle_locally(self.scope, self.period, self.tokens, used_tokens)
            return
        await self.enforcer.adjust(self.scope, used_tokens - self.tokens, period=self.period)
        if self.held_keys:
            await self.enforcer.unhold(self.held_keys, self.tokens)

    async def release(self) -> None:
        await self.settle(0)


def _held_key(counter_key: str) -> str:
    """The key counting how much of `counter_key` calls in flight hold. A counter key ends in a date, never this."""
    return f"{counter_key}:held"


def _fits_once_holds_settle(tokens: int, *, used: tuple[int, int], limits: tuple[int, int]) -> bool:
    """Would the call fit in every window if the calls in flight gave back all they hold?

    `used` excludes held tokens. A hold that settles keeps what its call used,
    so this can be wrong for a call that fits only if they used nothing; the
    short Retry-After then costs one more refusal, not hours of waiting.
    """
    return all(window_used + tokens <= limit for window_used, limit in zip(used, limits, strict=True))


class QuotaEnforcer:
    """Token quotas per scope: a tenant (shared by its keys), or one key ("<tenant_id>:key:<key_id>")."""

    def __init__(self, redis):
        self._redis = redis
        self._daily_limit = settings.quota_daily_token_limit
        self._monthly_limit = settings.quota_monthly_token_limit
        self._reserve = redis.register_script(RESERVE_SCRIPT)
        self._unhold = redis.register_script(UNHOLD_SCRIPT)
        self._local = LocalQuotaCounters()  # while Redis cannot be asked (app/ratelimit/outage.py)

    def _daily_key(self, tenant_id: str) -> str:
        today = datetime.now(timezone.utc).strftime("%Y%m%d")
        return f"{QUOTA_DAILY_KEY_PREFIX}:{tenant_id}:{today}"

    def _monthly_key(self, tenant_id: str) -> str:
        month = datetime.now(timezone.utc).strftime("%Y%m")
        return f"{QUOTA_MONTHLY_KEY_PREFIX}:{tenant_id}:{month}"

    def _period(self, tenant_id: str) -> QuotaPeriod:
        return QuotaPeriod(self._daily_key(tenant_id), self._monthly_key(tenant_id))

    def _seconds_until_midnight_utc(self) -> int:
        now = datetime.now(timezone.utc)
        tomorrow = now.replace(hour=0, minute=0, second=0, microsecond=0)
        if tomorrow <= now:
            from datetime import timedelta
            tomorrow = tomorrow + timedelta(days=1)
        return int((tomorrow - now).total_seconds())

    def _seconds_until_next_month_utc(self) -> int:
        now = datetime.now(timezone.utc)
        year, month = (now.year + 1, 1) if now.month == 12 else (now.year, now.month + 1)
        return int((datetime(year, month, 1, tzinfo=timezone.utc) - now).total_seconds())

    async def used(self, tenant_id: str) -> tuple[int, int]:
        """(today's, this month's) tokens counted for a scope. Raises when Redis does."""
        daily_raw, monthly_raw = await self._redis.mget([self._daily_key(tenant_id), self._monthly_key(tenant_id)])
        return int(daily_raw or 0), int(monthly_raw or 0)

    async def check(self, tenant_id: str, *, daily_limit: int | None = None,
                    monthly_limit: int | None = None) -> QuotaResult:
        """Read-only: may this scope start another call? Run BEFORE the provider is called.

        The limits come from the caller's plan (its key record or tenant
        policy); None means the gateway-wide setting. The hard stop lives
        here because a call that has already been billed must still be
        returned and logged; consume() never refuses.
        """
        daily_limit = self._daily_limit if daily_limit is None else daily_limit
        monthly_limit = self._monthly_limit if monthly_limit is None else monthly_limit
        try:
            daily_used, monthly_used = await self.used(tenant_id)
        except Exception as e:
            limit_checks_failed_open_total.labels(limit="quota").inc()
            logger.warning("Quota enforcer Redis error (fail-open): %s", e)
            return QuotaResult(allowed=True, daily_remaining=0, monthly_remaining=0, reset_at=0)
        daily_remaining = max(0, daily_limit - daily_used)
        monthly_remaining = max(0, monthly_limit - monthly_used)
        now = int(time.time())
        if monthly_remaining == 0:
            reset_at = now + self._seconds_until_next_month_utc()
        else:
            reset_at = now + self._seconds_until_midnight_utc()
        return QuotaResult(
            allowed=daily_remaining > 0 and monthly_remaining > 0,
            daily_remaining=daily_remaining,
            monthly_remaining=monthly_remaining,
            reset_at=reset_at,
        )

    async def reserve(self, tenant_id: str, tokens: int, *, daily_limit: int | None = None,
                      monthly_limit: int | None = None,
                      on_outage: OutageMode | None = None) -> tuple[QuotaResult, QuotaHold | None]:
        """Let a call in and hold its upper bound of `tokens`, in one step. Run BEFORE the provider is called.

        Returns the result and, when allowed, the hold to settle once the
        call's usage is known. check() then consume() left a gap between the
        two in which any number of concurrent calls saw the same room. While
        Redis cannot be asked, `on_outage` (None: the gateway-wide setting)
        decides: "local" holds in this process's counters, "closed" raises
        LimitsUnavailable.
        """
        daily_limit = self._daily_limit if daily_limit is None else daily_limit
        monthly_limit = self._monthly_limit if monthly_limit is None else monthly_limit
        tokens = max(0, tokens)
        period = self._period(tenant_id)
        held_keys = (_held_key(period.daily_key), _held_key(period.monthly_key))
        try:
            await self._sync_local(tenant_id)
            allowed, daily_used, monthly_used, daily_held, monthly_held = await self._reserve(
                keys=[period.daily_key, period.monthly_key, *held_keys],
                args=[tokens, daily_limit, monthly_limit, _DAILY_TTL_S, _MONTHLY_TTL_S])
        except Exception as e:
            return self._without_store(tenant_id, period, tokens, (daily_limit, monthly_limit),
                                       on_outage or settings.quota_on_store_outage, e)
        self._local.observe(period.daily_key, int(daily_used))
        self._local.observe(period.monthly_key, int(monthly_used))
        held = int(allowed) == 1
        before_daily = int(daily_used) - (tokens if held else 0)
        before_monthly = int(monthly_used) - (tokens if held else 0)
        result = self._result(daily_limit - before_daily, monthly_limit - before_monthly)
        if held:
            return result, QuotaHold(self, tenant_id, tokens, period=period, held_keys=held_keys)
        refusal = self._refusal(result, tokens, before_monthly, daily_limit, monthly_limit)
        refusal.held_by_calls_in_flight = not refusal.exceeds_limit and _fits_once_holds_settle(
            tokens, used=(before_daily - int(daily_held), before_monthly - int(monthly_held)),
            limits=(daily_limit, monthly_limit))
        return refusal, None

    def _without_store(self, tenant_id: str, period: QuotaPeriod, tokens: int, limits: tuple[int, int],
                       mode: OutageMode, error: Exception) -> tuple[QuotaResult, QuotaHold | None]:
        """Redis could not be asked: refuse, or hold in this process's counters, as the plan chose."""
        if mode == "closed":
            limit_checks_without_store_total.labels(limit="quota", outcome="refused").inc()
            logger.warning("Quota enforcer Redis error, refusing (the plan's choice): %s", error)
            raise LimitsUnavailable("token quota", retry_after_s(error)) from None
        limit_checks_without_store_total.labels(limit="quota", outcome="counted_locally").inc()
        logger.warning("Quota enforcer Redis error, counting in this process: %s", error)
        fit = self._local.reserve((period.daily_key, period.monthly_key), tokens, limits)
        daily_limit, monthly_limit = limits
        result = self._result(daily_limit - fit.used[0], monthly_limit - fit.used[1])
        if fit.allowed:
            return result, QuotaHold(self, tenant_id, tokens, period=period, local=True)
        return self._refusal(result, tokens, fit.used[1], daily_limit, monthly_limit), None

    def settle_locally(self, scope: str, period: QuotaPeriod, held: int, used: int) -> None:
        """A hold taken in this process's counters: count what it used there, and keep it for Redis."""
        self._local.settle(scope, (period.daily_key, period.monthly_key), held, used)

    async def _sync_local(self, scope: str) -> None:
        """Add to Redis what the scope's calls held in this process used while it could not be asked.

        Every counter it used is synced, the past day's (or month's) of an
        outage across midnight included. Raises when Redis does, keeping the
        use for the next try.
        """
        pending = self._local.take_unsynced(scope)
        if not pending:
            return
        try:
            pipe = self._redis.pipeline()
            for key, used in pending.items():
                pipe.incrby(key, used)
                pipe.expire(key, _DAILY_TTL_S if key.startswith(f"{QUOTA_DAILY_KEY_PREFIX}:") else _MONTHLY_TTL_S)
            await pipe.execute()
        except Exception:
            self._local.restore_unsynced(scope, pending)
            raise

    def _refusal(self, room: QuotaResult, tokens: int, monthly_used: int, daily_limit: int,
                 monthly_limit: int) -> QuotaResult:
        """Why a call that does not fit was refused, and when its window resets: the one short of room."""
        now = int(time.time())
        month_short = monthly_used + tokens > monthly_limit or monthly_used >= monthly_limit
        reset_at = now + (self._seconds_until_next_month_utc() if month_short else self._seconds_until_midnight_utc())
        return QuotaResult(allowed=False, daily_remaining=room.daily_remaining,
                           monthly_remaining=room.monthly_remaining, reset_at=reset_at,
                           exceeds_limit=tokens > daily_limit or tokens > monthly_limit)

    async def unhold(self, held_keys: tuple[str, ...], tokens: int) -> None:
        """A settled hold is no longer in flight: take its tokens off `held_keys`. Never raises."""
        try:
            await self._unhold(keys=list(held_keys), args=[tokens])
        except Exception as e:
            logger.warning("Quota unhold failed (a later refusal may wait less than it should): %s", e)

    async def adjust(self, tenant_id: str, delta: int, *, period: QuotaPeriod | None = None) -> None:
        """Add `delta` tokens (negative gives held tokens back) to `period`'s counters, by default today's.

        Never raises.
        """
        if delta == 0:
            return
        period = period or self._period(tenant_id)
        daily_key, monthly_key = period.daily_key, period.monthly_key
        try:
            pipe = self._redis.pipeline()
            pipe.incrby(daily_key, delta)
            pipe.incrby(monthly_key, delta)
            pipe.expire(daily_key, _DAILY_TTL_S)
            pipe.expire(monthly_key, _MONTHLY_TTL_S)
            await pipe.execute()
        except Exception as e:
            logger.warning("Quota adjust failed for tenant (usage still logged): %s", e)

    def _result(self, daily_remaining: int, monthly_remaining: int) -> QuotaResult:
        daily_remaining, monthly_remaining = max(0, daily_remaining), max(0, monthly_remaining)
        now = int(time.time())
        if monthly_remaining == 0:
            reset_at = now + self._seconds_until_next_month_utc()
        else:
            reset_at = now + self._seconds_until_midnight_utc()
        return QuotaResult(allowed=daily_remaining > 0 and monthly_remaining > 0, daily_remaining=daily_remaining,
                           monthly_remaining=monthly_remaining, reset_at=reset_at)

    async def consume(self, tenant_id: str, tokens: int) -> None:
        """Count tokens a call already used. Never raises and never rolls back: they were spent."""
        if tokens <= 0:
            return
        daily_key, monthly_key = self._daily_key(tenant_id), self._monthly_key(tenant_id)
        try:
            pipe = self._redis.pipeline()
            await pipe.incrby(daily_key, tokens)
            await pipe.incrby(monthly_key, tokens)
            await pipe.expire(daily_key, _DAILY_TTL_S)
            await pipe.expire(monthly_key, _MONTHLY_TTL_S)
            await pipe.execute()
        except Exception as e:
            logger.warning("Quota consume failed for tenant (usage still logged): %s", e)
