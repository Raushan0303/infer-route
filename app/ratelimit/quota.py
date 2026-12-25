import time
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from app.core.config import settings
from app.core.constants import QUOTA_DAILY_KEY_PREFIX, QUOTA_MONTHLY_KEY_PREFIX
from app.observability.metrics import limit_checks_failed_open_total

logger = logging.getLogger("inferroute")


@dataclass
class QuotaResult:
    allowed: bool
    daily_remaining: int
    monthly_remaining: int
    reset_at: int  # unix time when the exhausted window resets

    @property
    def retry_after_s(self) -> int:
        """Seconds until reset, for a Retry-After header (a delay, never a timestamp)."""
        return max(1, self.reset_at - int(time.time()))


# Counters outlive their window by a margin, then expire: an idle tenant's
# old days and months cost no memory.
_DAILY_TTL_S = 2 * 86_400
_MONTHLY_TTL_S = 35 * 86_400

# A limit no counter reaches: for a scope that caps only one of its windows.
UNLIMITED = 2**62

# KEYS: daily counter, monthly counter
# ARGV: tokens to hold, daily limit, monthly limit, daily ttl_s, monthly ttl_s
# Returns {1, daily_used, monthly_used} with the tokens held, or {0, daily_used, monthly_used}.
# A call is let in while the scope is under its limits, counting the tokens
# held by calls still in flight, and holds its own upper bound at once: two
# concurrent calls cannot both see the same room.
RESERVE_SCRIPT = """
local daily = tonumber(redis.call('GET', KEYS[1]) or '0')
local monthly = tonumber(redis.call('GET', KEYS[2]) or '0')
if daily >= tonumber(ARGV[2]) or monthly >= tonumber(ARGV[3]) then
  return {0, daily, monthly}
end
daily = redis.call('INCRBY', KEYS[1], ARGV[1])
monthly = redis.call('INCRBY', KEYS[2], ARGV[1])
redis.call('EXPIRE', KEYS[1], ARGV[4])
redis.call('EXPIRE', KEYS[2], ARGV[5])
return {1, daily, monthly}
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

    async def settle(self, used_tokens: int) -> None:
        """Replace the held tokens with the ones used. Never raises: the reply is already paid for."""
        if self._done:
            return
        self._done = True
        await self.enforcer.adjust(self.scope, used_tokens - self.tokens, period=self.period)

    async def release(self) -> None:
        await self.settle(0)


class QuotaEnforcer:
    """Token quotas per scope: a tenant (shared by its keys), or one key ("<tenant_id>:key:<key_id>")."""

    def __init__(self, redis):
        self._redis = redis
        self._daily_limit = settings.quota_daily_token_limit
        self._monthly_limit = settings.quota_monthly_token_limit
        self._reserve = redis.register_script(RESERVE_SCRIPT)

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
                      monthly_limit: int | None = None) -> tuple[QuotaResult, QuotaHold | None]:
        """Let a call in and hold its upper bound of `tokens`, in one step. Run BEFORE the provider is called.

        Returns the result and, when allowed, the hold to settle once the
        call's usage is known. check() then consume() left a gap between the
        two in which any number of concurrent calls saw the same room. Fails
        open (allowed, nothing held) when Redis does, like check().
        """
        daily_limit = self._daily_limit if daily_limit is None else daily_limit
        monthly_limit = self._monthly_limit if monthly_limit is None else monthly_limit
        tokens = max(0, tokens)
        period = self._period(tenant_id)
        try:
            allowed, daily_used, monthly_used = await self._reserve(
                keys=[period.daily_key, period.monthly_key],
                args=[tokens, daily_limit, monthly_limit, _DAILY_TTL_S, _MONTHLY_TTL_S])
        except Exception as e:
            limit_checks_failed_open_total.labels(limit="quota").inc()
            logger.warning("Quota enforcer Redis error (fail-open): %s", e)
            return QuotaResult(allowed=True, daily_remaining=0, monthly_remaining=0, reset_at=0), None
        held = int(allowed) == 1
        before_daily = int(daily_used) - (tokens if held else 0)
        before_monthly = int(monthly_used) - (tokens if held else 0)
        result = self._result(daily_limit - before_daily, monthly_limit - before_monthly)
        return result, (QuotaHold(self, tenant_id, tokens, period=period) if held else None)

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

    async def check_and_consume(self, tenant_id: str, tokens: int) -> QuotaResult:
        try:
            daily_key = self._daily_key(tenant_id)
            monthly_key = self._monthly_key(tenant_id)

            pipe = self._redis.pipeline()
            await pipe.incrby(daily_key, tokens)
            await pipe.incrby(monthly_key, tokens)
            results = await pipe.execute()

            daily_used = int(results[0])
            monthly_used = int(results[1])

            daily_remaining = max(0, self._daily_limit - daily_used)
            monthly_remaining = max(0, self._monthly_limit - monthly_used)

            if daily_used > self._daily_limit or monthly_used > self._monthly_limit:
                pipe2 = self._redis.pipeline()
                await pipe2.incrby(daily_key, -tokens)
                await pipe2.incrby(monthly_key, -tokens)
                await pipe2.execute()

                return QuotaResult(
                    allowed=False,
                    daily_remaining=0,
                    monthly_remaining=max(0, self._monthly_limit - monthly_used + tokens),
                    reset_at=int(time.time()) + self._seconds_until_midnight_utc(),
                )

            return QuotaResult(
                allowed=True,
                daily_remaining=daily_remaining,
                monthly_remaining=monthly_remaining,
                reset_at=int(time.time()) + self._seconds_until_midnight_utc(),
            )
        except Exception as e:
            logger.warning("Quota enforcer Redis error (fail-open): %s", e)
            return QuotaResult(allowed=True, daily_remaining=0, monthly_remaining=0, reset_at=0)
