import asyncio
import logging
import secrets
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timezone

from app.budget.late_closes import LateCloses
from app.budget.ledger import CLOCK_LUA, CLOSED_LUA, EPOCH_LUA, EXPIRED_MEMORY_MS
from app.core.config import settings
from app.core.constants import QUOTA_DAILY_KEY_PREFIX, QUOTA_MONTHLY_KEY_PREFIX
from app.core.redis_store import RedisUnavailable, retry_after_s
from app.observability.metrics import limit_checks_failed_open_total, limit_checks_without_store_total
from app.ratelimit.outage import LimitsUnavailable, LocalQuotaCounters, Lru, OutageMode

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
_TTLS_S = (_DAILY_TTL_S, _MONTHLY_TTL_S)

# A key's scope is "<tenant_id>:key:<key_id>"; a tenant's, its tenant_id.
_KEY_SCOPE = ":key:"

# A reservation rebuilds what it finds missing, then tries again; the last try counts from what Redis has.
_RESERVE_ATTEMPTS = 3
# How long a process that could not read usage_log counts from what Redis has before it asks again: each
# try can take seconds, on a request's path.
_LOG_RETRY_S = 30.0

# The tokens usage_log has for a tenant (or one of its keys) since a time (app/budget/rebuild.py tokens_in_log).
# It raises TokenSumTooSlow when only this sum is too slow, and anything else when the log cannot be asked at all.
TokenLog = Callable[[str, str | None, datetime], Awaitable[int]]


class TokenSumTooSlow(TimeoutError):
    """usage_log answers, but it could not sum this tenant's (or key's) window in time."""


# An outage's use is said to have begun this much earlier than it did: its age is taken before the command goes
# out, and a rebuild may land while it is on its way. Too early costs one more read of usage_log; too late would
# count tokens twice.
_OUTAGE_AGE_SLACK_S = 5.0

# A limit no counter reaches: for a scope that caps only one of its windows.
UNLIMITED = 2**62

# held_in(holds, from): the tokens of the holds that expire after `from` ('-inf': of every hold).
HELD_LUA = """
local function held_in(holds, from)
  local total = 0
  for _, hold in ipairs(redis.call('ZRANGEBYSCORE', holds, from, '+inf')) do
    total = total + tonumber(string.match(hold, '|(%d+)$'))
  end
  return total
end
"""

# Which counters this Redis has whole, in the scope's epoch record. Needs now_ms (CLOCK_LUA).
#
# note_rebuilt: the counter is whole, and usage_log is where it came from. "<counter>|rebuilt" keeps when that
# was, as the expiry it gave the counter, so that prune_epoch drops both fields alike.
#
# forget: the counter may lack use, so the next reservation rebuilds it. `since` moves on, so that a window
# that began before now does not pass for one seen whole. It moves by 1 ms at least: a rebuild that asked
# usage_log before this moment sees that it did, and does not count (REBUILD_SCRIPT).
#
# forget_if_lost: every script starts with it for each counter it writes. A counter Redis lost starts again from
# the holds it still has for it, which are part of its count, and is no longer whole. It used to start from
# nothing, and once written again it passed for a whole one.
WHOLE_LUA = HELD_LUA + """
local function note_whole(epoch, counter, ttl_s)
  redis.call('HSET', epoch, counter, now_ms + tonumber(ttl_s) * 1000)
end

local function note_rebuilt(epoch, counter, ttl_s)
  note_whole(epoch, counter, ttl_s)
  redis.call('HSET', epoch, counter .. '|rebuilt', now_ms + tonumber(ttl_s) * 1000)
end

local function rebuilt_since(epoch, counter, ttl_s, at_ms)
  local until_ms = tonumber(redis.call('HGET', epoch, counter .. '|rebuilt') or '0')
  return until_ms - tonumber(ttl_s) * 1000 >= at_ms
end

local function forget(epoch, counter)
  local since = tonumber(redis.call('HGET', epoch, 'since') or '')
  if since then  -- else the record is lost too, and starts from the next reservation
    redis.call('HDEL', epoch, counter)
    redis.call('HSET', epoch, 'since', math.max(now_ms, since + 1))
  end
end

local function forget_if_lost(epoch, counter, holds, ttl_s)
  if redis.call('EXISTS', counter) == 1 then
    return
  end
  if redis.call('HEXISTS', epoch, counter) == 1 then
    forget(epoch, counter)
  end
  local held = held_in(holds, '-inf')
  if held > 0 then
    redis.call('SET', counter, string.format('%.0f', held), 'EX', ttl_s)
  end
end
"""

# settled_in: what calls have settled in a counter, apart from every hold in it.
_SETTLED_LUA = """
local function settled_in(counter, holds)
  return math.max(0, tonumber(redis.call('GET', counter) or '0') - held_in(holds, '-inf'))
end
"""

# Every hold is an entry in the `:holds` sorted set of the day's and of the
# month's counter it was added to: "<id>|<tokens>", scored by when it expires
# (Redis time). A counter counts used and held tokens together, since that is
# what a call must fit under, so an expired hold needs no charge of its own:
# its tokens stay counted, as a budget's expired hold stays spent (the call may
# have used them), and it only stops counting as in flight. The entry is kept
# for EXPIRED_MEMORY_MS more, so that a late settle still swaps the held tokens for
# the used ones, once. The holds used to be a bare sum beside the counter:
# one that was never settled (a crash, a lost reply) told every refused call
# "retry in 15 s" until the window ended (MONEY-N2).
#
# epoch: since when this Redis has the scope's use whole, and the counters it
# has had since, as the budget ledger's record says it for a tenant
# (EPOCH_LUA). A counter that may lack use is rebuilt from usage_log before a
# limit is checked against it (MONEY-N3).
#
# KEYS: daily counter, monthly counter, their holds (daily, monthly), epoch, closed
# ARGV: hold ("<id>|<tokens>"), tokens, hold ttl_ms, daily limit, monthly limit, daily ttl_s, monthly ttl_s,
#       when the day and the month began (ms), rebuild ('1': say which counters usage_log must complete first)
# Returns {allowed, daily_used, monthly_used, daily_held, monthly_held}; when
# allowed, the counts include the tokens just held, and the last two are left
# out. They say how much of each counter calls in flight hold, so a refusal can
# tell whether waiting for them is enough (_refusal). {2, since, i, settled, ...}:
# counters i (1: daily, 2: monthly) must be rebuilt first, and nothing is held;
# `since` is the epoch's, and `settled` what calls have settled in each so far
# (REBUILD_SCRIPT needs both). {3}: the caller stopped waiting for this answer
# and closed the hold; nobody reads it.
# A call is let in only when its upper bound fits under both limits, counting
# the tokens held by calls still in flight, and holds that bound at once: two
# concurrent calls cannot both see the same room, and no call can take a
# scope past its limit. (Checking only that the scope was under its limit let
# one call through with room for a token, to spend its whole bound past it.)
RESERVE_SCRIPT = CLOCK_LUA + EPOCH_LUA + CLOSED_LUA + WHOLE_LUA + _SETTLED_LUA + """
local epoch, closed = KEYS[5], KEYS[6]
if is_closed(closed, ARGV[1]) then
  return {3}
end

for i = 1, 2 do
  forget_if_lost(epoch, KEYS[i], KEYS[2 + i], ARGV[5 + i])
end
local since = epoch_since(epoch)
local missing = {2, since}
for i = 1, 2 do
  local counter, ttl_s = KEYS[i], ARGV[5 + i]
  if redis.call('HEXISTS', epoch, counter) == 0 then
    if tonumber(ARGV[7 + i]) >= since then  -- the window began after `since`: seen whole
      redis.call('SET', counter, 0, 'NX', 'EX', ttl_s)
      note_whole(epoch, counter, ttl_s)
      prune_epoch(epoch)
    else
      missing[#missing + 1] = i
      missing[#missing + 1] = settled_in(counter, KEYS[2 + i])
    end
  end
end
if #missing > 2 and ARGV[10] == '1' then
  return missing
end

local daily = tonumber(redis.call('GET', KEYS[1]) or '0')
local monthly = tonumber(redis.call('GET', KEYS[2]) or '0')
local tokens = tonumber(ARGV[2])
local daily_limit, monthly_limit = tonumber(ARGV[4]), tonumber(ARGV[5])
if daily >= daily_limit or monthly >= monthly_limit
    or daily + tokens > daily_limit or monthly + tokens > monthly_limit then
  local live = '(' .. now_ms
  return {0, daily, monthly, held_in(KEYS[3], live), held_in(KEYS[4], live)}
end
local used = {}
for i = 1, 2 do
  local holds, ttl_s = KEYS[2 + i], ARGV[5 + i]
  used[i] = redis.call('INCRBY', KEYS[i], ARGV[2])
  redis.call('EXPIRE', KEYS[i], ttl_s)
  redis.call('ZREMRANGEBYSCORE', holds, '-inf', now_ms - """ + str(EXPIRED_MEMORY_MS) + """)
  redis.call('ZADD', holds, now_ms + tonumber(ARGV[3]), ARGV[1])
  redis.call('EXPIRE', holds, ttl_s)
end
return {1, used[1], used[2]}
"""

# Replaces a hold's tokens with the ones its call used, in the day and month it was taken in.
# KEYS: daily counter, monthly counter, their holds (daily, monthly), epoch, closed
# ARGV: hold, held tokens, used tokens, again ('1': a retry of a reserve or settle that got no answer; it
#       acts only when the hold is still there), daily ttl_s, monthly ttl_s
# Returns 1 when it acted, else 0.
SETTLE_SCRIPT = CLOCK_LUA + CLOSED_LUA + WHOLE_LUA + """
local hold, epoch, closed = ARGV[1], KEYS[5], KEYS[6]
if is_closed(closed, hold) then
  return 0
end
if ARGV[4] == '1' then
  note_closed(closed, hold)
  if not redis.call('ZSCORE', KEYS[3], hold) and not redis.call('ZSCORE', KEYS[4], hold) then
    return 0
  end
end
for i = 1, 2 do
  local counter, holds, change = KEYS[i], KEYS[2 + i], tonumber(ARGV[3])
  forget_if_lost(epoch, counter, holds, ARGV[4 + i])  -- first: this hold is still among the ones it starts from
  if redis.call('ZREM', holds, hold) == 1 then
    change = change - tonumber(ARGV[2])
  end  -- else Redis lost the hold, and its tokens with it: there is nothing to give back
  if redis.call('INCRBY', counter, change) < 0 then
    redis.call('SET', counter, 0)
  end
  redis.call('EXPIRE', counter, ARGV[4 + i])
end
return 1
"""

# Adds what a scope used while Redis was away (OutageUse) to its counters, once: a reply can be lost, and
# the same use is then sent again. The ID is noted as closed holds' are, for a day after it was last sent.
#
# A counter rebuilt from usage_log since the use began is left as it is, and forgotten: the log may have had
# the rows of these calls, all, some or none, and adding their tokens counted them twice. This process then
# rebuilds it before its next hold, its own outbox's rows first. The use is told by its age, not its time: the
# gateway's clock may differ from Redis's.
# A counter that is not whole gets the tokens, for as long as usage_log cannot be read, and is forgotten too: a
# rebuild that is reading the log now must not take them for a call that settled meanwhile (REBUILD_SCRIPT).
#
# KEYS: epoch, closed, then per counter: counter, its holds
# ARGV: the use's id, how long ago it began (ms), then per counter: tokens, ttl_s
# Returns 1 when it was taken, else 0.
ADD_OUTAGE_USE_SCRIPT = CLOCK_LUA + CLOSED_LUA + WHOLE_LUA + """
local epoch, closed = KEYS[1], KEYS[2]
if is_closed(closed, ARGV[1]) then
  return 0
end
note_closed(closed, ARGV[1])
local began_ms = now_ms - tonumber(ARGV[2])
for i = 1, (#KEYS - 2) / 2 do
  local counter, holds, tokens, ttl_s = KEYS[1 + 2 * i], KEYS[2 + 2 * i], ARGV[1 + 2 * i], ARGV[2 + 2 * i]
  forget_if_lost(epoch, counter, holds, ttl_s)
  local maybe_in = rebuilt_since(epoch, counter, ttl_s, began_ms)
  if not maybe_in then
    redis.call('INCRBY', counter, tokens)
    redis.call('EXPIRE', counter, ttl_s)
  end
  if maybe_in or redis.call('HEXISTS', epoch, counter) == 0 then
    forget(epoch, counter)
  end
end
return 1
"""

# Raises a counter to what usage_log has for its window, plus what calls settled while it was read (their
# rows are still on their way there), plus the holds still out. It never lowers one, and records it as
# whole. A call that settled meanwhile and whose row was read all the same is counted twice: that errs under
# the limit, by those few calls.
# One another request rebuilt first is raised to the log alone: what settled meanwhile is in it, but that
# request's instance may not have had the rows this one's outbox held.
# KEYS: counter, its holds, epoch. ARGV: tokens in the log, ttl_s, settled before the log was read, the epoch's
# `since` then. Returns the count before, -1 for one that was whole already, or -2 for one that was forgotten
# again while the log was read: nothing is written, and the log must be read again.
REBUILD_SCRIPT = CLOCK_LUA + WHOLE_LUA + _SETTLED_LUA + """
local counter, holds, epoch, ttl_s = KEYS[1], KEYS[2], KEYS[3], ARGV[2]
local function raise_to(tokens)
  local before = tonumber(redis.call('GET', counter) or '0')
  redis.call('SET', counter, string.format('%.0f', math.max(before, tokens)), 'EX', ttl_s)
  return before
end

if redis.call('HEXISTS', epoch, counter) == 1 and redis.call('EXISTS', counter) == 1 then
  raise_to(tonumber(ARGV[1]))
  return -1
end
if tonumber(redis.call('HGET', epoch, 'since') or '') ~= tonumber(ARGV[4]) then
  return -2
end
local settled_meanwhile = math.max(0, settled_in(counter, holds) - tonumber(ARGV[3]))
local before = raise_to(tonumber(ARGV[1]) + settled_meanwhile + held_in(holds, '-inf'))
note_rebuilt(epoch, counter, ttl_s)
return before
"""


def _holds_key(counter: str) -> str:
    """The key listing the holds in `counter`. A counter key ends in a date, never this."""
    return f"{counter}:holds"


@dataclass(frozen=True)
class QuotaPeriod:
    """The day's and the month's counters a hold was added to."""

    daily_key: str
    monthly_key: str
    starts_ms: tuple[int, int]  # when the day and the month began

    @property
    def counters(self) -> tuple[str, str]:
        return self.daily_key, self.monthly_key

    @property
    def holds(self) -> tuple[str, str]:
        """The keys listing the holds in each counter."""
        return _holds_key(self.daily_key), _holds_key(self.monthly_key)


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
    period: QuotaPeriod
    member: str = ""  # its entry in Redis; "" for one taken in this process's own counters while Redis was away
    taken_at: float = 0.0  # of one of those: when, by the enforcer's clock
    _done: bool = False

    @property
    def local(self) -> bool:
        return not self.member

    async def settle(self, used_tokens: int) -> None:
        """Replace the held tokens with the ones used. Never raises: the reply is already paid for."""
        if self._done:
            return
        self._done = True
        if self.local:
            self.enforcer.settle_locally(self, used_tokens)
        else:
            await self.enforcer.settle(self, used_tokens)

    async def release(self) -> None:
        await self.settle(0)


def _epoch_key(scope: str) -> str:
    """Beside the scope's daily counters, so whatever clears those clears this record of them too."""
    return f"{QUOTA_DAILY_KEY_PREFIX}:{scope}:epoch"


def _closed_key(scope: str) -> str:
    """The scope's holds whose books a retry closed (CLOSED_LUA)."""
    return f"{QUOTA_DAILY_KEY_PREFIX}:{scope}:closed"


def _period_of(scope: str, now: datetime) -> QuotaPeriod:
    """The counters of `now`'s UTC day and month, and when each began."""
    midnight = datetime(now.year, now.month, now.day, tzinfo=timezone.utc)
    return QuotaPeriod(f"{QUOTA_DAILY_KEY_PREFIX}:{scope}:{now:%Y%m%d}", f"{QUOTA_MONTHLY_KEY_PREFIX}:{scope}:{now:%Y%m}",
                       (int(midnight.timestamp()) * 1000, int(midnight.replace(day=1).timestamp()) * 1000))


@dataclass(frozen=True)
class QuotaCounter:
    """One of a scope's two counters in Redis, and the part of usage_log it counts."""

    key: str
    holds_key: str
    epoch_key: str
    ttl_s: int
    tenant_id: str
    key_id: str | None  # None: the tenant's own
    starts_ms: int


def quota_counters(tenant_id: str, key_id: str | None) -> list[QuotaCounter]:
    """Today's and this month's counters of a tenant, or of one of its keys."""
    scope = f"{tenant_id}{_KEY_SCOPE}{key_id}" if key_id else tenant_id
    period = _period_of(scope, datetime.now(timezone.utc))
    return [QuotaCounter(key, holds, _epoch_key(scope), ttl_s, tenant_id, key_id, starts_ms)
            for key, holds, ttl_s, starts_ms
            in zip(period.counters, period.holds, _TTLS_S, period.starts_ms, strict=True)]


def _fits_once_holds_settle(tokens: int, *, used: tuple[int, int], limits: tuple[int, int]) -> bool:
    """Would the call fit in every window if the calls in flight gave back all they hold?

    `used` excludes held tokens. A hold that settles keeps what its call used,
    so this can be wrong for a call that fits only if they used nothing; the
    short Retry-After then costs one more refusal, not hours of waiting.
    """
    return all(window_used + tokens <= limit for window_used, limit in zip(used, limits, strict=True))


class QuotaEnforcer:
    """Token quotas per scope: a tenant (shared by its keys), or one key ("<tenant_id>:key:<key_id>")."""

    def __init__(self, redis, *, token_log: TokenLog | None = None, clock: Callable[[], float] = time.monotonic):
        """`token_log` None: nothing to rebuild from, so a counter Redis lost starts from what Redis has."""
        self._redis = redis
        self._daily_limit = settings.quota_daily_token_limit
        self._monthly_limit = settings.quota_monthly_token_limit
        self._hold_ttl_ms = settings.budget_reservation_ttl_s * 1000
        self._token_log = token_log
        self._clock = clock
        self._log_asked_again_at = float("-inf")  # when usage_log, which could not be asked, is asked again
        self._slow_sums: Lru = Lru()  # scope -> when its sum, which took too long, is tried again
        self._reserve = redis.register_script(RESERVE_SCRIPT)
        self._settle = redis.register_script(SETTLE_SCRIPT)
        self._rebuild = redis.register_script(REBUILD_SCRIPT)
        self._add_outage_use = redis.register_script(ADD_OUTAGE_USE_SCRIPT)
        self._local = LocalQuotaCounters()  # while Redis cannot be asked (app/ratelimit/outage.py)
        # A hold's entry outlives its expiry by EXPIRED_MEMORY_MS: later than that, no close can find it.
        self.late_closes = LateCloses("quota hold", keep_s=(self._hold_ttl_ms + EXPIRED_MEMORY_MS) / 1000)

    def _daily_key(self, scope: str) -> str:
        return self._period(scope).daily_key

    def _monthly_key(self, scope: str) -> str:
        return self._period(scope).monthly_key

    def _period(self, scope: str) -> QuotaPeriod:
        return _period_of(scope, datetime.now(timezone.utc))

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
        member = f"{secrets.token_hex(8)}|{tokens}"
        try:
            await self._sync_local(tenant_id)
            allowed, daily_used, monthly_used, *held_in = await self._reserve_whole(
                tenant_id, period, member, tokens, (daily_limit, monthly_limit))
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
            return result, QuotaHold(self, tenant_id, tokens, period, member)
        daily_held, monthly_held = held_in
        refusal = self._refusal(result, tokens, before_monthly, daily_limit, monthly_limit)
        refusal.held_by_calls_in_flight = not refusal.exceeds_limit and _fits_once_holds_settle(
            tokens, used=(before_daily - int(daily_held), before_monthly - int(monthly_held)),
            limits=(daily_limit, monthly_limit))
        return refusal, None

    async def _reserve_whole(self, scope: str, period: QuotaPeriod, member: str, tokens: int,
                             limits: tuple[int, int]) -> list[int]:
        """RESERVE_SCRIPT's answer, once the counters Redis may have lost use from are rebuilt from usage_log.

        Usage_log that cannot be read refuses nobody: the scope is counted
        from what Redis has, as a tenant new to this Redis is served while
        Postgres is away, and usage_log is asked again _LOG_RETRY_S later.
        """
        for attempt in range(_RESERVE_ATTEMPTS):
            last_try = attempt == _RESERVE_ATTEMPTS - 1
            args = [member, tokens, self._hold_ttl_ms, *limits, *_TTLS_S, *period.starts_ms,
                    1 if self._log_may_be_asked(scope) and not last_try else 0]
            try:
                result = await self._reserve(keys=self._keys(scope, period), args=args)
            except (Exception, asyncio.CancelledError) as e:
                # No answer (or nobody left to hear it): Redis may hold the tokens for a call that never goes out.
                if not isinstance(e, RedisUnavailable):  # the breaker kept that one back: it never went out
                    self._settle_late(QuotaHold(self, scope, tokens, period, member), 0)
                raise
            if int(result[0]) != 2:
                break
            for i, settled in zip(result[2::2], result[3::2], strict=True):
                await self._complete_from_log(scope, period, int(i) - 1, settled_before=int(settled),
                                              since=int(result[1]))
        return result

    def _log_may_be_asked(self, scope: str) -> bool:
        again_at = max(self._log_asked_again_at, self._slow_sums.get(scope, float("-inf")))
        return self._token_log is not None and self._clock() >= again_at

    def _ask_later(self, scope: str, error: Exception) -> None:
        """Usage_log gave no sum for `scope`: when to ask again, for this scope alone or for every one.

        A log that cannot be asked is away for every scope, and each would
        wait seconds to learn it. One tenant's sum that takes too long says
        nothing about the others: with one wait for all, such a tenant kept
        every lost counter from being rebuilt, 30 s at a time.
        """
        again_at = self._clock() + _LOG_RETRY_S
        if isinstance(error, TokenSumTooSlow):
            self._slow_sums.touch(scope, again_at)
            which = f"the token quotas of {scope}"
        else:
            self._log_asked_again_at = again_at
            which = "token quotas"
        logger.warning("usage_log could not be read to rebuild %s Redis may have lost: they are counted from what "
                       "Redis has, and it is asked again in %.0f s (%s: %s)", which, _LOG_RETRY_S,
                       type(error).__name__, error)

    async def _complete_from_log(self, scope: str, period: QuotaPeriod, i: int, *, settled_before: int,
                                 since: int) -> None:
        """Raise the `i`th of the period's counters to what usage_log has for its window. Raises only when Redis does.

        `settled_before` and `since`: what calls had settled in the counter
        when it was found lacking, and the epoch's `since` then.
        """
        if self._token_log is None or not self._log_may_be_asked(scope):
            return
        tenant_id, _, key_id = scope.partition(_KEY_SCOPE)
        try:
            logged = await self._token_log(tenant_id, key_id or None,
                                           datetime.fromtimestamp(period.starts_ms[i] / 1000, timezone.utc))
        except Exception as e:
            self._ask_later(scope, e)
            return
        counter = period.counters[i]
        before = int(await self._rebuild(keys=[counter, period.holds[i], _epoch_key(scope)],
                                         args=[logged, _TTLS_S[i], settled_before, since]))
        if 0 <= before < logged:
            logger.warning("Token quota %s had %d of the %d tokens usage_log has for its window: rebuilt from "
                           "usage_log (Redis lost it)", counter, before, logged)

    def _keys(self, scope: str, period: QuotaPeriod) -> list[str]:
        return [*period.counters, *period.holds, _epoch_key(scope), _closed_key(scope)]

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
            return result, QuotaHold(self, tenant_id, tokens, period, taken_at=self._clock())
        return self._refusal(result, tokens, fit.used[1], daily_limit, monthly_limit), None

    def settle_locally(self, hold: QuotaHold, used: int) -> None:
        """A hold taken in this process's counters: count what it used there, and keep it for Redis."""
        self._local.settle(hold.scope, hold.period.counters, hold.tokens, used, taken_at=hold.taken_at)

    async def _sync_local(self, scope: str) -> None:
        """Add to Redis what the scope's calls held in this process used while it could not be asked.

        Every counter it used is synced, the past day's (or month's) of an
        outage across midnight included. Raises when Redis does; the use is
        then sent again, as it was, by the next reservation.
        """
        while (use := self._local.next_unsynced(scope)) is not None:
            keys = [_epoch_key(scope), _closed_key(scope)]
            args: list = [use.id, int((self._clock() - use.began_at + _OUTAGE_AGE_SLACK_S) * 1000)]
            for counter, tokens in use.tokens.items():
                daily = counter.startswith(f"{QUOTA_DAILY_KEY_PREFIX}:")
                keys += [counter, _holds_key(counter)]
                args += [tokens, _DAILY_TTL_S if daily else _MONTHLY_TTL_S]
            await self._add_outage_use(keys=keys, args=args)
            self._local.synced(scope, use)

    def _refusal(self, room: QuotaResult, tokens: int, monthly_used: int, daily_limit: int,
                 monthly_limit: int) -> QuotaResult:
        """Why a call that does not fit was refused, and when its window resets: the one short of room."""
        now = int(time.time())
        month_short = monthly_used + tokens > monthly_limit or monthly_used >= monthly_limit
        reset_at = now + (self._seconds_until_next_month_utc() if month_short else self._seconds_until_midnight_utc())
        return QuotaResult(allowed=False, daily_remaining=room.daily_remaining,
                           monthly_remaining=room.monthly_remaining, reset_at=reset_at,
                           exceeds_limit=tokens > daily_limit or tokens > monthly_limit)

    async def settle(self, hold: QuotaHold, used_tokens: int) -> None:
        """Replace `hold`'s tokens with the used ones; in the background when Redis does not answer. Never raises."""
        try:
            await self._settle_once(hold, used_tokens, again=False)
        except asyncio.CancelledError:
            self._settle_late(hold, used_tokens)
            raise
        except Exception as e:
            self._settle_late(hold, used_tokens)
            logger.warning("Quota settle failed, run again once Redis answers (usage still logged): %s", e)

    def _settle_late(self, hold: QuotaHold, used_tokens: int) -> None:
        """Settle `hold` once Redis answers, in the background, if it is still there then."""
        self.late_closes.add(lambda: self._settle_once(hold, used_tokens, again=True))

    async def _settle_once(self, hold: QuotaHold, used_tokens: int, *, again: bool) -> None:
        await self._settle(keys=self._keys(hold.scope, hold.period),
                           args=[hold.member, hold.tokens, used_tokens, 1 if again else 0, *_TTLS_S])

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
