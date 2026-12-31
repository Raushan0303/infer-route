import asyncio
import logging
import math
import secrets
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import datetime, timezone

from app.budget.late_closes import LateCloses
from app.budget.ledger import CLOCK_LUA, CLOSED_LUA, EPOCH_LUA, EXPIRED_MEMORY_MS
from app.budget.shared_runs import SharedRuns, StillRunning, rebuilds_at_once
from app.core.config import settings
from app.core.constants import QUOTA_DAILY_KEY_PREFIX, QUOTA_MONTHLY_KEY_PREFIX
from app.core.redis_store import RedisUnavailable, retry_after_s
from app.observability.metrics import limit_checks_failed_open_total, limit_checks_without_store_total
from app.ratelimit.outage import IN_DOUBT, LimitsUnavailable, LocalQuotaCounters, Lru, OutageMode, OutageUse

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
    # Refused only for those and for tokens this process may count twice: ones it counted itself while Redis was
    # away, which another process may have had read into Redis's count since. It is settled within seconds.
    may_be_counted_twice: bool = False

    @property
    def retry_after_s(self) -> int:
        """Seconds to wait, for a Retry-After header (a delay, never a timestamp).

        Until the window resets, or (when the room may be back sooner) about
        the length of one call, whichever is sooner.
        """
        until_reset = max(1, self.reset_at - int(time.time()))
        soon = self.held_by_calls_in_flight or self.may_be_counted_twice
        return min(HELD_RETRY_AFTER_S, until_reset) if soon else until_reset

    @property
    def retry_at(self) -> int:
        """Unix time to ask again: Retry-After as a timestamp, for a client that reads the body.

        It equals reset_at unless the room may be back in seconds: reset_at
        still says when the window resets, hours away.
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

# How long one call waits for a counter's rebuild, its turn among the tenant's others included. The rebuild goes on
# without it.
_REBUILD_WAIT_S = 5.0

# The tokens usage_log has for a tenant (or one of its keys) since a time (app/main.py, app/budget/rebuild.py
# tokens_in_log). Every row this process has made is in usage_log before it answers: any answer says so.
# It raises TokenSumTooSlow when only this sum gave no answer in time, and anything else when the log cannot be
# asked at all.
TokenLog = Callable[[str, str | None, datetime], Awaitable[int]]


class TokenSumTooSlow(TimeoutError):
    """usage_log is there, but gave no sum of this tenant's (or key's) window in time."""


class NoConnectionFree(TokenSumTooSlow):
    """It was never asked: every connection was in use all that time. The next try may well be quick."""


class RowsNotWritten(Exception):
    """Usage rows of this process are not in usage_log yet, or cannot be read back: Redis cannot have its calls' use."""

    retry_after_s = _LOG_RETRY_S


# A call's usage row reaches the outbox just after its tokens are settled: what is handed in has waited this long.
_ROW_FOLLOWS_S = 1.0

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

# Which counters this Redis has whole, in the scope's epoch record: one field for each, there while it is whole.
#
# Its value, the counter's build, is new each time usage_log is read into the counter. It is also when the counter
# expires, for prune_epoch. Two readings of the same build have no read of the log between them: that is all a
# process needs to know to add an outage's tokens (HAND_IN_SCRIPT).
#
# forget: the counter may lack use, so the next reservation rebuilds it. `since` moves on, so that a window
# that began before now does not pass for one seen whole. It moves by 1 ms at least, so that whoever is reading
# usage_log for the counter now can tell (mark_of).
#
# forget_if_lost: every script starts with it for each counter it writes. A counter Redis lost starts again from
# the holds it still has for it, which are part of its count, and is no longer whole. It used to start from
# nothing, and once written again it passed for a whole one.
#
# mark_of: what changes whenever a counter is forgotten, is given usage_log's sum, or gets an outage's tokens.
# Whoever sets a counter from the log takes it before the log is read, and starts again if it changed.
WHOLE_LUA = HELD_LUA + """
local function note_whole(epoch, counter, ttl_s)
  local last = tonumber(redis.call('HGET', epoch, counter) or '0')
  redis.call('HSET', epoch, counter, string.format('%.0f', math.max(now_ms + tonumber(ttl_s) * 1000, last + 1)))
end

local function build_of(epoch, counter)
  return redis.call('HGET', epoch, counter) or '""" + IN_DOUBT + """'
end

local function mark_of(epoch, counter)
  return (redis.call('HGET', epoch, 'since') or '') .. '|' .. build_of(epoch, counter)
end

local function move_since(epoch)
  local since = tonumber(redis.call('HGET', epoch, 'since') or '')
  if since then  -- else the record is lost too, and starts from the next reservation
    redis.call('HSET', epoch, 'since', string.format('%.0f', math.max(now_ms, since + 1)))
  end
end

local function forget(epoch, counter)
  redis.call('HDEL', epoch, counter)
  move_since(epoch)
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
# Returns {allowed, daily_used, monthly_used, daily_build, monthly_build,
# daily_held, monthly_held}; when allowed, the counts include the tokens just
# held, and the last two are left out. They say how much of each counter calls
# in flight hold, so a refusal can tell whether waiting for them is enough
# (_refusal). {2, i, ...}: counters i (1: daily, 2: monthly) must be rebuilt
# first, and nothing is held. {3}: the caller stopped waiting for this answer
# and closed the hold; nobody reads it.
# A call is let in only when its upper bound fits under both limits, counting
# the tokens held by calls still in flight, and holds that bound at once: two
# concurrent calls cannot both see the same room, and no call can take a
# scope past its limit. (Checking only that the scope was under its limit let
# one call through with room for a token, to spend its whole bound past it.)
RESERVE_SCRIPT = CLOCK_LUA + EPOCH_LUA + CLOSED_LUA + WHOLE_LUA + """
local epoch, closed = KEYS[5], KEYS[6]
if is_closed(closed, ARGV[1]) then
  return {3}
end

for i = 1, 2 do
  forget_if_lost(epoch, KEYS[i], KEYS[2 + i], ARGV[5 + i])
end
local since = epoch_since(epoch)
local missing = {2}
for i = 1, 2 do
  local counter, ttl_s = KEYS[i], ARGV[5 + i]
  if redis.call('HEXISTS', epoch, counter) == 0 then
    if tonumber(ARGV[7 + i]) >= since then  -- the window began after `since`: seen whole
      redis.call('SET', counter, 0, 'NX', 'EX', ttl_s)
      note_whole(epoch, counter, ttl_s)
      prune_epoch(epoch)
    else
      missing[#missing + 1] = i
    end
  end
end
if #missing > 1 and ARGV[10] == '1' then
  return missing
end

local builds = {build_of(epoch, KEYS[1]), build_of(epoch, KEYS[2])}
local daily = tonumber(redis.call('GET', KEYS[1]) or '0')
local monthly = tonumber(redis.call('GET', KEYS[2]) or '0')
local tokens = tonumber(ARGV[2])
local daily_limit, monthly_limit = tonumber(ARGV[4]), tonumber(ARGV[5])
if daily >= daily_limit or monthly >= monthly_limit
    or daily + tokens > daily_limit or monthly + tokens > monthly_limit then
  local live = '(' .. now_ms
  return {0, daily, monthly, builds[1], builds[2], held_in(KEYS[3], live), held_in(KEYS[4], live)}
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
return {1, used[1], used[2], builds[1], builds[2]}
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

# Hands Redis what a scope's calls used in one process while Redis was away (OutageUse). usage_log has their rows.
#
# A counter still of the build the process last saw before those calls has had no sum of usage_log since, so none of
# the tokens is in it: they are added. Any other counter may have them, all, some or none, so it is forgotten, and
# has to be rebuilt from usage_log (_in_the_count). So is one whose first hand-in got no answer (IN_DOUBT).
#
# KEYS: epoch, then per counter: counter, its holds
# ARGV: per counter: tokens, build (ANY_BUILD: add them whatever it is), ttl_s
# Returns the counters (1, 2, ...) that were forgotten: the tokens are not added to them.
ANY_BUILD = "*"  # there is no usage_log to rebuild the counter from, or its sum takes too long
HAND_IN_SCRIPT = CLOCK_LUA + WHOLE_LUA + """
local epoch = KEYS[1]
local forgotten = {}
for i = 1, (#KEYS - 1) / 2 do
  local counter, holds = KEYS[2 * i], KEYS[2 * i + 1]
  local tokens, build, ttl_s = ARGV[3 * i - 2], ARGV[3 * i - 1], ARGV[3 * i]
  forget_if_lost(epoch, counter, holds, ttl_s)
  if build == '""" + ANY_BUILD + """' or (build ~= '""" + IN_DOUBT + """' and build == build_of(epoch, counter)) then
    redis.call('INCRBY', counter, tokens)
    redis.call('EXPIRE', counter, ttl_s)
  else
    forget(epoch, counter)
    forgotten[#forgotten + 1] = i
  end
end
move_since(epoch)  -- so that a `ledger reset` under way does not take the tokens for calls that settled meanwhile
return forgotten
"""

# What a counter has, before usage_log is read to set it.
# KEYS: counter, its holds, epoch
# Returns {counted (every hold in it), settled (none of them), mark (mark_of)}.
READ_SCRIPT = CLOCK_LUA + WHOLE_LUA + _SETTLED_LUA + """
return {tonumber(redis.call('GET', KEYS[1]) or '0'), settled_in(KEYS[1], KEYS[2]), mark_of(KEYS[3], KEYS[1])}
"""

# Raises a counter to what usage_log has for its window, plus what calls settled while it was read (their
# rows are still on their way there), plus the holds still out. It never lowers one, and records it as
# whole, of a new build. A call that settled meanwhile and whose row was read all the same is counted twice:
# that errs under the limit, by those few calls.
# One another process rebuilt first is raised to the log alone: what settled meanwhile is in it, but that
# process may not have had the rows this one's outbox held.
# KEYS: counter, its holds, epoch. ARGV: tokens in the log, ttl_s, then what READ_SCRIPT said before the log was
# read: settled, mark. Returns the count before, -1 for one that was whole already, or -2 for one that changed
# otherwise while the log was read: nothing is written, and the log must be read again.
REBUILD_SCRIPT = CLOCK_LUA + WHOLE_LUA + _SETTLED_LUA + """
local counter, holds, epoch, ttl_s = KEYS[1], KEYS[2], KEYS[3], ARGV[2]
local function raise_to(tokens)
  local before = tonumber(redis.call('GET', counter) or '0')
  redis.call('SET', counter, string.format('%.0f', math.max(before, tokens)), 'EX', ttl_s)
  note_whole(epoch, counter, ttl_s)
  return before
end

if redis.call('HEXISTS', epoch, counter) == 1 and redis.call('EXISTS', counter) == 1 then
  raise_to(tonumber(ARGV[1]))
  return -1
end
if mark_of(epoch, counter) ~= ARGV[4] then
  return -2
end
local settled_meanwhile = math.max(0, settled_in(counter, holds) - tonumber(ARGV[3]))
return raise_to(tonumber(ARGV[1]) + settled_meanwhile + held_in(holds, '-inf'))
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
    builds: tuple[str, str] = (IN_DOUBT, IN_DOUBT)  # of one of those: of its counters, when Redis last answered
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
    scope: str
    tenant_id: str
    key_id: str | None  # None: the tenant's own
    starts_ms: int

    @property
    def redis_keys(self) -> list[str]:
        """What READ_SCRIPT and REBUILD_SCRIPT take."""
        return [self.key, self.holds_key, self.epoch_key]


def quota_counters(tenant_id: str, key_id: str | None) -> list[QuotaCounter]:
    """Today's and this month's counters of a tenant, or of one of its keys."""
    scope = f"{tenant_id}{_KEY_SCOPE}{key_id}" if key_id else tenant_id
    return _counters_of(scope, _period_of(scope, datetime.now(timezone.utc)))


def _counters_of(scope: str, period: QuotaPeriod) -> list[QuotaCounter]:
    """The day's and the month's."""
    tenant_id, _, key_id = scope.partition(_KEY_SCOPE)
    return [QuotaCounter(key, holds, _epoch_key(scope), ttl_s, scope, tenant_id, key_id or None, starts_ms)
            for key, holds, ttl_s, starts_ms
            in zip(period.counters, period.holds, _TTLS_S, period.starts_ms, strict=True)]


def _fits(tokens: int, *, used: tuple[int, int], limits: tuple[int, int]) -> bool:
    """Would the call fit in every window with `used` in it: a count without what may be gone from it in seconds?

    The calls in flight may give back all they hold, or nothing: a hold that
    settles keeps what its call used. So this can be wrong for a call that
    fits only if they used nothing; the short Retry-After then costs one more
    refusal, not hours of waiting.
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
        self._read = redis.register_script(READ_SCRIPT)
        self._raise = redis.register_script(REBUILD_SCRIPT)
        self._hand_in = redis.register_script(HAND_IN_SCRIPT)
        self._rebuilds = SharedRuns(rebuilds_at_once(), self._complete_from_log)
        self._local = LocalQuotaCounters()  # while Redis cannot be asked (app/ratelimit/outage.py)
        # A hold's entry outlives its expiry by EXPIRED_MEMORY_MS: later than that, no close can find it.
        self.late_closes = LateCloses("quota hold", keep_s=(self._hold_ttl_ms + EXPIRED_MEMORY_MS) / 1000)
        # Never let go: until it is handed in, this process counts its calls' use on top of Redis's.
        self.outage_use = LateCloses("outage hand-in", keep_s=math.inf,
                                     let_go="missing from the token quotas until they are rebuilt from usage_log")
        self._handing_in = False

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
        counters = self._period(tenant_id).counters
        daily_raw, monthly_raw = await self._redis.mget(counters)
        daily_kept, monthly_kept = self._local.kept(tenant_id, counters)
        return int(daily_raw or 0) + daily_kept, int(monthly_raw or 0) + monthly_kept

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
        # Used here during an outage and not handed in yet: Redis does not have it, so there is that much less room.
        # It counts twice for this call when Redis has it after all: that errs under the limit (may_be_counted_twice).
        kept = daily_kept, monthly_kept = self._local.kept(tenant_id, period.counters)
        try:
            allowed, daily_used, monthly_used, daily_build, monthly_build, *held_in = await self._reserve_whole(
                tenant_id, period, member, tokens, (daily_limit - daily_kept, monthly_limit - monthly_kept))
        except Exception as e:
            return self._without_store(tenant_id, period, tokens, (daily_limit, monthly_limit),
                                       on_outage or settings.quota_on_store_outage, e)
        daily_used, monthly_used = int(daily_used) + daily_kept, int(monthly_used) + monthly_kept
        self._local.observe(period.daily_key, daily_used, daily_build)
        self._local.observe(period.monthly_key, monthly_used, monthly_build)
        held = int(allowed) == 1
        before_daily = daily_used - (tokens if held else 0)
        before_monthly = monthly_used - (tokens if held else 0)
        result = self._result(daily_limit - before_daily, monthly_limit - before_monthly)
        if held:
            return result, QuotaHold(self, tenant_id, tokens, period, member)
        daily_held, monthly_held = held_in
        refusal = self._refusal(result, tokens, before_monthly, daily_limit, monthly_limit)
        if not refusal.exceeds_limit:
            settled = before_daily - int(daily_held), before_monthly - int(monthly_held)
            twice = self._local.in_redis_too(tenant_id, period.counters, kept, builds=(daily_build, monthly_build))
            limits = daily_limit, monthly_limit
            refusal.held_by_calls_in_flight = _fits(tokens, used=settled, limits=limits)
            refusal.may_be_counted_twice = _fits(
                tokens, used=(settled[0] - twice[0], settled[1] - twice[1]), limits=limits)
        return refusal, None

    async def _reserve_whole(self, scope: str, period: QuotaPeriod, member: str, tokens: int,
                             limits: tuple[int, int]) -> list:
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
            counters = _counters_of(scope, period)
            for i in result[1:]:
                await self._rebuild_from_log(counters[int(i) - 1])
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

    async def _rebuild_from_log(self, counter: QuotaCounter) -> None:
        """Have the counter raised to what usage_log has for its window, with every call that waits for it, for
        _REBUILD_WAIT_S at most. Raises only when Redis does."""
        if not self._log_may_be_asked(counter.scope):
            return
        try:
            await self._summed(counter, within_s=_REBUILD_WAIT_S)
        except StillRunning as e:
            # Else each of the scope's calls would wait as long.
            self._ask_later(counter.scope, TokenSumTooSlow(str(e)))

    async def _summed(self, counter: QuotaCounter, *, within_s: float) -> set[str]:
        """What the run that completes the counter returned (_complete_from_log), with its tenant's other keys'."""
        return await self._rebuilds.run(counter.key, counter, tenant_id=counter.tenant_id,
                                        sum_of=(counter.key_id is None, counter.starts_ms, counter.ttl_s),
                                        within_s=within_s)

    async def _complete_from_log(self, counters: list[QuotaCounter]) -> set[str]:
        """Raise each counter to what usage_log has for its window. Raises only when Redis does.

        Returns the ones whose sum is too slow, and not for want of a connection: no later one may be quicker.
        """
        if self._token_log is None or self._clock() < self._log_asked_again_at:
            return set()  # another rebuild learned that usage_log is away, while this one waited for its turn
        # Just before the log is read, not earlier: what settles in between is added to the log's sum.
        read = await asyncio.gather(*(self._read(keys=counter.redis_keys, args=[]) for counter in counters))
        sums = await asyncio.gather(*(self._sum_in_log(self._token_log, counter) for counter in counters))
        await asyncio.gather(*(self._raise_to(counter, logged, settled_before, mark)
                               for counter, logged, (_, settled_before, mark) in zip(counters, sums, read, strict=True)
                               if isinstance(logged, int)))
        return {counter.key for counter, logged in zip(counters, sums, strict=True)
                if isinstance(logged, TokenSumTooSlow) and not isinstance(logged, NoConnectionFree)}

    async def _sum_in_log(self, token_log: TokenLog, counter: QuotaCounter) -> int | Exception:
        """What usage_log has for the counter's window, or why it did not say: it is then asked again later."""
        try:
            return await token_log(counter.tenant_id, counter.key_id,
                                   datetime.fromtimestamp(counter.starts_ms / 1000, timezone.utc))
        except Exception as e:
            self._ask_later(counter.scope, e)
            return e

    async def _raise_to(self, counter: QuotaCounter, logged: int, settled_before: int, mark: str) -> None:
        before = int(await self._raise(keys=counter.redis_keys, args=[logged, counter.ttl_s, settled_before, mark]))
        if 0 <= before < logged:
            logger.warning("Token quota %s had %d of the %d tokens usage_log has for its window: rebuilt from "
                           "usage_log (Redis did not have them all)", counter.key, before, logged)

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
            builds = (self._local.build(period.daily_key), self._local.build(period.monthly_key))
            return result, QuotaHold(self, tenant_id, tokens, period, builds=builds)
        return self._refusal(result, tokens, fit.used[1], daily_limit, monthly_limit), None

    def settle_locally(self, hold: QuotaHold, used: int) -> None:
        """A hold taken in this process's counters: count what it used there, and hand it to Redis once it answers."""
        self._local.settle(hold.scope, hold.period.counters, hold.tokens, used, builds=hold.builds)
        if used > 0 and not self._handing_in:
            self._handing_in = True
            self.outage_use.add(self._hand_in_outage_use)

    async def _hand_in_outage_use(self) -> None:
        """Give Redis what calls used here while it could not be asked, once usage_log has their rows.

        In that order, so the use is never in neither: a counter Redis loses
        later, or that another process rebuilds, gets it from usage_log.
        Until its counter has it, only this process counts it, as during the
        outage. Raises when Redis or usage_log cannot be asked: it is then run
        again.
        """
        while waiting := self._local.unsynced():
            await self._redis.ping()  # sent to a Redis that is away, every use would be IN_DOUBT
            await self._write_own_rows()
            for scope, uses in waiting:
                await self._hand_in_scope(scope, uses)
        self._handing_in = False

    async def _write_own_rows(self) -> None:
        """Return once usage_log has the row of every call that has settled here."""
        if self._token_log is None:
            return
        await asyncio.sleep(_ROW_FOLLOWS_S)
        try:
            await self._token_log("", None, datetime.now(timezone.utc))  # any answer says so (TokenLog): sum nothing
        except Exception as e:
            logger.warning("What calls used while Redis was away is not in the token quotas' counters yet: their "
                           "usage rows cannot be written. Tried again in %.0f s (%s: %s)", _LOG_RETRY_S,
                           type(e).__name__, e)
            raise RowsNotWritten from e
        self._log_asked_again_at = float("-inf")  # it answers again

    async def _hand_in_scope(self, scope: str, uses: dict[str, OutageUse]) -> None:
        """Every counter the scope used, the past day's (or month's) of an outage across midnight included."""
        self._local.sending(scope)
        builds = {counter: ANY_BUILD if self._token_log is None else use.build for counter, use in uses.items()}
        forgotten = await self._send(scope, uses, builds)
        current = {counter.key: counter for counter in _counters_of(scope, self._period(scope))}
        for key in sorted(uses, key=lambda key: key in forgotten):  # what was added first: a sum may fail
            # A past window's counter is done with once it is forgotten: no limit is checked against it any more.
            if key in forgotten and key in current and not await self._completed(current[key]):
                # A tenant this large may never be summed in time. Added to a counter that may have them, the
                # tokens can only refuse early; left out, they were lost until the window ended (SK-MONEY-18).
                await self._send(scope, {key: uses[key]}, {key: ANY_BUILD})
            self._local.synced(scope, {key: uses[key]})

    async def _completed(self, counter: QuotaCounter) -> bool:
        """Rebuild a counter that was just forgotten from usage_log, which has this process's rows by now.

        False: its sum takes too long. Raises when nothing says whether it ever will.
        """
        for _ in range(_RESERVE_ATTEMPTS):
            too_slow = await self._summed(counter, within_s=_LOG_RETRY_S)
            if await self._redis.hexists(counter.epoch_key, counter.key):
                return True  # by a sum that began after it was forgotten, here or in another process
            if counter.key in too_slow:
                return False
        raise RowsNotWritten

    async def _send(self, scope: str, uses: dict[str, OutageUse], builds: dict[str, str]) -> set[str]:
        """Run HAND_IN_SCRIPT; the counters it forgot, which do not have the use."""
        keys, args = [_epoch_key(scope)], []
        for counter, use in uses.items():
            daily = counter.startswith(f"{QUOTA_DAILY_KEY_PREFIX}:")
            keys += [counter, _holds_key(counter)]
            args += [use.tokens, builds[counter], _DAILY_TTL_S if daily else _MONTHLY_TTL_S]
        counters = list(uses)
        return {counters[int(i) - 1] for i in await self._hand_in(keys=keys, args=args)}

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
