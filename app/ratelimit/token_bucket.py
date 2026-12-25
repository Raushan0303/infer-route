import time
import logging
from dataclasses import dataclass
from app.core.config import settings
from app.core.constants import RATE_LIMIT_KEY_PREFIX
from app.observability.metrics import limit_checks_failed_open_total

logger = logging.getLogger("inferroute")

# ARGV: capacity, refill per second, cost, now. Each bucket is sized by its
# caller, so one tenant's plan never resizes another's bucket. The keys expire
# once a bucket would be full again anyway: an idle tenant costs no memory.
LUA_SCRIPT = """
local key = KEYS[1]
local capacity = tonumber(ARGV[1])
local refill_rate = tonumber(ARGV[2])
local cost = tonumber(ARGV[3])
local now = tonumber(ARGV[4])

local tokens_key = key .. ":tokens"
local last_key = key .. ":last"

local tokens = tonumber(redis.call("GET", tokens_key)) or capacity
local last = tonumber(redis.call("GET", last_key)) or now

local elapsed = math.max(0, now - last)
tokens = math.min(capacity, tokens + elapsed * refill_rate)

local allowed = 0
local retry_after = 0
if tokens >= cost then
    tokens = tokens - cost
    allowed = 1
else
    retry_after = math.ceil((cost - tokens) / refill_rate)
end
local ttl = math.max(1, math.ceil(capacity / refill_rate) * 2)
redis.call("SET", tokens_key, tokens, "EX", ttl)
redis.call("SET", last_key, now, "EX", ttl)
return {allowed, math.floor(tokens), retry_after}
"""


@dataclass
class RateLimitResult:
    allowed: bool
    remaining: int
    retry_after: int
    # Redis could not be asked: the request is let through, and `remaining`
    # is not known (0 here would tell a client to back off for nothing).
    failed_open: bool = False


@dataclass(frozen=True)
class BucketSize:
    capacity: float
    refill_per_s: float

    @classmethod
    def per_minute(cls, requests_per_minute: int) -> "BucketSize":
        """A plan's "N requests per minute": a burst of N, refilled at N/60 per second."""
        return cls(capacity=requests_per_minute, refill_per_s=requests_per_minute / 60)


class TokenBucketRateLimiter:

    def __init__(self, redis):
        self._redis = redis
        self._capacity = settings.rate_limit_capacity
        self._refill_rate = settings.rate_limit_refill_rate
        self._cost = settings.rate_limit_cost_per_request
        # register_script runs the script by its hash and loads it again when
        # Redis answers NOSCRIPT. Redis forgets loaded scripts on a restart (a
        # promoted replica may never have had them): a hash loaded once and
        # kept made every check after that fail open, for every tenant, until
        # the gateway restarted (X-NOSCRIPT). Quotas and budgets already work so.
        self._bucket = redis.register_script(LUA_SCRIPT)

    async def check(self, tenant_id: str, cost: int = None, *, size: BucketSize | None = None) -> RateLimitResult:
        """Take `cost` from the bucket. `size` sizes it per tenant; None = the gateway-wide default."""
        capacity = size.capacity if size else self._capacity
        refill_rate = size.refill_per_s if size else self._refill_rate
        try:
            key = f"{RATE_LIMIT_KEY_PREFIX}:{tenant_id}"
            now = time.time()
            result = await self._bucket(keys=[key], args=[capacity, refill_rate, cost or self._cost, now])
            allowed = bool(result[0])
            remaining = int(result[1])
            retry_after = int(result[2])
            return RateLimitResult(allowed=allowed, remaining=remaining, retry_after=retry_after)
        except Exception as e:
            limit_checks_failed_open_total.labels(limit="rate").inc()
            logger.warning("Rate limiter Redis error (fail-open): %s", e)
            return RateLimitResult(allowed=True, remaining=0, retry_after=0, failed_open=True)
