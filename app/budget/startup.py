"""The ledger's Redis must keep what it is given: checked once, at startup (OP-01).

Every ledger key carries an expiry, so a Redis that evicts keys with one
(volatile-lru, a common managed default, or any allkeys-* policy) drops an
idle capped tenant's month under memory pressure, and a Redis without its
append-only file loses every counter on a restart. usage_log rebuilds a lost
ledger (app/budget/ledger.py), but only up to what the log has: unknown
costs charged at their bound and rows still in the outbox are lost with it.

So in keys mode the gateway refuses to start unless the ledger Redis says
appendonly yes and maxmemory-policy noeviction. A managed Redis that refuses
CONFIG GET cannot say; its operator sets INFERROUTE_LEDGER_REDIS_SKIP_CONFIG_CHECK
to vouch for it. Open mode, which serves this machine only, warns instead.
"""
import asyncio
import logging

from redis.exceptions import ResponseError

from app.observability.log_words import told

logger = logging.getLogger("inferroute")

CONFIG_CHECK_TIMEOUT_S = 5.0
REQUIRED = {"appendonly": "yes", "maxmemory-policy": "noeviction"}


class UnsafeLedgerRedis(RuntimeError):
    """The ledger's Redis may lose what it holds, and keys mode refuses to start on it."""


async def ledger_redis_problems(client) -> list[str]:
    """What keeps the ledger's Redis from holding every counter it is given; empty when it is safe."""
    try:
        async with asyncio.timeout(CONFIG_CHECK_TIMEOUT_S):
            found = {name: (await client.config_get(name)).get(name) for name in REQUIRED}
    except ResponseError as e:  # a managed Redis that hides CONFIG
        return [f"it refused CONFIG GET ({told(e)}), so its persistence and eviction policy cannot be checked"]
    except Exception as e:  # the reason only: an error can carry the URL, and the URL a password
        return [f"it could not be asked ({type(e).__name__})"]
    return [f"{name} is {found[name]!r}, not {wanted!r}" for name, wanted in REQUIRED.items()
            if found[name] != wanted]


async def check_ledger_redis(client, *, auth_mode: str, shares_main_redis: bool, skip_config_check: bool) -> None:
    """Refuse to start (keys mode) or warn (open mode) when the ledger's Redis may lose counters."""
    if shares_main_redis:
        logger.warning("INFERROUTE_LEDGER_REDIS_URL is not set: the budget ledger, token quotas and rate limits "
                       "share INFERROUTE_REDIS_URL with the caches. Give them a Redis of their own, with "
                       "appendonly yes and maxmemory-policy noeviction.")
    if skip_config_check:
        logger.warning("The ledger Redis's persistence and eviction policy are not checked "
                       "(INFERROUTE_LEDGER_REDIS_SKIP_CONFIG_CHECK): its operator vouches for appendonly yes "
                       "and maxmemory-policy noeviction.")
        return
    problems = await ledger_redis_problems(client)
    if not problems:
        return
    message = (f"The ledger Redis may lose budget, quota and rate-limit counters: {'; '.join(problems)}. "
               "Set appendonly yes and maxmemory-policy noeviction on it (INFERROUTE_LEDGER_REDIS_URL, else "
               "INFERROUTE_REDIS_URL), or, for a managed Redis that hides CONFIG and is set so, "
               "INFERROUTE_LEDGER_REDIS_SKIP_CONFIG_CHECK=true.")
    if auth_mode == "keys":
        raise UnsafeLedgerRedis(message)
    logger.warning("%s (auth_mode open: starting anyway)", message)
