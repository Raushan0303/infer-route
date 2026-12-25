"""The ledger's Redis must keep what it is given: keys mode refuses to start on one that may evict or forget.

At abdea11 the gateway started in keys mode on any Redis: one with
appendonly no loses every tenant's spend on a restart, and one that evicts
keys with an expiry (volatile-lru, a common managed default) drops an idle
capped tenant's month under memory pressure (OP-01).
"""
import logging

import pytest
from fastapi.testclient import TestClient
from redis.exceptions import ResponseError

from app.budget.startup import UnsafeLedgerRedis, check_ledger_redis, ledger_redis_problems
from app.core.config import settings
from tests.redis_server import real_redis


class ConfigRedis:
    """A Redis stand-in that answers CONFIG GET from `config`, or raises `error`."""

    def __init__(self, error: Exception | None = None, **config):
        self.config = {"appendonly": "yes", "maxmemory-policy": "noeviction"} | {
            name.replace("_", "-"): value for name, value in config.items()}
        self.error = error
        self.asked = 0

    async def config_get(self, name):
        self.asked += 1
        if self.error:
            raise self.error
        return {name: self.config[name]}


@pytest.mark.asyncio
async def test_a_redis_with_aof_and_no_eviction_is_safe():
    assert await ledger_redis_problems(ConfigRedis()) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("config, problem", [
    ({"appendonly": "no"}, "appendonly is 'no', not 'yes'"),
    ({"maxmemory_policy": "volatile-lru"}, "maxmemory-policy is 'volatile-lru', not 'noeviction'"),
    ({"maxmemory_policy": "allkeys-lru"}, "maxmemory-policy is 'allkeys-lru', not 'noeviction'"),
])
async def test_keys_mode_refuses_a_redis_that_may_lose_counters(config, problem):
    with pytest.raises(UnsafeLedgerRedis, match=problem):
        await check_ledger_redis(ConfigRedis(**config), auth_mode="keys", shares_main_redis=False,
                                 skip_config_check=False)


@pytest.mark.asyncio
async def test_a_redis_that_hides_config_is_refused_unless_its_operator_vouches_for_it(caplog):
    hidden = ConfigRedis(error=ResponseError("unknown command 'CONFIG'"))
    with pytest.raises(UnsafeLedgerRedis, match="refused CONFIG GET.*SKIP_CONFIG_CHECK"):
        await check_ledger_redis(hidden, auth_mode="keys", shares_main_redis=False, skip_config_check=False)
    hidden.asked = 0
    with caplog.at_level(logging.WARNING, logger="inferroute"):
        await check_ledger_redis(hidden, auth_mode="keys", shares_main_redis=False, skip_config_check=True)
    assert hidden.asked == 0 and "operator vouches" in caplog.text


@pytest.mark.asyncio
async def test_open_mode_warns_and_starts(caplog):
    with caplog.at_level(logging.WARNING, logger="inferroute"):
        await check_ledger_redis(ConfigRedis(appendonly="no"), auth_mode="open", shares_main_redis=True,
                                 skip_config_check=False)
    assert "appendonly is 'no'" in caplog.text and "starting anyway" in caplog.text
    assert "INFERROUTE_LEDGER_REDIS_URL is not set" in caplog.text


@pytest.mark.asyncio
async def test_the_check_reads_a_real_redis():
    client = await real_redis()  # skips unless INFERROUTE_TEST_REDIS_URL names a Redis that answers
    try:
        found = {name: (await client.config_get(name))[name] for name in ("appendonly", "maxmemory-policy")}
        problems = await ledger_redis_problems(client)
        assert ("appendonly is 'no', not 'yes'" in problems) == (found["appendonly"] != "yes")
        assert any("maxmemory-policy" in p for p in problems) == (found["maxmemory-policy"] != "noeviction")
    finally:
        await client.aclose()


def test_the_gateway_in_keys_mode_will_not_start_on_a_ledger_redis_it_cannot_check(monkeypatch):
    # tests/conftest.py points INFERROUTE_REDIS_URL at a closed port.
    monkeypatch.setattr(settings, "auth_mode", "keys")
    monkeypatch.setattr(settings, "tenant_id_secret", "a-test-secret-" + "x" * 40)
    monkeypatch.setattr(settings, "budget_enabled", True)
    from app.main import app
    with pytest.raises(UnsafeLedgerRedis, match="could not be asked"):
        with TestClient(app, base_url="http://127.0.0.1"):
            pass
