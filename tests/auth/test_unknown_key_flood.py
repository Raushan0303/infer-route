"""Floods of made-up ir_ keys are throttled per address, and never push real keys out of the cache (SEC-G10).

At 720cead 2,000 made-up keys from one address were 2,000 store lookups and
2,000 401s, never a 429, and a real key looked up before the flood had to be
looked up again after it: the flood had pushed it out of the lookup cache.

Then (skeptic probes, before this file's last tests): 500 made-up keys sent
at once with a limit of 5 were 500 store lookups, because the limit was
checked before the awaited lookup and counted after it (SK18-3). And one
tenant's stale key, retried from the backend address every workspace shares,
locked the other tenants' keys out with 429s after any plan change or a
restart: every retry counted, and the exemption lived in the lookup cache
that forget() and a restart empty (SK18-2).
"""
import asyncio

import pytest

from app.auth.authenticator import Authenticator, FailedAuthThrottle
from app.auth.keys import new_api_key
from app.auth.registry import KeyRegistry
from app.auth.setup import build_authenticator
from app.auth.store import JsonFileKeyStore, KeyStoreError
from app.core.config import Settings
from app.gateway.errors import GatewayError

FLOODER, NEIGHBOUR, ELSEWHERE = "203.0.113.7", "203.0.113.7", "198.51.100.1"


class CountingRegistry(KeyRegistry):
    def __init__(self, store):
        super().__init__(store)
        self.lookups = 0

    async def lookup(self, key_hash):
        self.lookups += 1
        return await super().lookup(key_hash)


@pytest.fixture
def clock():
    class Clock:
        now = 1_000.0

        def __call__(self):
            return self.now
    return Clock()


@pytest.fixture
def registry(tmp_path):
    return CountingRegistry(JsonFileKeyStore(tmp_path / "keys.json"))


def authenticator(registry, clock, *, limit=5, max_cached=10_000):
    return Authenticator(mode="keys", registry=registry, clock=clock, max_cached=max_cached,
                         unknown_key_throttle=FailedAuthThrottle(limit=limit, window_s=60, clock=clock))


async def status(auth, key, address):
    try:
        await auth.authenticate(f"Bearer {key}", address=address)
        return 200
    except GatewayError as e:
        return e.status, e.code, e.headers.get("Retry-After")


@pytest.mark.asyncio
async def test_an_address_past_its_unknown_key_limit_gets_a_429_without_a_store_lookup(registry, clock):
    auth = authenticator(registry, clock)
    for _ in range(5):
        assert (await status(auth, new_api_key(), FLOODER))[0] == 401
    assert registry.lookups == 5
    assert await status(auth, new_api_key(), FLOODER) == (429, "too_many_unknown_keys", "60")
    assert registry.lookups == 5  # the store was not asked
    assert (await status(auth, new_api_key(), ELSEWHERE))[0] == 401  # another address is not held back
    clock.now += 61
    assert (await status(auth, new_api_key(), FLOODER))[0] == 401  # the window ended


@pytest.mark.asyncio
async def test_a_real_key_this_instance_has_seen_keeps_working_from_the_flooding_address(registry, clock):
    auth = authenticator(registry, clock)
    real, _ = await registry.issue("acme", "prod")
    assert await status(auth, real, NEIGHBOUR) == 200
    for _ in range(6):
        await status(auth, new_api_key(), FLOODER)
    clock.now += 31  # past the lookup cache's TTL: the key is looked up again, not refused
    assert await status(auth, real, NEIGHBOUR) == 200


@pytest.mark.asyncio
async def test_unknown_keys_never_push_a_real_key_out_of_the_lookup_cache(registry, clock):
    auth = authenticator(registry, clock, limit=1_000_000, max_cached=10)
    real, _ = await registry.issue("acme", "prod")
    await status(auth, real, ELSEWHERE)
    for _ in range(2_000):
        await status(auth, new_api_key(), FLOODER)
    before = registry.lookups
    assert await status(auth, real, ELSEWHERE) == 200
    assert registry.lookups == before  # served from the cache


def test_the_gateway_builds_its_unknown_key_throttle_from_the_setting(tmp_path):
    defaults = Settings(_env_file=None)
    assert defaults.unknown_key_limit == 300
    auth = build_authenticator(defaults.model_copy(update={"key_store_path": str(tmp_path / "keys.json"),
                                                           "unknown_key_limit": 7}))
    assert auth._unknown_keys._limit == 7 and auth._unknown_keys._window_s == defaults.auth_failure_window_s


class GatedRegistry(CountingRegistry):
    """Every lookup waits at the gate, as concurrent Postgres round trips do."""

    def __init__(self, store):
        super().__init__(store)
        self.gate = asyncio.Event()

    async def lookup(self, key_hash):
        await self.gate.wait()
        return await super().lookup(key_hash)


@pytest.mark.asyncio
async def test_made_up_keys_sent_at_once_cost_at_most_the_limit_in_store_lookups(tmp_path, clock):
    registry = GatedRegistry(JsonFileKeyStore(tmp_path / "keys.json"))
    auth = authenticator(registry, clock)
    calls = [asyncio.create_task(status(auth, new_api_key(), FLOODER)) for _ in range(50)]
    for _ in range(3):
        await asyncio.sleep(0)  # every call reaches its lookup, or its refusal
    registry.gate.set()
    statuses = [result[0] for result in await asyncio.gather(*calls)]
    assert (statuses.count(401), statuses.count(429)) == (5, 45)
    assert registry.lookups == 5


@pytest.mark.asyncio
async def test_a_stale_key_retried_costs_its_address_one_lookup_per_ttl_not_one_per_try(registry, clock):
    auth = authenticator(registry, clock)
    stale = new_api_key()
    assert [(await status(auth, stale, FLOODER))[0] for _ in range(20)] == [401] * 20
    assert registry.lookups == 1
    assert (await status(auth, new_api_key(), FLOODER))[0] == 401  # the address has 4 lookups left


@pytest.mark.asyncio
async def test_a_plan_change_does_not_leave_other_tenants_keys_behind_a_neighbours_unknown_keys(registry, clock):
    auth = authenticator(registry, clock)
    tenant_a, _ = await registry.issue("ws-a", "agent")
    assert await status(auth, tenant_a, FLOODER) == 200
    for _ in range(5):
        await status(auth, new_api_key(), FLOODER)
    assert (await status(auth, new_api_key(), FLOODER))[0] == 429
    auth.forget()  # what PUT /v1/admin/tenants/{any tenant} does
    assert await status(auth, tenant_a, FLOODER) == 200


@pytest.mark.asyncio
async def test_a_real_key_gives_back_the_lookup_it_reserved(registry, clock):
    auth = authenticator(registry, clock, limit=2)
    real_keys = [(await registry.issue(f"ws-{n}", "agent"))[0] for n in range(6)]
    assert [await status(auth, key, FLOODER) for key in real_keys] == [200] * 6  # a restart's first calls
    assert (await status(auth, new_api_key(), FLOODER))[0] == 401  # the address's 2 lookups are still its own


@pytest.mark.asyncio
async def test_a_lookup_the_store_failed_still_counts(registry, clock):
    async def unavailable(key_hash):
        registry.lookups += 1
        raise KeyStoreError("the database is down")

    registry.lookup = unavailable
    auth = authenticator(registry, clock, limit=3)
    assert [(await status(auth, new_api_key(), FLOODER))[0] for _ in range(4)] == [503, 503, 503, 429]
    assert registry.lookups == 3


def test_give_back_undoes_one_failure_in_the_current_window_only(clock):
    throttle = FailedAuthThrottle(limit=1, window_s=60, clock=clock)
    throttle.give_back(FLOODER)  # nothing to give back: no window, no error
    throttle.failed(FLOODER)
    assert throttle.retry_after(FLOODER) == 60
    throttle.give_back(FLOODER)
    throttle.give_back(FLOODER)  # never below zero
    assert throttle.retry_after(FLOODER) is None
    throttle.failed(FLOODER)
    assert throttle.retry_after(FLOODER) == 60
    clock.now += 61
    throttle.give_back(FLOODER)  # a window that ended is not touched
    throttle.failed(FLOODER)
    assert throttle.retry_after(FLOODER) == 60


@pytest.mark.asyncio
async def test_a_burst_of_one_real_key_after_a_restart_is_one_lookup_and_never_a_429(tmp_path, clock):
    # N18-R1-1: each concurrent call of one uncached key reserved a lookup of
    # its own, so after a restart 12 calls of one real key at once with a
    # limit of 5 were five 200s and seven 429s, and five store lookups.
    registry = GatedRegistry(JsonFileKeyStore(tmp_path / "keys.json"))
    auth = authenticator(registry, clock)
    real, _ = await registry.issue("ws-a", "agent")
    calls = [asyncio.create_task(status(auth, real, FLOODER)) for _ in range(12)]
    for _ in range(3):
        await asyncio.sleep(0)
    registry.gate.set()
    assert await asyncio.gather(*calls) == [200] * 12
    assert registry.lookups == 1
    assert (await status(auth, new_api_key(), FLOODER))[0] == 401  # the reservation was given back


@pytest.mark.asyncio
async def test_a_caller_that_goes_away_does_not_cancel_the_lookup_others_share(tmp_path, clock):
    registry = GatedRegistry(JsonFileKeyStore(tmp_path / "keys.json"))
    auth = authenticator(registry, clock)
    real, _ = await registry.issue("ws-a", "agent")
    first = asyncio.create_task(status(auth, real, FLOODER))
    await asyncio.sleep(0)
    second = asyncio.create_task(status(auth, real, FLOODER))
    await asyncio.sleep(0)
    first.cancel()  # the client that started the lookup disconnected
    registry.gate.set()
    assert await second == 200
    assert registry.lookups == 1


class ReadThenWaitRegistry(CountingRegistry):
    """Reads the record, then waits at the gate: a lookup whose answer is already old when it returns."""

    def __init__(self, store):
        super().__init__(store)
        self.gate = asyncio.Event()

    async def lookup(self, key_hash):
        record = await super().lookup(key_hash)
        await self.gate.wait()
        return record


@pytest.mark.asyncio
async def test_a_call_after_forget_starts_its_own_lookup(tmp_path, clock):
    # Coalescing must not undo forget(): a plan change or revocation applies to
    # every call that arrives after it, not only to calls after the older lookup ends.
    registry = ReadThenWaitRegistry(JsonFileKeyStore(tmp_path / "keys.json"))
    auth = authenticator(registry, clock)
    real, record = await registry.issue("ws-a", "agent")
    before = asyncio.create_task(status(auth, real, FLOODER))
    await asyncio.sleep(0)
    await registry.revoke(record.key_id)
    auth.forget(record.key_hash)
    after = asyncio.create_task(status(auth, real, FLOODER))
    await asyncio.sleep(0)
    registry.gate.set()
    assert await before == 200  # it read the key before the revocation
    assert (await after)[:2] == (401, "invalid_api_key")
    assert registry.lookups == 2


@pytest.mark.asyncio
async def test_a_lookup_under_way_when_forget_runs_is_not_cached(tmp_path, clock):
    registry = ReadThenWaitRegistry(JsonFileKeyStore(tmp_path / "keys.json"))
    auth = authenticator(registry, clock)
    real, record = await registry.issue("ws-a", "agent")
    before = asyncio.create_task(status(auth, real, FLOODER))
    await asyncio.sleep(0)
    await registry.revoke(record.key_id)
    auth.forget(record.key_hash)
    registry.gate.set()
    assert await before == 200
    # Cached, the answer read before the revocation would serve the key for the cache's TTL.
    assert (await status(auth, real, FLOODER))[:2] == (401, "invalid_api_key")
