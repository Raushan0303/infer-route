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
import gc

import pytest

from app.auth.authenticator import Authenticator, FailedAuthThrottle
from app.auth.keys import Limits, hash_api_key, new_api_key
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
    """200, or (status, code, Retry-After): compare the whole of it, since a 200 is not a tuple to slice."""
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
    # Not the rest of the window: a key issued a moment ago is known here once the keys are read again.
    assert await status(auth, new_api_key(), FLOODER) == (429, "too_many_unknown_keys", "5")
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
        self.records_read = 0

    async def lookup(self, key_hash):
        record = await super().lookup(key_hash)
        self.records_read += 1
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
    await until(lambda: registry.records_read == 1)  # the store reads in a thread: the revocation could win
    await registry.revoke(record.key_id)
    auth.forget(record.key_hash)
    after = asyncio.create_task(status(auth, real, FLOODER))
    await asyncio.sleep(0)
    registry.gate.set()
    assert await before == 200  # it read the key before the revocation
    assert await after == (401, "invalid_api_key", None)
    assert registry.lookups == 2


@pytest.mark.asyncio
async def test_a_lookup_under_way_when_forget_runs_is_not_cached(tmp_path, clock):
    registry = ReadThenWaitRegistry(JsonFileKeyStore(tmp_path / "keys.json"))
    auth = authenticator(registry, clock)
    real, record = await registry.issue("ws-a", "agent")
    before = asyncio.create_task(status(auth, real, FLOODER))
    await until(lambda: registry.records_read == 1)  # the store reads in a thread: the revocation could win
    await registry.revoke(record.key_id)
    auth.forget(record.key_hash)
    registry.gate.set()
    assert await before == 200
    # Cached, the answer read before the revocation would serve the key for the cache's TTL.
    assert await status(auth, real, FLOODER) == (401, "invalid_api_key", None)


async def until(condition):
    for _ in range(2_000):
        if condition():
            return
        await asyncio.sleep(0.001)
    raise AssertionError("the lookup this test waits for never started")


@pytest.mark.asyncio
async def test_a_plan_change_applies_to_every_call_after_it_with_an_older_lookup_under_way(tmp_path, clock):
    class SlowFirstPlanRegistry(CountingRegistry):
        """The first call's lookup reads the plan, then waits at the gate with it."""
        plans_read = 0
        gate = asyncio.Event()

        async def tenant_policy(self, tenant):
            policy = await super().tenant_policy(tenant)
            self.plans_read += 1
            if self.plans_read == 1:
                await self.gate.wait()
            return policy

    async def limit(key):
        return (await auth.authenticate(f"Bearer {key}", address=ELSEWHERE)).tenant_limits.requests_per_minute

    registry = SlowFirstPlanRegistry(JsonFileKeyStore(tmp_path / "keys.json"))
    auth = authenticator(registry, clock)
    real, _ = await registry.issue("ws-a", "agent")
    await registry.set_tenant_limits("ws-a", Limits(requests_per_minute=10))
    before = asyncio.create_task(limit(real))
    await until(lambda: registry.plans_read == 1)
    await registry.set_tenant_limits("ws-a", Limits(requests_per_minute=99))
    auth.forget()  # what PUT /v1/admin/tenants/{tenant} does: no argument
    after = asyncio.create_task(limit(real))
    await asyncio.wait({after}, timeout=0.5)  # done at once, unless it waits on the older lookup
    registry.gate.set()
    assert (await before, await after) == (10, 99)
    assert await limit(real) == 99  # from the cache: the older lookup, which ended last, is not what it holds
    assert registry.lookups == 2


@pytest.mark.asyncio
async def test_an_older_lookup_ending_does_not_let_go_of_the_one_that_replaced_it(tmp_path, clock):
    class GatePerLookupRegistry(CountingRegistry):
        gates = [asyncio.Event() for _ in range(3)]

        async def lookup(self, key_hash):
            gate = self.gates[self.lookups]
            record = await super().lookup(key_hash)
            await gate.wait()
            return record

    registry = GatePerLookupRegistry(JsonFileKeyStore(tmp_path / "keys.json"))
    auth = authenticator(registry, clock)
    real, record = await registry.issue("ws-a", "agent")
    older = asyncio.create_task(status(auth, real, ELSEWHERE))
    await until(lambda: registry.lookups == 1)
    auth.forget(record.key_hash)
    newer = asyncio.create_task(status(auth, real, ELSEWHERE))
    await until(lambda: registry.lookups == 2)
    registry.gates[0].set()
    assert await older == 200
    third = asyncio.create_task(status(auth, real, ELSEWHERE))
    await asyncio.wait({third}, timeout=0.05)  # long enough to start a lookup of its own, if it is going to
    for gate in registry.gates:
        gate.set()
    assert await asyncio.gather(newer, third) == [200, 200]
    assert registry.lookups == 2  # the third call shared the newer lookup, still under way


# -- What the throttle remembers. Each of these was a planted bug (ci/mutate.py) no test noticed ------

@pytest.mark.asyncio
@pytest.mark.parametrize("which", ["every key", "that key"])
async def test_forget_has_the_store_asked_again_about_an_unknown_key(registry, clock, which):
    auth = authenticator(registry, clock)
    unknown = new_api_key()
    assert (await status(auth, unknown, FLOODER))[0] == 401
    auth.forget(None if which == "every key" else hash_api_key(unknown))
    assert (await status(auth, unknown, FLOODER))[0] == 401
    assert registry.lookups == 2


@pytest.mark.asyncio
async def test_unknown_is_trusted_for_the_cache_ttl_and_no_longer(registry, clock):
    auth = authenticator(registry, clock)
    unknown = new_api_key()
    await status(auth, unknown, FLOODER)
    clock.now += 29.9
    await status(auth, unknown, FLOODER)
    assert registry.lookups == 1
    clock.now = 1_030.0  # the TTL to the second
    await status(auth, unknown, FLOODER)
    assert registry.lookups == 2


@pytest.mark.asyncio
async def test_a_known_key_looked_up_again_does_not_give_back_a_neighbours_guess(registry, clock):
    auth = authenticator(registry, clock, limit=2)
    real, _ = await registry.issue("acme", "prod")
    assert await status(auth, real, NEIGHBOUR) == 200
    assert (await status(auth, new_api_key(), FLOODER))[0] == 401
    clock.now += 31  # the key's lookup has expired, the address's window has not
    assert await status(auth, real, NEIGHBOUR) == 200
    assert [(await status(auth, new_api_key(), FLOODER))[0] for _ in range(2)] == [401, 429]


@pytest.mark.asyncio
async def test_a_key_the_store_no_longer_has_is_throttled_like_any_unknown_key(registry, clock):
    auth = authenticator(registry, clock, limit=1)
    real, _ = await registry.issue("acme", "prod")
    assert await status(auth, real, NEIGHBOUR) == 200

    async def gone(key_hash):
        return None

    async def none(limit):
        return []
    registry.lookup, registry.known_key_hashes = gone, none
    clock.now += 31
    assert (await status(auth, real, NEIGHBOUR))[0] == 401  # deleted: known to exist no longer
    clock.now += 31
    assert (await status(auth, new_api_key(), FLOODER))[0] == 401  # the address's one lookup
    assert (await status(auth, real, NEIGHBOUR))[0] == 429


@pytest.mark.asyncio
async def test_the_known_keys_are_bounded_and_the_longest_unseen_goes_first(registry, clock):
    auth = Authenticator(mode="keys", registry=registry, clock=clock, max_known=2,
                         unknown_key_throttle=FailedAuthThrottle(limit=1, window_s=60, clock=clock))

    async def cannot_say(limit):
        raise KeyStoreError("the database is down")
    registry.known_key_hashes = cannot_say  # else b would be learned again
    a, b, c = [(await registry.issue(f"ws-{n}", "agent"))[0] for n in "abc"]

    async def ask(key, address=FLOODER):
        auth.forget()  # the lookup cache only: which keys exist is kept
        result = await status(auth, key, address)
        return result if result == 200 else result[0]

    assert [await ask(key) for key in (a, b, b)] == [200, 200, 200]  # b seen twice: a is still known
    assert await ask(new_api_key()) == 401  # the address has no lookup left for an unknown key
    assert await ask(a) == 200  # known, and now seen after b
    assert await ask(c, ELSEWHERE) == 200  # a third key: b, the longest unseen, makes room
    assert await ask(b) == 429
    assert await ask(a) == 200


@pytest.mark.asyncio
async def test_a_failed_lookup_whose_caller_left_is_not_reported_as_an_unhandled_error(tmp_path, clock):
    registry = GatedRegistry(JsonFileKeyStore(tmp_path / "keys.json"))

    async def fails(key_hash):
        await registry.gate.wait()
        raise KeyStoreError("the database is down")
    registry.lookup = fails
    auth = authenticator(registry, clock)
    unhandled = []
    asyncio.get_running_loop().set_exception_handler(lambda loop, context: unhandled.append(context["message"]))
    caller = asyncio.create_task(status(auth, new_api_key(), ELSEWHERE))
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    (lookup,) = auth._in_flight.values()
    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller
    assert not lookup.cancelled() and not lookup.done()  # it goes on for any other caller of the key
    registry.gate.set()
    await asyncio.wait({lookup})
    await asyncio.sleep(0)
    del lookup, caller
    gc.collect()  # where Python reports an exception nobody looked at
    assert unhandled == [] and auth._in_flight == {}


def test_an_authenticator_given_no_throttle_allows_300_unknown_keys_a_window(registry):
    assert Authenticator(mode="keys", registry=registry)._unknown_keys._limit == 300


# -- a valid key's first use, behind an address flooded with made-up keys (SEC-N2) --------------------------------


class ListingRegistry(CountingRegistry):
    def __init__(self, store):
        super().__init__(store)
        self.listings = 0

    async def known_key_hashes(self, limit):
        self.listings += 1
        return await super().known_key_hashes(limit)


async def flood(auth, keys, address=FLOODER):
    return [(await status(auth, new_api_key(), address))[0] for _ in range(keys)]


@pytest.mark.asyncio
async def test_a_valid_key_never_used_here_passes_a_flood_from_its_address_at_the_cost_of_one_query(tmp_path, clock):
    registry = ListingRegistry(JsonFileKeyStore(tmp_path / "keys.json"))
    auth = authenticator(registry, clock)
    paying, _ = await registry.issue("paying", "prod")
    assert await flood(auth, 50) == [401] * 5 + [429] * 45
    assert await status(auth, paying, NEIGHBOUR) == 200
    assert (registry.listings, registry.lookups) == (1, 6)


@pytest.mark.asyncio
async def test_a_key_issued_during_the_flood_passes_within_seconds(tmp_path, clock):
    registry = ListingRegistry(JsonFileKeyStore(tmp_path / "keys.json"))
    auth = authenticator(registry, clock)
    assert (await flood(auth, 6))[-1] == 429
    fresh, _ = await registry.issue("new-tenant", "prod")  # through another instance, say
    refused = await status(auth, fresh, NEIGHBOUR)
    assert refused == (429, "too_many_unknown_keys", "5")
    clock.now += int(refused[2])
    assert await status(auth, fresh, NEIGHBOUR) == 200
    assert registry.listings == 2


@pytest.mark.asyncio
async def test_calls_at_once_under_a_flood_share_one_reading_of_the_keys(tmp_path, clock):
    registry = ListingRegistry(JsonFileKeyStore(tmp_path / "keys.json"))
    auth = authenticator(registry, clock)
    paying = [(await registry.issue(f"ws-{n}", "prod"))[0] for n in range(8)]
    await flood(auth, 5)
    assert await asyncio.gather(*(status(auth, key, NEIGHBOUR) for key in paying)) == [200] * 8
    assert registry.listings == 1


@pytest.mark.asyncio
async def test_a_revoked_key_is_not_learned(tmp_path, clock):
    registry = ListingRegistry(JsonFileKeyStore(tmp_path / "keys.json"))
    kept, _ = await registry.issue("acme", "kept")
    _, record = await registry.issue("acme", "revoked")
    await registry.revoke(record.key_id)
    auth = authenticator(registry, clock)
    assert await auth.learn_known_keys() == 1
    assert list(auth._known_keys) == [hash_api_key(kept)]


@pytest.mark.asyncio
async def test_more_keys_than_are_kept_never_push_out_one_in_use_and_are_said_in_the_log(tmp_path, clock, caplog):
    registry = ListingRegistry(JsonFileKeyStore(tmp_path / "keys.json"))
    in_use, _ = await registry.issue("acme", "oldest")
    for n in range(4):
        await registry.issue("acme", f"later-{n}")
    auth = Authenticator(mode="keys", registry=registry, clock=clock, max_known=3)
    assert await status(auth, in_use, ELSEWHERE) == 200
    await auth.learn_known_keys()
    assert hash_api_key(in_use) in auth._known_keys and len(auth._known_keys) == 3
    assert "3 active keys or more" in caplog.text


@pytest.mark.asyncio
async def test_with_the_store_away_an_unknown_key_stays_held_back(tmp_path, clock):
    registry = ListingRegistry(JsonFileKeyStore(tmp_path / "keys.json"))
    auth = authenticator(registry, clock)
    await flood(auth, 5)

    async def down(limit):
        raise KeyStoreError("the database is down")
    registry.known_key_hashes = down
    unhandled = []
    asyncio.get_running_loop().set_exception_handler(lambda loop, context: unhandled.append(context["message"]))
    assert (await status(auth, new_api_key(), NEIGHBOUR))[:2] == (429, "too_many_unknown_keys")
    auth._learning = None
    gc.collect()
    assert unhandled == []  # the failure is expected: no "exception was never retrieved" in the log


@pytest.mark.asyncio
async def test_open_mode_has_no_keys_to_learn():
    assert await Authenticator(mode="open", registry=None).learn_known_keys() == 0
