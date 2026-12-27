"""While the key store cannot be asked, keys it vouched for lately go on working for calls that store nothing (RUN-P1).

Postgres holds the keys and is not otherwise on a chat's path, yet a failover of a minute stopped every
call within key_cache_ttl_s (30 s). The bound on a revocation this instance cannot hear of is stale_s.
"""
import asyncio

import pytest

from app.auth import authenticator as authenticator_module
from app.auth.authenticator import STORE_RETRY_S, Authenticator
from app.auth.keys import Limits, new_api_key
from app.auth.registry import KeyRegistry
from app.auth.store import JsonFileKeyStore, KeyStoreError
from app.gateway.errors import GatewayError


class Outage(KeyRegistry):
    """A registry whose store can go away: `down` refuses, `hung` never answers."""

    def __init__(self, store):
        super().__init__(store)
        self.state = "up"
        self.lookups = 0

    async def lookup(self, key_hash):
        self.lookups += 1
        if self.state == "down":
            raise KeyStoreError("connection refused")
        if self.state == "hung":
            await asyncio.Event().wait()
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
    return Outage(JsonFileKeyStore(tmp_path / "keys.json"))


@pytest.fixture
def auth(registry, clock):
    return Authenticator(mode="keys", registry=registry, clock=clock, cache_ttl_s=30, stale_s=600)


async def ask(auth, key, *, stale_ok=True):
    """The principal, or the refusal's (status, code)."""
    try:
        return await auth.authenticate(f"Bearer {key}", stale_ok=stale_ok)
    except GatewayError as e:
        return e.status, e.code


REFUSED = (503, "key_registry_unavailable")


@pytest.mark.asyncio
async def test_a_known_key_keeps_its_plan_through_an_outage_up_to_the_bound(auth, registry, clock):
    await registry.set_tenant_limits("acme", Limits(daily_tokens=7))
    key, _ = await registry.issue("acme", "prod")
    before = await ask(auth, key)
    registry.state = "down"
    for since in (29, 31, 300, 599):
        clock.now = 1_000 + since
        assert await ask(auth, key) == before, since
    assert before.tenant_limits.daily_tokens == 7
    clock.now = 1_600
    assert await ask(auth, key) == REFUSED


@pytest.mark.asyncio
async def test_a_key_never_seen_is_still_refused(auth, registry):
    key, _ = await registry.issue("acme", "prod")
    registry.state = "down"
    assert await ask(auth, key) == REFUSED
    assert await ask(auth, new_api_key()) == REFUSED


@pytest.mark.asyncio
async def test_a_call_that_stores_something_is_not_let_in_on_a_stale_key(auth, registry, clock):
    key, _ = await registry.issue("acme", "prod")
    await ask(auth, key)
    registry.state = "down"
    clock.now += 31
    assert await ask(auth, key, stale_ok=False) == REFUSED


@pytest.mark.asyncio
async def test_an_outage_costs_the_store_one_question_per_retry_period_and_ends_when_it_answers(auth, registry, clock):
    key, _ = await registry.issue("acme", "prod")
    await ask(auth, key)
    registry.state = "down"
    clock.now += 31
    for _ in range(20):
        assert (await ask(auth, key)).tenant == "acme"
    assert registry.lookups == 2
    registry.state = "up"
    clock.now += STORE_RETRY_S
    await ask(auth, key)
    clock.now += 29  # fresh again from that answer
    await ask(auth, key)
    assert registry.lookups == 3


@pytest.mark.asyncio
async def test_a_store_that_hangs_holds_a_known_key_up_once(auth, registry, clock, monkeypatch):
    monkeypatch.setattr(authenticator_module, "STORE_PATIENCE_S", 0.01)
    key, _ = await registry.issue("acme", "prod")
    await ask(auth, key)
    registry.state = "hung"
    clock.now += 31
    async with asyncio.timeout(20):
        for _ in range(5):
            assert (await ask(auth, key)).tenant == "acme"
    assert registry.lookups == 2
    for lookup in auth._in_flight.values():
        lookup.cancel()


@pytest.mark.asyncio
async def test_after_one_wait_a_hung_store_is_not_waited_for(auth, registry, clock, monkeypatch):
    monkeypatch.setattr(authenticator_module, "STORE_PATIENCE_S", 0.01)
    key, _ = await registry.issue("acme", "prod")
    await ask(auth, key)
    registry.state = "hung"
    clock.now += 31
    await ask(auth, key)
    monkeypatch.setattr(authenticator_module, "STORE_PATIENCE_S", 3600)  # so that any wait is the timeout below
    async with asyncio.timeout(20):
        assert (await ask(auth, key)).tenant == "acme"
    for lookup in auth._in_flight.values():
        lookup.cancel()


def test_an_outage_costs_a_caller_what_the_change_log_says():
    assert (authenticator_module.STORE_PATIENCE_S, STORE_RETRY_S) == (1.0, 5.0)


@pytest.mark.asyncio
async def test_a_key_revoked_here_while_the_store_hangs_gets_the_stores_answer(auth, registry, clock, monkeypatch):
    monkeypatch.setattr(authenticator_module, "STORE_PATIENCE_S", 0.01)
    key, record = await registry.issue("acme", "prod")
    await ask(auth, key)
    clock.now += 31
    await registry.revoke(record.key_id)
    answer = asyncio.Event()
    look_up = registry.lookup

    async def answers_late(key_hash):
        auth.forget(record.key_hash)  # the revocation reaches this instance as soon as the store is asked
        await answer.wait()
        return await look_up(key_hash)
    registry.lookup = answers_late
    call = asyncio.create_task(ask(auth, key))
    await asyncio.sleep(0.1)  # past the patience: the call must go on waiting, not fail on an unfinished lookup
    assert not call.done()
    answer.set()
    assert await call == (401, "invalid_api_key")


@pytest.mark.asyncio
async def test_a_key_revoked_here_is_refused_during_the_outage(auth, registry, clock):
    key, record = await registry.issue("acme", "prod")
    await ask(auth, key)
    await registry.revoke(record.key_id)
    auth.forget(record.key_hash)
    registry.state = "down"
    assert await ask(auth, key) == REFUSED


@pytest.mark.asyncio
async def test_a_key_revoked_here_while_the_store_is_asked_is_refused(auth, registry, clock):
    key, record = await registry.issue("acme", "prod")
    await ask(auth, key)
    clock.now += 31
    asked, answer = asyncio.Event(), asyncio.Event()

    async def fails_late(key_hash):
        asked.set()
        await answer.wait()
        raise KeyStoreError("connection lost")
    registry.lookup = fails_late
    call = asyncio.create_task(ask(auth, key))
    await asked.wait()
    auth.forget(record.key_hash)
    answer.set()
    assert await call == REFUSED


@pytest.mark.asyncio
async def test_a_plan_change_before_the_outage_does_not_empty_what_is_known(auth, registry, clock):
    key, _ = await registry.issue("acme", "prod")
    await ask(auth, key)
    auth.forget()  # any tenant's plan changed: every entry must be asked again
    assert (await ask(auth, key)).tenant == "acme"
    assert registry.lookups == 2
    auth.forget()
    registry.state = "down"
    assert (await ask(auth, key)).tenant == "acme"


@pytest.mark.asyncio
async def test_a_revocation_heard_of_before_the_outage_holds_through_it(auth, registry, clock):
    key, record = await registry.issue("acme", "prod")
    await registry.revoke(record.key_id)
    assert await ask(auth, key) == (401, "invalid_api_key")
    registry.state = "down"
    clock.now += 31
    assert await ask(auth, key) == (401, "invalid_api_key")


@pytest.mark.asyncio
async def test_a_deletion_heard_of_before_the_outage_holds_through_it(auth, registry, clock):
    """Its lookup finds nothing, so unlike a revoked key's it leaves no record to put in the old one's place."""
    key, _ = await registry.issue("acme", "prod")
    await ask(auth, key)
    await registry.delete_tenant("acme", "t-acme")  # through another instance: nothing is forgotten here
    clock.now += 31
    assert await ask(auth, key) == (401, "invalid_api_key")
    registry.state = "down"
    for _ in range(3):
        clock.now += 31
        assert await ask(auth, key) == REFUSED


@pytest.mark.asyncio
async def test_a_revocation_read_while_a_plan_changed_ends_the_key_too(auth, registry, clock):
    """A plan change stops a lookup under way from being cached. That it said "revoked" must count all the same."""
    key, record = await registry.issue("acme", "prod")
    await ask(auth, key)
    await registry.revoke(record.key_id)
    clock.now += 31
    look_up = registry.lookup

    async def as_a_plan_changes(key_hash):
        auth.forget()
        return await look_up(key_hash)
    registry.lookup = as_a_plan_changes
    assert await ask(auth, key) == (401, "invalid_api_key")
    registry.lookup = look_up
    registry.state = "down"
    assert await ask(auth, key) == REFUSED


@pytest.mark.asyncio
async def test_zero_turns_it_off(registry, clock):
    auth = Authenticator(mode="keys", registry=registry, clock=clock, cache_ttl_s=30, stale_s=0)
    key, _ = await registry.issue("acme", "prod")
    await ask(auth, key)
    registry.state = "down"
    clock.now += 31
    assert await ask(auth, key) == REFUSED


@pytest.mark.asyncio
async def test_the_outage_is_said_once_in_the_log(auth, registry, clock, caplog):
    key, _ = await registry.issue("acme", "prod")
    await ask(auth, key)
    registry.state = "down"
    clock.now += 31
    for _ in range(20):  # traffic through the whole outage: a question, and a failure, each retry period
        await ask(auth, key)
        clock.now += STORE_RETRY_S
    assert registry.lookups == 21
    said = [r.getMessage() for r in caplog.records if "go on working for model calls" in r.getMessage()]
    assert len(said) == 1
    registry.state = "up"
    clock.now += STORE_RETRY_S
    await ask(auth, key)
    registry.state = "down"
    clock.now += 31
    await ask(auth, key)
    assert caplog.text.count("go on working for model calls") == 2  # another outage


@pytest.mark.asyncio
async def test_past_the_most_kept_the_key_asked_about_longest_ago_goes_first(registry, clock):
    auth = Authenticator(mode="keys", registry=registry, clock=clock, cache_ttl_s=30, stale_s=600, max_cached=2)
    first, second, third = [(await registry.issue("acme", name))[0] for name in ("first", "second", "third")]

    async def served_without_the_store() -> list[bool]:
        registry.state = "down"
        served = [await ask(auth, key) != REFUSED for key in (first, second, third)]
        registry.state = "up"
        clock.now += STORE_RETRY_S
        return served

    for key in (first, second, second):  # asked about again, a key takes no second place
        clock.now += 31
        await ask(auth, key)
    assert await served_without_the_store() == [True, True, False]
    for key in (first, third):  # asked about again, it is no longer the oldest
        clock.now += 31
        await ask(auth, key)
    assert await served_without_the_store() == [True, False, True]
