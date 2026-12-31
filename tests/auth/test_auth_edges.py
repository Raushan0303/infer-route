"""The authenticator's edges: the second a window or a cached lookup ends, and the bounds on what it keeps (Q-03).

ci/mutate.py planted bugs here that every other test let through: a throttle window that ended a second
late or early, a provisioning token's failed lookup that did not count against its address, a cache that
kept a token past its TTL or after forget(), an address table that grew without bound. Each test below
fails on one of them. Time is a FakeClock, moved by hand.
"""
import pytest

from app.auth.authenticator import Authenticator, FailedAuthThrottle
from app.auth.keys import new_provisioning_token
from app.auth.registry import KeyRegistry
from app.auth.store import JsonFileKeyStore
from app.gateway.errors import GatewayError
from tests.fake_clock import FakeClock

ADMIN = "admin-" + "a" * 40
ADDRESS = "203.0.113.9"


class CountingRegistry(KeyRegistry):
    """Counts the store reads of keys and of provisioning tokens."""

    def __init__(self, store):
        super().__init__(store)
        self.key_reads = 0
        self.token_reads = 0

    async def lookup(self, key_hash):
        self.key_reads += 1
        return await super().lookup(key_hash)

    async def lookup_provisioning_token(self, token_hash):
        self.token_reads += 1
        return await super().lookup_provisioning_token(token_hash)


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def registry(tmp_path):
    return CountingRegistry(JsonFileKeyStore(tmp_path / "keys.json"))


def authenticator(registry, clock, *, limit=3, window_s=60.0, **options) -> Authenticator:
    return Authenticator(mode="keys", registry=registry, admin_token=ADMIN, cache_ttl_s=30, clock=clock,
                         throttle=FailedAuthThrottle(limit=limit, window_s=window_s, clock=clock), **options)


async def status(auth, token, address=ADDRESS) -> int:
    try:
        await auth.authenticate(f"Bearer {token}", address=address)
    except GatewayError as e:
        return e.status
    return 200


# --- the failed-authentication throttle -----------------------------------------------------------

def test_a_window_ends_on_its_last_second_not_after_it(clock):
    throttle = FailedAuthThrottle(limit=2, window_s=60, clock=clock)
    throttle.failed(ADDRESS)
    throttle.failed(ADDRESS)
    clock.advance(59.5)
    assert throttle.retry_after(ADDRESS) == 1  # half a second left: wait a whole one
    clock.advance(0.5)
    assert throttle.retry_after(ADDRESS) is None  # exactly 60 s on: the window is over


def test_a_failure_on_the_second_a_window_ends_starts_the_next_one(clock):
    throttle = FailedAuthThrottle(limit=2, window_s=60, clock=clock)
    throttle.failed(ADDRESS)
    clock.advance(60)
    throttle.failed(ADDRESS)  # the first of a new window, not the second of the old one
    clock.advance(1)
    throttle.failed(ADDRESS)  # the second of the new window: throttled until it ends
    assert throttle.retry_after(ADDRESS) == 59


def test_a_new_window_counts_from_its_own_first_failure(clock):
    throttle = FailedAuthThrottle(limit=2, window_s=60, clock=clock)
    throttle.failed(ADDRESS)
    throttle.failed(ADDRESS)
    assert throttle.retry_after(ADDRESS) == 60
    clock.advance(61)
    throttle.failed(ADDRESS)  # one failure in the new window: under the limit of two
    assert throttle.retry_after(ADDRESS) is None


def test_past_its_address_limit_the_throttle_forgets_the_oldest_address(clock):
    throttle = FailedAuthThrottle(limit=1, window_s=60, max_addresses=2, clock=clock)
    throttle.failed("198.51.100.1")
    throttle.failed("198.51.100.2")
    assert throttle.retry_after("198.51.100.1") == 60
    throttle.failed("198.51.100.3")  # a third address: the oldest window goes, so memory stays bounded
    assert throttle.retry_after("198.51.100.1") is None
    assert throttle.retry_after("198.51.100.2") == 60 and throttle.retry_after("198.51.100.3") == 60
    throttle.failed("198.51.100.3")  # an address it already has takes no other's place
    assert throttle.retry_after("198.51.100.2") == 60


@pytest.mark.asyncio
async def test_a_wrong_provisioning_token_counts_against_its_address(registry, clock):
    auth = authenticator(registry, clock)
    guesses = [await status(auth, new_provisioning_token()) for _ in range(3)]
    assert guesses == [401, 401, 401]
    assert await status(auth, new_provisioning_token()) == 429


@pytest.mark.asyncio
async def test_on_health_an_api_key_is_not_a_failed_admin_attempt(registry, clock):
    # /v1/health asks only whether the bearer is the admin token. An ir_ key there is a caller's key, not a
    # guess at the admin token: counting it would lock a tenant's own address out of the admin checks.
    auth = authenticator(registry, clock, limit=2)
    for _ in range(3):
        assert auth.is_operator("Bearer ir_" + "0" * 43, address=ADDRESS) is False
    assert auth.is_operator(f"Bearer {ADMIN}", address=ADDRESS) is True


@pytest.mark.asyncio
async def test_on_health_a_throttled_address_is_not_the_operator_even_with_the_right_token(registry, clock):
    auth = authenticator(registry, clock, limit=2)
    for _ in range(2):
        assert auth.is_operator("Bearer wrong-admin-token", address=ADDRESS) is False
    assert auth.is_operator(f"Bearer {ADMIN}", address=ADDRESS) is False  # no token is checked meanwhile
    clock.advance(60)
    assert auth.is_operator(f"Bearer {ADMIN}", address=ADDRESS) is True


# --- cached lookups --------------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_a_cached_key_lookup_ends_on_the_second_its_ttl_does(registry, clock):
    auth = authenticator(registry, clock)
    key, _ = await registry.issue("acme", "prod")
    assert await status(auth, key) == 200
    clock.advance(29.9)
    assert await status(auth, key) == 200 and registry.key_reads == 1  # from the cache
    clock.advance(0.1)
    assert await status(auth, key) == 200 and registry.key_reads == 2  # 30 s on: read again


@pytest.mark.asyncio
async def test_a_provisioning_token_is_cached_for_the_ttl_and_no_longer(registry, clock):
    auth = authenticator(registry, clock)
    token, _ = await registry.issue_provisioning_token("dos", "dos-", ["tenants:create"])
    assert await status(auth, token) == 200
    clock.advance(29.9)
    assert await status(auth, token) == 200 and registry.token_reads == 1
    clock.advance(0.1)
    assert await status(auth, token) == 200 and registry.token_reads == 2


@pytest.mark.asyncio
async def test_forget_all_drops_cached_provisioning_tokens_too(registry, clock):
    auth = authenticator(registry, clock)
    token, record = await registry.issue_provisioning_token("dos", "dos-", ["tenants:create"])
    assert await status(auth, token) == 200
    await registry.revoke_provisioning_token(record.token_id)
    auth.forget()  # a revocation applies on this instance at once, not after the cache's 30 s
    assert await status(auth, token) == 401


@pytest.mark.asyncio
async def test_the_provisioning_token_cache_is_bounded(registry, clock):
    auth = authenticator(registry, clock, max_cached=2)
    tokens = [(await registry.issue_provisioning_token(f"dos{i}", "dos-", ["read"]))[0] for i in range(3)]
    for token in tokens:
        assert await status(auth, token) == 200
    assert registry.token_reads == 3
    assert await status(auth, tokens[0]) == 200 and registry.token_reads == 4  # the oldest went
    assert await status(auth, tokens[2]) == 200 and registry.token_reads == 4  # the newest stayed
