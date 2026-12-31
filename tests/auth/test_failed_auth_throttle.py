"""Failed authentications are counted per address, so the admin and metrics tokens cannot be guessed online."""
import pytest

from app.auth.authenticator import Authenticator, FailedAuthThrottle
from app.auth.registry import KeyRegistry
from app.auth.store import JsonFileKeyStore
from app.gateway.errors import GatewayError

ADMIN = "admin-" + "a" * 40


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def auth(tmp_path, clock):
    registry = KeyRegistry(JsonFileKeyStore(tmp_path / "keys.json"))
    return Authenticator(mode="keys", registry=registry, admin_token=ADMIN,
                         throttle=FailedAuthThrottle(limit=3, window_s=60, clock=clock), clock=clock)


async def status(auth, token, address="203.0.113.9") -> int:
    try:
        await auth.authenticate(f"Bearer {token}", address=address)
    except GatewayError as e:
        return e.status
    return 200


@pytest.mark.asyncio
async def test_after_the_limit_an_address_may_not_try_another_token_until_the_window_ends(auth, clock):
    assert [await status(auth, f"guess-{i}") for i in range(3)] == [401, 401, 401]
    assert await status(auth, ADMIN) == 429  # even the right token: no guess is checked now
    clock.now += 61
    assert await status(auth, ADMIN) == 200


@pytest.mark.asyncio
async def test_a_throttled_address_is_told_when_to_come_back(auth):
    for i in range(3):
        await status(auth, f"guess-{i}")
    with pytest.raises(GatewayError) as refused:
        await auth.authenticate("Bearer guess-4", address="203.0.113.9")
    assert refused.value.code == "too_many_failed_authentications"
    assert 1 <= int(refused.value.headers["Retry-After"]) <= 60


@pytest.mark.asyncio
async def test_a_real_key_from_a_throttled_address_still_works(auth, tmp_path):
    api_key, _ = await auth.registry.issue("acme", "prod")
    for i in range(5):
        await status(auth, f"guess-{i}")  # a guesser behind the same NAT
    assert await status(auth, api_key) == 200


@pytest.mark.asyncio
async def test_other_addresses_are_not_held_back(auth):
    for i in range(3):
        await status(auth, f"guess-{i}")
    assert await status(auth, ADMIN, address="198.51.100.7") == 200


@pytest.mark.asyncio
async def test_an_ipv6_host_cannot_rotate_its_way_past_the_limit(auth):
    for i in range(3):
        await status(auth, f"guess-{i}", address=f"2001:db8:1:2::{i + 1}")
    assert await status(auth, ADMIN, address="2001:db8:1:2::99") == 429


def test_metrics_token_guesses_count_too(auth):
    for _ in range(3):
        with pytest.raises(GatewayError):
            auth.authorize_scrape("Bearer nope", address="203.0.113.9")
    with pytest.raises(GatewayError) as refused:
        auth.authorize_scrape(f"Bearer {ADMIN}", address="203.0.113.9")
    assert refused.value.status == 429


def test_a_wrong_token_on_health_counts_and_a_throttled_one_sees_no_details(auth):
    for _ in range(3):
        assert not auth.is_operator("Bearer nope", address="203.0.113.9")
    assert not auth.is_operator(f"Bearer {ADMIN}", address="203.0.113.9")
    assert auth.is_operator(f"Bearer {ADMIN}", address="198.51.100.7")
