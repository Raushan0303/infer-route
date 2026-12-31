"""From an Authorization header to a Principal, in both auth modes."""
import h11
import httptools
import pytest

from app.auth.authenticator import ADMIN, Authenticator, bearer_token, is_loopback_host
from app.auth.keys import Limits, hash_api_key, new_api_key
from app.auth.registry import KeyRegistry
from app.auth.store import JsonFileKeyStore, KeyStoreError
from app.gateway.errors import GatewayError
from app.gateway.tenancy import tenant_id_for_key, tenant_id_for_name

ADMIN_TOKEN = "admin-token-" + "0123456789abcdef" * 2


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class CountingRegistry(KeyRegistry):
    """Counts store lookups, and fails them on demand."""

    def __init__(self, store):
        super().__init__(store)
        self.lookups = 0
        self.down = False

    async def lookup(self, key_hash):
        self.lookups += 1
        if self.down:
            raise KeyStoreError("store down")
        return await super().lookup(key_hash)


@pytest.fixture
def registry(tmp_path):
    return CountingRegistry(JsonFileKeyStore(tmp_path / "keys.json"))


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def auth(registry, clock):
    return Authenticator(mode="keys", registry=registry, admin_token=ADMIN_TOKEN, cache_ttl_s=30, clock=clock)


async def refused(auth, header, **kw) -> GatewayError:
    with pytest.raises(GatewayError) as e:
        await auth.authenticate(header, **kw)
    return e.value


@pytest.mark.asyncio
async def test_a_valid_key_is_its_tenant_with_its_limits(auth, registry):
    await registry.set_tenant_limits("acme", Limits(monthly_usd=50.0))
    api_key, record = await registry.issue("acme", "prod", limits=Limits(requests_per_minute=5),
                                           allowed_models=["claude-*"])
    principal = await auth.authenticate(f"Bearer {api_key}")
    assert principal.tenant_id == tenant_id_for_name("acme")
    assert (principal.tenant, principal.key_id) == ("acme", record.key_id)
    assert principal.tenant_limits == Limits(monthly_usd=50.0)  # the plan as set, no defaults mixed in
    assert principal.key_limits == Limits(requests_per_minute=5)
    assert principal.allowed_models == ("claude-*",) and not principal.is_admin
    assert api_key not in repr(principal)


@pytest.mark.asyncio
async def test_every_key_of_a_tenant_shares_its_tenant_id(auth, registry):
    first, _ = await registry.issue("acme", "one")
    second, _ = await registry.issue("acme", "two")
    ids = {(await auth.authenticate(f"Bearer {k}")).tenant_id for k in (first, second)}
    assert ids == {tenant_id_for_name("acme")}


# The one bearer string whose open-mode tenant id is acme's registry tenant id.
NAME_COLLIDER = b"tenant-name\x00acme"


def test_no_printable_bearer_lands_on_a_named_tenant():
    # Open mode makes a tenant of any bearer string; keys mode makes one of a
    # registry name. If they could meet, an open-mode caller sending
    # "Bearer tenant-name:acme" would spend acme's budget and read its cache.
    named = tenant_id_for_name("acme")
    for bearer in ("acme", "tenant-name:acme", "tenant-name acme", "tenant-nameacme"):
        assert tenant_id_for_key(bearer) != named
    assert tenant_id_for_key(NAME_COLLIDER.decode()) == named  # only this one, and it holds a NUL


def test_the_colliding_bearer_cannot_cross_http():
    # Both HTTP parsers uvicorn can run (h11, httptools) refuse a NUL byte in
    # a header, so the collider never reaches the gateway.
    wire = b"GET / HTTP/1.1\r\nHost: gw\r\nAuthorization: Bearer " + NAME_COLLIDER + b"\r\n\r\n"
    server = h11.Connection(h11.SERVER)
    server.receive_data(wire)
    with pytest.raises(h11.RemoteProtocolError):
        server.next_event()
    with pytest.raises(httptools.HttpParserError):
        httptools.HttpRequestParser(object()).feed_data(wire)


@pytest.mark.asyncio
@pytest.mark.parametrize("header,code", [
    (None, "missing_api_key"),
    ("", "missing_api_key"),
    ("Basic dXNlcjpwYXNz", "missing_api_key"),
    ("Bearer sk-not-ours", "invalid_api_key"),
    (f"Bearer {new_api_key()}", "invalid_api_key"),
])
async def test_no_key_or_an_unknown_key_is_a_401_in_openai_shape(auth, header, code):
    error = await refused(auth, header)
    assert error.status == 401 and error.code == code
    assert error.body()["error"]["type"] == "invalid_request_error"
    assert error.headers["WWW-Authenticate"].startswith("Bearer")


@pytest.mark.asyncio
async def test_a_revoked_key_is_refused(auth, registry):
    api_key, record = await registry.issue("acme", "prod")
    await auth.authenticate(f"Bearer {api_key}")
    await registry.revoke(record.key_id)
    auth.forget(record.key_hash)
    error = await refused(auth, f"Bearer {api_key}")
    assert error.status == 401 and "revoked" in str(error)


@pytest.mark.asyncio
async def test_lookups_are_cached_for_the_ttl(auth, registry, clock):
    api_key, record = await registry.issue("acme", "prod")
    for _ in range(3):
        await auth.authenticate(f"Bearer {api_key}")
    assert registry.lookups == 1
    await registry.revoke(record.key_id)  # by another process: this one is not told
    await auth.authenticate(f"Bearer {api_key}")  # still cached
    clock.now += 31
    assert (await refused(auth, f"Bearer {api_key}")).status == 401
    assert registry.lookups == 2


@pytest.mark.asyncio
async def test_unknown_keys_are_cached_too(auth, registry):
    stranger = new_api_key()
    for _ in range(3):
        await refused(auth, f"Bearer {stranger}")
    assert registry.lookups == 1


@pytest.mark.asyncio
async def test_malformed_tokens_never_reach_the_store(auth, registry):
    await refused(auth, "Bearer not-an-ir-key")
    assert registry.lookups == 0


@pytest.mark.asyncio
async def test_the_cache_is_bounded(registry, clock):
    # Unknown keys have a cache of their own, so they never push a real key out (SEC-G10).
    auth = Authenticator(mode="keys", registry=registry, max_cached=3, max_unknown_cached=3, clock=clock)
    for _ in range(5):
        await refused(auth, f"Bearer {new_api_key()}")
    assert len(auth._unknown_cache) == 3 and len(auth._cache) == 0
    for number in range(5):
        api_key, _ = await registry.issue("acme", f"k{number}")
        await auth.authenticate(f"Bearer {api_key}")
    assert len(auth._cache) == 3


@pytest.mark.asyncio
async def test_forget_drops_one_entry_or_all(auth, registry):
    api_key, record = await registry.issue("acme", "prod")
    await auth.authenticate(f"Bearer {api_key}")
    auth.forget(record.key_hash)
    await auth.authenticate(f"Bearer {api_key}")
    auth.forget()
    await auth.authenticate(f"Bearer {api_key}")
    assert registry.lookups == 3


@pytest.mark.asyncio
async def test_an_unreadable_registry_fails_closed_with_a_503(auth, registry):
    registry.down = True
    error = await refused(auth, f"Bearer {new_api_key()}")
    assert error.status == 503 and error.code == "key_registry_unavailable"
    registry.down = False
    assert (await refused(auth, f"Bearer {new_api_key()}")).status == 401  # failures are not cached


@pytest.mark.asyncio
async def test_the_admin_token_is_the_operator_in_both_modes(auth, registry):
    assert await auth.authenticate(f"Bearer {ADMIN_TOKEN}") is ADMIN
    assert registry.lookups == 0
    open_auth = Authenticator(mode="open", registry=None, admin_token=ADMIN_TOKEN)
    assert (await open_auth.authenticate(f"bearer {ADMIN_TOKEN}")).is_admin
    assert not (await open_auth.authenticate("Bearer nearly-" + ADMIN_TOKEN)).is_admin


@pytest.mark.asyncio
async def test_without_an_admin_token_nothing_is_admin():
    auth = Authenticator(mode="open", registry=None)
    assert not auth.admin_enabled
    assert not (await auth.authenticate("Bearer ")).is_admin
    assert not auth.is_admin_token("")


@pytest.mark.asyncio
async def test_open_mode_keeps_the_old_tenant_ids_on_loopback_only():
    auth = Authenticator(mode="open", registry=None)
    principal = await auth.authenticate("Bearer some-client-key")
    assert principal.tenant_id == tenant_id_for_key("some-client-key") and principal.key_id is None
    error = await refused(auth, "Bearer some-client-key", on_loopback=False)
    assert error.status == 403 and error.code == "open_mode_loopback_only"


def test_keys_mode_needs_a_registry_and_modes_are_checked():
    with pytest.raises(ValueError):
        Authenticator(mode="keys", registry=None)
    with pytest.raises(ValueError):
        Authenticator(mode="trusting", registry=None)


def test_bearer_parsing_and_loopback_hosts():
    assert bearer_token("Bearer  abc ") == "abc" and bearer_token("BEARER abc") == "abc"
    assert bearer_token("Token abc") == "" and bearer_token(None) == ""
    for host in ("127.0.0.1", "127.8.9.10", "::1", "[::1]", "localhost", "::ffff:127.0.0.1"):
        assert is_loopback_host(host), host
    for host in ("0.0.0.0", "::", "192.168.1.5", "10.0.0.1", "example.com", "", None):
        assert not is_loopback_host(host), host


@pytest.mark.asyncio
async def test_the_registry_check_compares_hashes(registry):
    api_key, record = await registry.issue("acme", "prod")
    assert (await registry.verify(api_key)).key_id == record.key_id
    assert await registry.lookup(hash_api_key(new_api_key())) is None
