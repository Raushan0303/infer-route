"""Turn a request's Authorization header into a Principal: who is calling, with which limits.

auth_mode "keys" (the default): the bearer must be an ir_ key in the registry
and not revoked; anything else is a 401 in OpenAI's error shape. The tenant
is the one the registry assigns the key to.

auth_mode "open": every caller is trusted and the tenant is derived from
whatever bearer arrives, as before keys existed. It is for local development,
so it serves loopback connections only.

In both modes the admin token, when configured, authenticates the operator.
Two more operator tokens never reach a tenant's data: the read-only admin
token (INFERROUTE_ADMIN_READONLY_TOKEN), which reads what the admin reads,
and provisioning tokens (irp_, issued by the admin), which create tenants and
keys within their tenant prefix (app/gateway/admin.py). Neither is a tenant,
so neither can make a model call. The raw key never leaves this module: a
Principal carries the opaque tenant ID and the key's public key_id, nothing
that could be replayed.

Failed authentications are counted per client address (FailedAuthThrottle),
so the admin and metrics tokens cannot be guessed at the gateway's speed.

While the key store cannot be asked, a key it vouched for in the last
key_cache_stale_s goes on working for model calls (RUN-P1): Postgres is not
on the path of a chat, so its failover must not stop one. What that costs is
written at key_cache_stale_s (app/core/config.py).
"""
import asyncio
import hashlib
import hmac
import ipaddress
import logging
import math
import time
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Callable

from app.auth.keys import (
    KeyRecord,
    Limits,
    ProvisioningToken,
    TenantPolicy,
    hash_api_key,
    looks_like_api_key,
    looks_like_provisioning_token,
    model_allowed,
    utc_now,
)
from app.auth.registry import KeyRegistry
from app.auth.store import KeyStoreError
from app.core.config import settings
from app.gateway.errors import GatewayError
from app.gateway.tenancy import tenant_id_for_key, tenant_id_for_name
from app.observability.metrics import auth_failures_total

logger = logging.getLogger("inferroute")

ADMIN_TENANT_ID = "admin"
READONLY_ADMIN_TENANT_ID = "admin_readonly"

# Who a Principal is. Only a tenant makes model calls and owns data.
ROLE_TENANT = "tenant"
ROLE_ADMIN = "admin"  # the break-glass admin token: every surface
ROLE_READONLY_ADMIN = "admin_readonly"  # reads what the admin reads, changes nothing
ROLE_PROVISIONER = "provisioner"  # a provisioning token: the admin API, within its scopes and tenant prefix

ADMIN_API_PREFIX = "/v1/admin/"
# Beyond the admin API's GETs, the reads the read-only admin shares with the
# admin: every tenant's usage, feedback and routing configs, and the A/B stats.
_READONLY_ADMIN_READS = ("/v1/usage", "/v1/feedback/stats", "/v1/experiments/stats", "/v1/experiments/swaps")
_READONLY_ADMIN_READ_PREFIXES = ("/v1/routing/configs",)
_READ_METHODS = ("GET", "HEAD")


@dataclass(frozen=True)
class Principal:
    tenant_id: str  # opaque: what metrics, logs, Redis keys and usage rows see
    tenant: str | None = None  # the registry's tenant name; None in open mode
    key_id: str | None = None
    # The tenant's plan as set; a limit it leaves unset falls back to the
    # gateway-wide default at the point that enforces it.
    tenant_limits: Limits = field(default_factory=Limits)
    key_limits: Limits = field(default_factory=Limits)  # this key's own extra limits
    allowed_models: tuple[str, ...] = ()  # empty = any model
    is_admin: bool = False
    role: str = ROLE_TENANT
    # A tenant key's KEY_SCOPES, or a provisioning token's PROVISIONING_SCOPES. None = every scope.
    scopes: frozenset[str] | None = None
    tenant_prefix: str | None = None  # a provisioning token's: the tenants it may act on

    def may_use_model(self, model: str) -> bool:
        return model_allowed(self.allowed_models, model)

    @property
    def is_tenant(self) -> bool:
        return self.role == ROLE_TENANT and not self.is_admin

    @property
    def reads_every_tenant(self) -> bool:
        """The admin token and the read-only admin read any tenant's usage, feedback and configs."""
        return self.is_admin or self.role == ROLE_READONLY_ADMIN

    def may_use_scope(self, scope: str) -> bool:
        return self.scopes is None or scope in self.scopes

    def may_reach(self, method: str, path: str) -> bool:
        """Whether this caller may reach `path` at all; the route's own guard then decides the rest.

        The fence for the operator tokens that are not the admin: whatever a
        route forgets to check, they never reach a tenant's surfaces.
        """
        if self.role == ROLE_PROVISIONER:
            return path.startswith(ADMIN_API_PREFIX)
        if self.role == ROLE_READONLY_ADMIN:
            return method in _READ_METHODS and (
                path.startswith(ADMIN_API_PREFIX) or path in _READONLY_ADMIN_READS
                or path.startswith(_READONLY_ADMIN_READ_PREFIXES))
        return True


ADMIN = Principal(tenant_id=ADMIN_TENANT_ID, is_admin=True, role=ROLE_ADMIN)
READONLY_ADMIN = Principal(tenant_id=READONLY_ADMIN_TENANT_ID, role=ROLE_READONLY_ADMIN)


# How long a call whose key may be served stale waits for a store that is slow to answer.
STORE_PATIENCE_S = 1.0
# Then stale keys are served without asking for this long: an outage costs a caller one wait, not one per call.
STORE_RETRY_S = 5.0
# While an address is over its unknown-key limit, the keys that exist are read again at most this often.
KNOWN_KEYS_REFRESH_S = 5.0


@dataclass(frozen=True)
class _CachedKey:
    """What the store said about a key, and when it was asked."""

    asked_at: float
    fresh_until: float
    record: KeyRecord
    policy: TenantPolicy | None


def provisioner_principal(token: ProvisioningToken) -> Principal:
    # Its own tenant_id, so its requests have a rate-limit bucket of their own.
    return Principal(tenant_id=f"provisioner:{token.token_id}", key_id=token.token_id, role=ROLE_PROVISIONER,
                     scopes=frozenset(token.scopes), tenant_prefix=token.tenant_prefix)


def default_tenant_limits() -> Limits:
    """The gateway-wide settings: what a tenant gets for every limit its plan leaves unset."""
    return Limits(
        daily_tokens=settings.quota_daily_token_limit,
        monthly_tokens=settings.quota_monthly_token_limit,
        daily_usd=settings.budget_default_daily_usd,
        monthly_usd=settings.budget_default_monthly_usd,
        rag_storage_bytes=settings.rag_storage_max_bytes_per_tenant,
    )


def bearer_token(authorization: str | None) -> str:
    scheme, _, token = (authorization or "").partition(" ")
    return token.strip() if scheme.lower() == "bearer" else ""


def is_loopback_host(host: str | None) -> bool:
    """True for loopback addresses and 'localhost'; False for anything that may face a network."""
    if not host:
        return False
    if host == "localhost":
        return True
    try:
        address = ipaddress.ip_address(host.strip("[]").split("%")[0])
    except ValueError:
        return False
    mapped = getattr(address, "ipv4_mapped", None)
    return address.is_loopback or bool(mapped and mapped.is_loopback)


def _unauthorized(message: str, code: str) -> GatewayError:
    return GatewayError(401, message, code=code, headers={"WWW-Authenticate": 'Bearer realm="inferroute"'})


def token_digest(value: str) -> bytes:
    return hashlib.sha256(value.encode()).digest()


def admin_token_matches(admin_digest: bytes | None, token: str) -> bool:
    """Constant time: comparing fixed-size digests hides even the token's length."""
    if admin_digest is None or not token:
        return False
    return hmac.compare_digest(token_digest(token), admin_digest)


class FailedAuthThrottle:
    """Failed authentications per client address, in fixed windows.

    An address with `limit` failures in the current window is refused (429)
    for the rest of it whenever it offers anything but an ir_ key, so a
    guesser of the admin or metrics token gets `limit` tries a window rather
    than as many as the gateway can answer. ir_ keys carry 256 random bits
    and need no throttle, so a valid key from the same address (a NAT, a load
    balancer) keeps working while a guesser behind it is held back. (Floods
    of made-up ir_ keys have a limit of their own: Authenticator's
    unknown-key throttle, SEC-G10.) An IPv6
    address counts by its /64, which one host can rotate through freely.
    """

    def __init__(self, limit: int = 20, window_s: float = 60.0, *, max_addresses: int = 10_000,
                 clock: Callable[[], float] = time.monotonic):
        self._limit = limit
        self._window_s = window_s
        self._max_addresses = max_addresses
        self._clock = clock
        self._windows: dict[str, tuple[float, int]] = {}  # address -> (window start, failures in it)

    def retry_after(self, address: str | None) -> int | None:
        """Seconds until `address` may try again, or None while it may try now."""
        key = _address_key(address)
        window = self._windows.get(key) if key else None
        if window is None:
            return None
        started, failures = window
        left = started + self._window_s - self._clock()
        if left <= 0:
            del self._windows[key]
            return None
        return math.ceil(left) if failures >= self._limit else None

    def failed(self, address: str | None) -> None:
        key = _address_key(address)
        if key is None:
            return
        now = self._clock()
        started, failures = self._windows.get(key, (now, 0))
        if now - started >= self._window_s:
            started, failures = now, 0
        if key not in self._windows and len(self._windows) >= self._max_addresses:
            self._windows.pop(next(iter(self._windows)))  # the oldest window
        self._windows[key] = (started, failures + 1)

    def give_back(self, address: str | None) -> None:
        """Undo one failed() in the current window: an attempt reserved in advance that did not fail."""
        key = _address_key(address)
        if key is None or (window := self._windows.get(key)) is None:
            return
        started, failures = window
        if failures > 0 and self._clock() - started < self._window_s:
            self._windows[key] = (started, failures - 1)


def _address_key(address: str | None) -> str | None:
    if not address:
        return None
    try:
        ip = ipaddress.ip_address(address.strip("[]").split("%")[0])
    except ValueError:
        return address  # a test transport's name: counted as given
    if ip.version == 6:
        return str(ip.ipv4_mapped) if ip.ipv4_mapped else str(ipaddress.ip_network(f"{ip}/64", strict=False))
    return str(ip)


class Authenticator:

    def __init__(
        self,
        *,
        mode: str,
        registry: KeyRegistry | None,
        admin_token: str = "",
        metrics_token: str = "",
        readonly_admin_token: str = "",
        cache_ttl_s: float = 30.0,
        max_cached: int = 10_000,
        throttle: FailedAuthThrottle | None = None,
        unknown_key_throttle: FailedAuthThrottle | None = None,
        max_unknown_cached: int = 1_000,
        stale_s: float = 600.0,
        max_known: int = 100_000,
        clock: Callable[[], float] = time.monotonic,
        now: Callable[[], datetime] = utc_now,
    ):
        if mode not in ("keys", "open"):
            raise ValueError(f"unknown auth_mode {mode!r}")
        if mode == "keys" and registry is None:
            raise ValueError('auth_mode "keys" needs a key registry')
        self.mode = mode
        self.registry = registry
        self._admin_digest = token_digest(admin_token) if admin_token else None
        self._metrics_digest = token_digest(metrics_token) if metrics_token else None
        self._readonly_admin_digest = token_digest(readonly_admin_token) if readonly_admin_token else None
        self._throttle = throttle or FailedAuthThrottle(clock=clock)
        # Store lookups per address for keys not known to exist (SEC-G10).
        # Each unknown key cost a key-store lookup (a Postgres query) and took
        # a slot in the lookup cache, so a flood loaded the store and pushed
        # real keys out. A lookup is counted before it is awaited, so keys
        # sent at once cannot all pass the check, and given back when the key
        # exists. Past the limit such a key is a 429 with no lookup.
        self._unknown_keys = unknown_key_throttle or FailedAuthThrottle(limit=300, clock=clock)
        # Hashes the store has shown to exist, most recent last: never held
        # back by the throttle. learn_known_keys() fills it at the start and
        # while an address is throttled, so a valid key's first use here is
        # not mistaken for one more of its neighbours' guesses. Apart from
        # _cache, because forget() (every plan change) ends what that says, and
        # a tenant's keys must not then wait out a window opened by another
        # tenant's stale key on the same address.
        self._known_keys: dict[str, None] = {}
        self._max_known = max_known
        self._known_keys_asked_at = -math.inf
        self._learning: asyncio.Task[int] | None = None
        self._max_unknown_cached = max_unknown_cached
        # key hash -> when "unknown" stops being trusted: kept apart from
        # _cache, so unknown keys never push a real key's entry out.
        self._unknown_cache: dict[str, float] = {}
        self._cache_ttl_s = cache_ttl_s
        self._stale_s = stale_s
        # Until then the store is taken to be away, and a key that may be served stale is, without asking.
        self._store_away_until = -math.inf
        self._max_cached = max_cached
        self._clock = clock
        self._now = now  # wall time, for key and token expiry
        self._cache: dict[str, _CachedKey] = {}  # by key hash; unknown keys go in _unknown_cache
        # provisioning token hash -> (expires_at, record or None for "unknown")
        self._token_cache: dict[str, tuple[float, ProvisioningToken | None]] = {}
        # key hash -> the store lookup under way for it. Concurrent calls of one
        # uncached key share it: after a restart a burst of one real key wider
        # than the unknown-key limit was otherwise a reservation per call, and
        # the calls past the limit got 429s though no unknown key was sent.
        self._in_flight: dict[str, asyncio.Task[tuple[KeyRecord | None, TenantPolicy | None]]] = {}

    @property
    def admin_enabled(self) -> bool:
        return self._admin_digest is not None

    def is_admin_token(self, token: str) -> bool:
        return admin_token_matches(self._admin_digest, token)

    async def authenticate(self, authorization: str | None, *, on_loopback: bool = True,
                           address: str | None = None, stale_ok: bool = False) -> Principal:
        """The caller, or a GatewayError: 401 bad key, 403 open mode off loopback, 429 too many
        failed attempts from `address` (the client's), 503 registry down. `stale_ok`: with the registry
        down, a key it vouched for within stale_s is served all the same (for calls that store nothing)."""
        token = bearer_token(authorization)
        self._refuse_while_throttled(token, address)
        if self.is_admin_token(token):
            return ADMIN
        if admin_token_matches(self._readonly_admin_digest, token):
            return READONLY_ADMIN
        if self.registry is not None and looks_like_provisioning_token(token):
            try:
                return await self._principal_for_provisioning_token(self.registry, token)
            except GatewayError as e:
                if e.status == 401:
                    self._failed(address, e.code)
                raise
        if self.mode == "open":
            if not on_loopback:
                raise GatewayError(
                    403, 'auth_mode "open" serves loopback connections only; set INFERROUTE_AUTH_MODE=keys '
                         "to serve other hosts", error_type="permission_error", code="open_mode_loopback_only")
            return Principal(tenant_id=tenant_id_for_key(token))
        try:
            return await self._principal_for_key(token, address, stale_ok=stale_ok)
        except GatewayError as e:
            if e.status == 401:
                self._failed(address, e.code)
            raise

    def authorize_scrape(self, authorization: str | None, *, address: str | None = None) -> None:
        """GET /metrics: the metrics token or the admin token, else 401 (429 while `address` is throttled).

        A tenant key is not enough: the metrics carry every tenant's spend.
        """
        token = bearer_token(authorization)
        self._refuse_while_throttled(token, address)
        if self.is_admin_token(token) or admin_token_matches(self._metrics_digest, token):
            return
        self._failed(address, "invalid_metrics_token")
        raise _unauthorized("GET /metrics needs the metrics token (INFERROUTE_METRICS_TOKEN) or the admin token "
                            "as 'Authorization: Bearer ...'", "invalid_api_key")

    def is_operator(self, authorization: str | None, *, address: str | None = None) -> bool:
        """Whether the bearer is the admin token, on a surface anyone may call (/v1/health).

        Such a surface answers everyone, so a wrong token there is a failed
        attempt like any other, and while `address` is throttled none is checked.
        """
        token = bearer_token(authorization)
        if not token or looks_like_api_key(token) or self._throttle.retry_after(address) is not None:
            return False
        if self.is_admin_token(token):
            return True
        self._failed(address, "invalid_admin_token")
        return False

    def _refuse_while_throttled(self, token: str, address: str | None) -> None:
        if looks_like_api_key(token):
            return  # 256 random bits: guessing one needs no throttle, and a real one keeps working
        wait = self._throttle.retry_after(address)
        if wait is not None:
            auth_failures_total.labels(reason="throttled").inc()
            raise GatewayError(429, f"Too many failed authentications from this address; try again in {wait} s",
                               error_type="rate_limit_error", code="too_many_failed_authentications",
                               headers={"Retry-After": str(wait)})

    def _failed(self, address: str | None, reason: str | None) -> None:
        auth_failures_total.labels(reason=reason or "unknown").inc()
        self._throttle.failed(address)

    def forget(self, key_hash: str | None = None) -> None:
        """Drop cached lookups (one key or token, or all) so a revocation or policy change applies at once here.

        Which hashes exist (_known_keys) is kept: it says nothing a revocation
        or a plan changes, only that the store need not be shielded from them.
        A lookup under way is let go too: a call after this one starts its
        own, and the older one's answer, possibly read before the change, is
        not cached. Dropping them all (a plan change) only ends the entries'
        freshness: during an outage they still say which keys exist. Dropping
        one (a revocation) removes it: that key is never served stale here.
        """
        if key_hash is None:
            self._cache = {known: replace(entry, fresh_until=-math.inf) for known, entry in self._cache.items()}
            self._token_cache.clear()
            self._unknown_cache.clear()
            self._in_flight.clear()
        else:
            self._cache.pop(key_hash, None)
            self._token_cache.pop(key_hash, None)
            self._unknown_cache.pop(key_hash, None)
            self._in_flight.pop(key_hash, None)

    def _reserve_store_lookup(self, key_hash: str, address: str | None) -> bool:
        """Count a store lookup for a key not known to exist, or a 429 when `address` has used up its window.

        Whether one was counted, so the caller gives it back when the key
        exists. Counted here, before the lookup is awaited: counted after it,
        every key of a concurrent batch passed the check (500 sent at once were
        500 lookups against a limit of 5).
        """
        if key_hash in self._known_keys:
            return False  # a key that exists (or did): never held back for its neighbours' guesses
        wait = self._unknown_keys.retry_after(address)
        if wait is not None:
            # A key issued since the keys were last read passes after the next read, not after the whole window.
            wait = min(wait, math.ceil(KNOWN_KEYS_REFRESH_S))
            auth_failures_total.labels(reason="unknown_keys_throttled").inc()
            raise GatewayError(429, f"Too many unknown API keys from this address; try again in {wait} s",
                               error_type="rate_limit_error", code="too_many_unknown_keys",
                               headers={"Retry-After": str(wait)})
        self._unknown_keys.failed(address)
        return True

    async def learn_known_keys(self) -> int:
        """Read which keys exist from the store, so none of them is held back as unknown. How many were read.

        Run at the start (app/main.py) and by _know_before_refusing().
        Raises KeyStoreError while the store is away.
        """
        if self.registry is None:
            return 0
        self._known_keys_asked_at = self._clock()
        hashes = await self.registry.known_key_hashes(self._max_known)
        if len(hashes) >= self._max_known:
            logger.warning("The registry holds %d active keys or more, the most kept in memory: an older key's first "
                           "use on this instance can be refused (429) while made-up keys flood in from its address",
                           self._max_known)
        for key_hash in hashes:
            if len(self._known_keys) >= self._max_known:
                break  # never in place of a key that was seen in use
            self._known_keys.setdefault(key_hash)
        return len(hashes)

    async def _know_before_refusing(self, key_hash: str, address: str | None) -> None:
        """Before a key is held back for its neighbours' guesses: whether the store knows it, asked for all at once.

        One query every KNOWN_KEYS_REFRESH_S, however many made-up keys come
        in, where a lookup for each is what the throttle exists to prevent.
        """
        if key_hash in self._known_keys or self._unknown_keys.retry_after(address) is None:
            return
        if self._learning is None or self._learning.done():
            if self._clock() - self._known_keys_asked_at < KNOWN_KEYS_REFRESH_S:
                return
            self._learning = asyncio.create_task(self.learn_known_keys())
            self._learning.add_done_callback(lambda done: done.cancelled() or done.exception())
        # Waited for, not awaited: see _lookup. A store that is away leaves the key held back, as before.
        await asyncio.wait({self._learning}, timeout=STORE_PATIENCE_S)

    async def _principal_for_key(self, token: str, address: str | None = None, *,
                                 stale_ok: bool = False) -> Principal:
        if not token:
            raise _unauthorized("Missing API key: send it as 'Authorization: Bearer ir_...'", "missing_api_key")
        if not looks_like_api_key(token):
            raise _unauthorized("Invalid API key", "invalid_api_key")
        record, policy = await self._lookup(hash_api_key(token), address, stale_ok=stale_ok)
        if record is None:
            raise _unauthorized("Invalid API key", "invalid_api_key")
        if record.is_revoked:
            raise _unauthorized("This API key has been revoked", "invalid_api_key")
        # Checked on every request, not when the lookup was cached: a key
        # expires on the second, whatever the cache holds.
        if record.is_expired(self._now()):
            raise _unauthorized("This API key has expired", "invalid_api_key")
        return Principal(
            tenant_id=tenant_id_for_name(record.tenant),
            tenant=record.tenant,
            key_id=record.key_id,
            tenant_limits=policy.limits if policy else Limits(),
            key_limits=record.limits,
            allowed_models=record.allowed_models,
            scopes=frozenset(record.scopes) if record.scopes is not None else None,
        )

    async def _principal_for_provisioning_token(self, registry: KeyRegistry, token: str) -> Principal:
        token_hash = hash_api_key(token)
        now = self._clock()
        cached = self._token_cache.get(token_hash)
        if cached and cached[0] > now:
            record = cached[1]
        else:
            try:
                record = await registry.lookup_provisioning_token(token_hash)
            except KeyStoreError as e:
                logger.error("Key registry unavailable, refusing the request: %s", e)
                raise GatewayError(503, "The key registry is unavailable; try again shortly",
                                   error_type="server_error", code="key_registry_unavailable") from None
            if len(self._token_cache) >= self._max_cached:
                self._token_cache.pop(next(iter(self._token_cache)))
            self._token_cache[token_hash] = (now + self._cache_ttl_s, record)
        if record is None or not record.is_active(self._now()):
            raise _unauthorized("Invalid, revoked or expired provisioning token", "invalid_api_key")
        return provisioner_principal(record)

    async def _lookup(self, key_hash: str, address: str | None = None, *,
                      stale_ok: bool = False) -> tuple[KeyRecord | None, TenantPolicy | None]:
        now = self._clock()
        cached = self._cache.get(key_hash)
        if cached and cached.fresh_until > now:
            return cached.record, cached.policy
        stale = cached if stale_ok and cached and now - cached.asked_at < self._stale_s else None
        if stale and now < self._store_away_until:
            return stale.record, stale.policy
        if self._unknown_cache.get(key_hash, 0.0) > now:
            # Answered without the store: neither counted nor refused, so a
            # stale key retried costs its address one lookup per TTL, not one per try.
            return None, None
        await self._know_before_refusing(key_hash, address)
        lookup = self._in_flight.get(key_hash)
        if lookup is None:
            # One reservation per store lookup, not per call; kept when the store fails: it was asked all the same.
            reserved = self._reserve_store_lookup(key_hash, address)
            lookup = asyncio.create_task(self._look_up_in_store(key_hash, address, reserved, now))
            self._in_flight[key_hash] = lookup
            lookup.add_done_callback(lambda done: self._lookup_finished(key_hash, done))
        # Waited for, not awaited: a caller that goes away (a client disconnect)
        # does not cancel the lookup the other callers of this key are waiting
        # on. Not asyncio.shield: from Python 3.14 it logs the failure of a
        # lookup whose caller left as an unhandled error, one per caller.
        await asyncio.wait({lookup}, timeout=STORE_PATIENCE_S if stale else None)
        if stale and key_hash not in self._cache:
            stale = None  # revoked here while the store was asked
        if stale and not lookup.done():
            self._store_is_away(f"no answer within {STORE_PATIENCE_S:g} s")
            return stale.record, stale.policy  # the lookup goes on, and is cached when it ends
        await asyncio.wait({lookup})  # for a key revoked here meanwhile: the store's own answer, however late
        try:
            return lookup.result()
        except GatewayError:  # the 503 of a registry that cannot be asked
            if stale:
                return stale.record, stale.policy
            raise

    def _store_is_away(self, why: object) -> None:
        if self._store_away_until == -math.inf:  # it answered until now: said once per outage
            logger.warning("Key registry unavailable (%s): keys it vouched for in the last %.0f s go on working for "
                           "model calls", why, self._stale_s)
        self._store_away_until = self._clock() + STORE_RETRY_S

    def _lookup_finished(self, key_hash: str, lookup: asyncio.Task) -> None:
        if self._in_flight.get(key_hash) is lookup:
            del self._in_flight[key_hash]
        if not lookup.cancelled():
            lookup.exception()  # retrieved, so a lookup every caller left is not logged as an unseen error

    async def _look_up_in_store(self, key_hash: str, address: str | None, reserved: bool,
                                now: float) -> tuple[KeyRecord | None, TenantPolicy | None]:
        try:
            record = await self.registry.lookup(key_hash)
            policy = await self.registry.tenant_policy(record.tenant) if record and not record.is_revoked else None
        except KeyStoreError as e:
            # Fail closed: a registry we cannot read must not let callers through.
            logger.error("Key registry unavailable, refusing keys it has not vouched for lately: %s", e)
            self._store_is_away(type(e).__name__)
            raise GatewayError(503, "The key registry is unavailable; try again shortly",
                               error_type="server_error", code="key_registry_unavailable") from None
        self._store_away_until = -math.inf
        if record is None or record.is_revoked:
            # The store has ended this key (its tenant deleted, or the key revoked, perhaps elsewhere). What it said
            # before must not serve the key again once the store cannot be asked.
            self._cache.pop(key_hash, None)
        # Unknown keys are cached too: an issued key is fresh randomness, so a
        # key that is unknown now cannot become valid later.
        if record is None:
            self._known_keys.pop(key_hash, None)
            self._remember_unknown(key_hash, now + self._cache_ttl_s)
        else:
            if reserved:
                self._unknown_keys.give_back(address)
            self._remember_known(key_hash)
            if self._in_flight.get(key_hash) is asyncio.current_task():  # else forget() ran while it was under way
                self._remember(key_hash, _CachedKey(now, now + self._cache_ttl_s, record, policy))
        return record, policy

    def _remember_known(self, key_hash: str) -> None:
        self._known_keys.pop(key_hash, None)  # re-added last: the most recently seen
        if len(self._known_keys) >= self._max_known:
            self._known_keys.pop(next(iter(self._known_keys)))  # the longest unseen
        self._known_keys[key_hash] = None

    def _remember_unknown(self, key_hash: str, until: float) -> None:
        if key_hash not in self._unknown_cache and len(self._unknown_cache) >= self._max_unknown_cached:
            self._unknown_cache.pop(next(iter(self._unknown_cache)))  # the oldest entry
        self._unknown_cache[key_hash] = until

    def _remember(self, key_hash: str, entry: _CachedKey) -> None:
        self._cache.pop(key_hash, None)
        if len(self._cache) >= self._max_cached:
            self._cache.pop(next(iter(self._cache)))  # the oldest entry
        self._cache[key_hash] = entry
