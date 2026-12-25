"""Turn a request's Authorization header into a Principal: who is calling, with which limits.

auth_mode "keys" (the default): the bearer must be an ir_ key in the registry
and not revoked; anything else is a 401 in OpenAI's error shape. The tenant
is the one the registry assigns the key to.

auth_mode "open": every caller is trusted and the tenant is derived from
whatever bearer arrives, as before keys existed. It is for local development,
so it serves loopback connections only.

In both modes the admin token, when configured, authenticates the operator.
The raw key never leaves this module: a Principal carries the opaque tenant
ID and the key's public key_id, nothing that could be replayed.

Failed authentications are counted per client address (FailedAuthThrottle),
so the admin and metrics tokens cannot be guessed at the gateway's speed.
"""
import hashlib
import hmac
import ipaddress
import logging
import math
import time
from dataclasses import dataclass, field
from typing import Callable

from app.auth.keys import KeyRecord, Limits, TenantPolicy, hash_api_key, looks_like_api_key, model_allowed
from app.auth.registry import KeyRegistry
from app.auth.store import KeyStoreError
from app.core.config import settings
from app.gateway.errors import GatewayError
from app.gateway.tenancy import tenant_id_for_key, tenant_id_for_name
from app.observability.metrics import auth_failures_total

logger = logging.getLogger("inferroute")

ADMIN_TENANT_ID = "admin"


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

    def may_use_model(self, model: str) -> bool:
        return model_allowed(self.allowed_models, model)


ADMIN = Principal(tenant_id=ADMIN_TENANT_ID, is_admin=True)


def default_tenant_limits() -> Limits:
    """The gateway-wide settings: what a tenant gets for every limit its plan leaves unset."""
    return Limits(
        daily_tokens=settings.quota_daily_token_limit,
        monthly_tokens=settings.quota_monthly_token_limit,
        daily_usd=settings.budget_default_daily_usd,
        monthly_usd=settings.budget_default_monthly_usd,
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
    than as many as the gateway can answer. ir_ keys carry 128 random bits
    and need no throttle, so a valid key from the same address (a NAT, a load
    balancer) keeps working while a guesser behind it is held back. An IPv6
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
        cache_ttl_s: float = 30.0,
        max_cached: int = 10_000,
        throttle: FailedAuthThrottle | None = None,
        clock: Callable[[], float] = time.monotonic,
    ):
        if mode not in ("keys", "open"):
            raise ValueError(f"unknown auth_mode {mode!r}")
        if mode == "keys" and registry is None:
            raise ValueError('auth_mode "keys" needs a key registry')
        self.mode = mode
        self.registry = registry
        self._admin_digest = token_digest(admin_token) if admin_token else None
        self._metrics_digest = token_digest(metrics_token) if metrics_token else None
        self._throttle = throttle or FailedAuthThrottle(clock=clock)
        self._cache_ttl_s = cache_ttl_s
        self._max_cached = max_cached
        self._clock = clock
        # key hash -> (expires_at, record or None for "unknown", the tenant's policy)
        self._cache: dict[str, tuple[float, KeyRecord | None, TenantPolicy | None]] = {}

    @property
    def admin_enabled(self) -> bool:
        return self._admin_digest is not None

    def is_admin_token(self, token: str) -> bool:
        return admin_token_matches(self._admin_digest, token)

    async def authenticate(self, authorization: str | None, *, on_loopback: bool = True,
                           address: str | None = None) -> Principal:
        """The caller, or a GatewayError: 401 bad key, 403 open mode off loopback, 429 too many
        failed attempts from `address` (the client's), 503 registry down."""
        token = bearer_token(authorization)
        self._refuse_while_throttled(token, address)
        if self.is_admin_token(token):
            return ADMIN
        if self.mode == "open":
            if not on_loopback:
                raise GatewayError(
                    403, 'auth_mode "open" serves loopback connections only; set INFERROUTE_AUTH_MODE=keys '
                         "to serve other hosts", error_type="permission_error", code="open_mode_loopback_only")
            return Principal(tenant_id=tenant_id_for_key(token))
        try:
            return await self._principal_for_key(token)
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
            return  # 128 random bits: guessing one needs no throttle, and a real one keeps working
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
        """Drop cached lookups (one key, or all) so a revocation or policy change applies at once here."""
        if key_hash is None:
            self._cache.clear()
        else:
            self._cache.pop(key_hash, None)

    async def _principal_for_key(self, token: str) -> Principal:
        if not token:
            raise _unauthorized("Missing API key: send it as 'Authorization: Bearer ir_...'", "missing_api_key")
        if not looks_like_api_key(token):
            raise _unauthorized("Invalid API key", "invalid_api_key")
        record, policy = await self._lookup(hash_api_key(token))
        if record is None:
            raise _unauthorized("Invalid API key", "invalid_api_key")
        if record.is_revoked:
            raise _unauthorized("This API key has been revoked", "invalid_api_key")
        return Principal(
            tenant_id=tenant_id_for_name(record.tenant),
            tenant=record.tenant,
            key_id=record.key_id,
            tenant_limits=policy.limits if policy else Limits(),
            key_limits=record.limits,
            allowed_models=record.allowed_models,
        )

    async def _lookup(self, key_hash: str) -> tuple[KeyRecord | None, TenantPolicy | None]:
        now = self._clock()
        cached = self._cache.get(key_hash)
        if cached and cached[0] > now:
            return cached[1], cached[2]
        try:
            record = await self.registry.lookup(key_hash)
            policy = await self.registry.tenant_policy(record.tenant) if record and not record.is_revoked else None
        except KeyStoreError as e:
            # Fail closed: a registry we cannot read must not let callers through.
            logger.error("Key registry unavailable, refusing the request: %s", e)
            raise GatewayError(503, "The key registry is unavailable; try again shortly",
                               error_type="server_error", code="key_registry_unavailable") from None
        # Unknown keys are cached too: an issued key is fresh randomness, so a
        # key that is unknown now cannot become valid later.
        self._remember(key_hash, (now + self._cache_ttl_s, record, policy))
        return record, policy

    def _remember(self, key_hash: str, entry: tuple) -> None:
        if len(self._cache) >= self._max_cached:
            self._cache.pop(next(iter(self._cache)))  # the oldest entry
        self._cache[key_hash] = entry
