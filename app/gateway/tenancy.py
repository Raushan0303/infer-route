"""API key -> opaque tenant ID.

The raw API key must never leave the auth layer. Everything downstream
(Prometheus labels, trace attributes, logs, Redis keys, the usage table,
headers sent to providers) sees only the tenant ID derived here.

The ID is a keyed hash (HMAC-SHA256), not a plain hash: with a plain
SHA-256, anyone who can read a metric label could test guessed keys
offline. With HMAC they also need the server secret.

Same key -> same tenant ID, so per-tenant rate limits, quotas and caches
keep working. Changing `tenant_id_secret` re-keys every tenant (their
counters and cache entries start fresh), so set it once per deployment.

Two sources, one ID format:
- auth_mode "open": the tenant is whatever bearer string arrives
  (tenant_id_for_key), as before the key registry existed.
- auth_mode "keys": the tenant is the one the key registry assigns the key
  to (tenant_id_for_name), so every key of a tenant shares its counters.
"""

import hashlib
import hmac

from app.core.config import settings

ANONYMOUS = "anonymous"
TENANT_PREFIX = "t_"
_ID_HEX_CHARS = 16  # 64 bits: no realistic collisions at gateway tenant counts
# Domain separation: no open-mode bearer string may land on a named tenant's
# counters, budgets and caches. A NUL byte cannot appear in an HTTP header,
# so no bearer string starts with this prefix.
_NAME_DOMAIN = b"tenant-name\x00"


def _opaque(message: bytes, secret: str | None) -> str:
    key = (secret if secret is not None else settings.tenant_id_secret).encode()
    digest = hmac.new(key, message, hashlib.sha256).hexdigest()
    return TENANT_PREFIX + digest[:_ID_HEX_CHARS]


def tenant_id_for_key(api_key: str, secret: str | None = None) -> str:
    """Return the opaque tenant ID for an API key."""
    if not api_key:
        return ANONYMOUS
    return _opaque(api_key.encode(), secret)


def tenant_id_for_name(tenant: str, secret: str | None = None) -> str:
    """Return the opaque tenant ID for a tenant named in the key registry."""
    return _opaque(_NAME_DOMAIN + tenant.encode(), secret)
