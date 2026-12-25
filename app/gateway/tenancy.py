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
"""

import hashlib
import hmac

from app.core.config import settings

ANONYMOUS = "anonymous"
TENANT_PREFIX = "t_"
_ID_HEX_CHARS = 16  # 64 bits: no realistic collisions at gateway tenant counts


def tenant_id_for_key(api_key: str, secret: str | None = None) -> str:
    """Return the opaque tenant ID for an API key."""
    if not api_key:
        return ANONYMOUS
    key = (secret if secret is not None else settings.tenant_id_secret).encode()
    digest = hmac.new(key, api_key.encode(), hashlib.sha256).hexdigest()
    return TENANT_PREFIX + digest[:_ID_HEX_CHARS]
