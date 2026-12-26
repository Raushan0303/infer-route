"""Building the authenticator from settings, and refusing configurations that are unsafe to serve."""
import logging

from app.auth.authenticator import Authenticator, FailedAuthThrottle, is_loopback_host
from app.auth.registry import KeyRegistry
from app.auth.store import build_key_store
from app.core.config import settings as default_settings

logger = logging.getLogger("inferroute")

_SHORT_ADMIN_TOKEN = 32
_DEFAULT_TENANT_SECRET = "dev-only-change-me"


class UnsafeAuthConfig(RuntimeError):
    """A configuration the gateway refuses to start with."""


def check_auth_settings(settings=default_settings) -> None:
    """Refuse configurations that are unsafe to serve; warn about weaker choices."""
    if settings.auth_mode == "open":
        _check_open_mode(settings)
    elif settings.tenant_id_secret == _DEFAULT_TENANT_SECRET:
        # Refused, not warned about: setting the real secret later re-keys
        # every tenant, so a capped tenant's spend so far stops counting. The
        # default is in the source, so with it anyone can also match tenant
        # names to the opaque IDs in metrics and logs.
        raise UnsafeAuthConfig(
            "INFERROUTE_TENANT_ID_SECRET is the development default, and auth_mode \"keys\" refuses it. Set a "
            "long random value (e.g. `python -c \"import secrets; print(secrets.token_urlsafe(48))\"`) before "
            "issuing keys, and never change it afterwards: budgets, quotas and usage are keyed by the tenant IDs "
            "it derives")
    if not settings.admin_token:
        logger.info("No INFERROUTE_ADMIN_TOKEN: the admin surfaces (keys, promote, MCP and routing-config "
                    "writes) refuse every request")
    else:
        _refuse_short_token("INFERROUTE_ADMIN_TOKEN", settings.admin_token)
    readonly = settings.admin_readonly_token
    if readonly:
        if not settings.admin_token:
            raise UnsafeAuthConfig("INFERROUTE_ADMIN_READONLY_TOKEN is set without INFERROUTE_ADMIN_TOKEN, which "
                                   "turns every admin surface off, the read-only admin's included: set the admin "
                                   "token too, or unset the read-only one")
        _refuse_short_token("INFERROUTE_ADMIN_READONLY_TOKEN", readonly)
        if readonly == settings.admin_token:
            # The admin token is checked first, so the "read-only" token would change everything.
            raise UnsafeAuthConfig("INFERROUTE_ADMIN_READONLY_TOKEN is the admin token: give it a value of its own")


def _refuse_short_token(name: str, value: str) -> None:
    if len(value) < _SHORT_ADMIN_TOKEN:
        raise UnsafeAuthConfig(
            f"{name} is shorter than {_SHORT_ADMIN_TOKEN} characters, short enough to guess: "
            "set a long random value (e.g. `python -c \"import secrets; print(secrets.token_urlsafe(48))\"`)")


def _check_open_mode(settings) -> None:
    if not is_loopback_host(settings.gateway_host):
        raise UnsafeAuthConfig(
            f'auth_mode "open" trusts every caller, so it is refused on {settings.gateway_host!r}: '
            "bind 127.0.0.1, or set INFERROUTE_AUTH_MODE=keys and issue keys with "
            "`python -m app.admin keys create`")
    if "*" in (origin.strip() for origin in settings.cors_allow_origins.split(",")):
        raise UnsafeAuthConfig(
            'auth_mode "open" with INFERROUTE_CORS_ALLOW_ORIGINS="*" would let any web page you visit call the '
            "gateway and spend its provider keys: list the origins of your own pages instead")
    logger.warning('auth_mode "open": every caller is trusted and spends this gateway\'s provider keys, so only '
                   "callers on this machine are served. For local development only.")


def build_key_registry(settings=default_settings, database=None) -> KeyRegistry:
    return KeyRegistry(build_key_store(settings, database))


def build_authenticator(settings=default_settings, registry: KeyRegistry | None = None) -> Authenticator:
    if registry is None and settings.auth_mode == "keys":
        registry = build_key_registry(settings)
    return Authenticator(
        mode=settings.auth_mode,
        registry=registry,
        admin_token=settings.admin_token,
        metrics_token=settings.metrics_token,
        readonly_admin_token=settings.admin_readonly_token,
        cache_ttl_s=settings.key_cache_ttl_s,
        throttle=FailedAuthThrottle(settings.auth_failure_limit, settings.auth_failure_window_s),
        unknown_key_throttle=FailedAuthThrottle(settings.unknown_key_limit, settings.auth_failure_window_s),
    )
