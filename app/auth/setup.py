"""Building the authenticator from settings, and refusing configurations that are unsafe to serve."""
import asyncio
import logging
import os
from pathlib import Path

from app.auth.authenticator import Authenticator, FailedAuthThrottle, is_loopback_host
from app.auth.keys import utc_now
from app.auth.registry import KeyRegistry
from app.auth.store import JsonFileKeyStore, KeyFileContents, build_key_store
from app.core.config import check_setting_names, settings as default_settings

logger = logging.getLogger("inferroute")

_SHORT_SECRET = 32
_DEFAULT_TENANT_SECRET = "dev-only-change-me"


class UnsafeAuthConfig(RuntimeError):
    """A configuration the gateway refuses to start with."""


def check_auth_settings(settings=default_settings) -> None:
    """Refuse configurations that are unsafe to serve; warn about weaker choices.

    Every entry point runs it before it binds (server.py, app/serve.py) and
    the lifespan runs it first, so the settings' names and the state checks
    are here too.
    """
    check_setting_names(settings)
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
    elif len(settings.tenant_id_secret) < _SHORT_SECRET:
        _check_short_tenant_secret(settings)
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
    if settings.metrics_token:
        # It reads every tenant's spend, and a scrape guesses at the gateway's speed like any bearer.
        _refuse_short_token("INFERROUTE_METRICS_TOKEN", settings.metrics_token)
    if settings.trusted_proxies == "*":
        logger.warning("INFERROUTE_TRUSTED_PROXIES is \"*\": whoever connects names its own address in "
                       "X-Forwarded-For, so the limits on failed authentications hold only if nothing but your proxy "
                       "can reach this port")
    _check_durable_state(settings)


def _refuse_short_token(name: str, value: str) -> None:
    if len(value) < _SHORT_SECRET:
        raise UnsafeAuthConfig(
            f"{name} is shorter than {_SHORT_SECRET} characters, short enough to guess: "
            "set a long random value (e.g. `python -c \"import secrets; print(secrets.token_urlsafe(48))\"`)")


def _check_short_tenant_secret(settings) -> None:
    """Refuse a tenant secret one could guess, unless the operator says that keys were already issued under it (RUN5-5).

    An empty one (a blank line in a settings file) was taken in silence, and
    setting the real one later starts every tenant afresh. So the way out
    for a deployment that runs with a short one is not a new secret.
    """
    what = "empty" if not settings.tenant_id_secret else f"shorter than {_SHORT_SECRET} characters"
    if not settings.tenant_id_secret_allow_short:
        raise UnsafeAuthConfig(
            f"INFERROUTE_TENANT_ID_SECRET is {what}: whoever guesses it can match tenant names to the IDs in metrics "
            "and logs. No keys issued yet: set a long random value (e.g. `python -c \"import secrets; "
            "print(secrets.token_urlsafe(48))\"`). Keys already issued under it: do not change it, which would start "
            "every tenant's budget and usage afresh; set INFERROUTE_TENANT_ID_SECRET_ALLOW_SHORT=true "
            "(OPERATIONS.md, \"The tenant secret\")")
    logger.warning("INFERROUTE_TENANT_ID_SECRET is %s, and INFERROUTE_TENANT_ID_SECRET_ALLOW_SHORT keeps it: tenant IDs "
                   "can be worked out from tenant names. That opens no account, and changing it would start every "
                   "tenant afresh", what)


def _check_durable_state(settings) -> None:
    """Off loopback the gateway serves others, so what it must keep may not live where only this host sees it (OP-04).

    The JSON key store is one file on one host: a key revoked through
    another instance kept working on this one for ever, and a new container
    started with no keys. A relative outbox path lands in whatever directory
    the process started in, which a container's restart throws away with
    the usage rows waiting there.
    """
    if is_loopback_host(settings.gateway_host):
        return
    if settings.key_store == "json":
        raise UnsafeAuthConfig(
            f"INFERROUTE_KEY_STORE=json keeps the keys in a file on this host, and the gateway serves "
            f"{settings.gateway_host!r}: another instance never sees a key revoked here, and a new container starts "
            "with none. Set INFERROUTE_KEY_STORE=postgres and issue the keys there (`python -m app.admin`), or bind "
            "127.0.0.1")
    if not os.path.isabs(settings.usage_outbox_path):
        raise UnsafeAuthConfig(
            f"INFERROUTE_USAGE_OUTBOX_PATH is {settings.usage_outbox_path!r}, a relative path: the usage rows waiting "
            "for Postgres would sit in whichever directory the process started in. Give an absolute path on a "
            "volume that outlives the container (the image uses /var/lib/inferroute/usage_outbox.jsonl)")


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


async def warn_of_keys_only_in_the_key_file(registry: KeyRegistry, settings=default_settings) -> int:
    """With the Postgres store, warn when the JSON key file holds active keys Postgres lacks: how many.

    An earlier image kept its keys in that file, on its volume. With
    INFERROUTE_KEY_STORE=postgres they are not looked up there, so each of
    their callers gets a 401, which a client does not retry; this names the
    file and the command that copies them over. Run in the background (it
    asks Postgres once per key): it never stops the start.
    """
    if settings.key_store != "postgres":
        return 0
    path = Path(settings.key_store_path)
    try:
        contents = await asyncio.to_thread(_key_file_contents, path)
        if contents is None:
            return 0
        # Active, as the authenticator judges it: an expired key's caller gets 401 whichever store holds it,
        # so counting it overstated who is affected and kept the warning on after every live key was copied.
        now = utc_now()
        missing = [r for r in contents.keys
                   if r.is_active(now) and await registry.store.find_by_hash(r.key_hash) is None]
    except Exception as e:
        logger.warning("Could not compare the key file %s with the Postgres key store (%s: %s)", path,
                       type(e).__name__, e)
        return 0
    if missing:
        logger.warning("%d active keys in %s are not in Postgres, where INFERROUTE_KEY_STORE=postgres looks them "
                       "up: their callers get 401. Copy them with `python -m app.admin keys import-json %s`",
                       len(missing), path, path)
    return len(missing)


def _key_file_contents(path: Path) -> KeyFileContents | None:
    """What the key file holds; None when there is no file."""
    return JsonFileKeyStore(path).contents() if path.is_file() else None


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
        stale_s=settings.key_cache_stale_s,
        throttle=FailedAuthThrottle(settings.auth_failure_limit, settings.auth_failure_window_s),
        unknown_key_throttle=FailedAuthThrottle(settings.unknown_key_limit, settings.auth_failure_window_s),
    )
