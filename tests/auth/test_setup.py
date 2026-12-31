"""Safe defaults, and the configurations the gateway refuses to start with."""
import asyncio
import logging
import runpy
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest
import uvicorn

from app.auth.setup import UnsafeAuthConfig, build_authenticator, check_auth_settings
from app.core.config import Settings, settings

SERVER_PY = Path(__file__).resolve().parents[2] / "server.py"


def config(**overrides):
    values = dict(auth_mode="keys", gateway_host="127.0.0.1", tenant_id_secret="s" * 40, tenant_id_secret_allow_short=False,
                  admin_token="x" * 40, metrics_token="", admin_readonly_token="", key_store="json", key_store_path="/nonexistent/keys.json",
                  key_cache_ttl_s=30.0, cors_allow_origins="", auth_failure_limit=20, auth_failure_window_s=60.0,
                  unknown_key_limit=300, key_cache_stale_s=600.0, trusted_proxies="",
                  usage_outbox_path=".inferroute/usage_outbox.jsonl")
    return SimpleNamespace(**{**values, **overrides})


def test_the_defaults_are_keys_mode_on_loopback(monkeypatch):
    # Read the class defaults, not the test process's environment (conftest runs open).
    for name in ("INFERROUTE_AUTH_MODE", "INFERROUTE_GATEWAY_HOST", "INFERROUTE_ADMIN_TOKEN",
                 "INFERROUTE_CORS_ALLOW_ORIGINS", "INFERROUTE_BUDGET_ENABLED"):
        monkeypatch.delenv(name, raising=False)
    defaults = Settings(_env_file=None)
    assert defaults.auth_mode == "keys"
    assert defaults.gateway_host == "127.0.0.1"
    assert defaults.admin_token == "" and defaults.cors_allow_origins == ""
    assert defaults.budget_enabled is True


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "192.168.1.20", "gateway.internal"])
def test_open_mode_is_refused_off_loopback(host):
    with pytest.raises(UnsafeAuthConfig, match="refused"):
        check_auth_settings(config(auth_mode="open", gateway_host=host))


def test_open_mode_on_loopback_starts_with_a_warning(caplog):
    caplog.set_level(logging.WARNING, logger="inferroute")
    check_auth_settings(config(auth_mode="open"))
    assert 'auth_mode "open"' in caplog.text and "every caller is trusted" in caplog.text


def test_keys_mode_on_any_host_starts():
    # Changed on purpose: off loopback, with what must persist off this host's working directory (OP-04).
    check_auth_settings(config(gateway_host="0.0.0.0", key_store="postgres",
                               usage_outbox_path="/var/lib/inferroute/usage_outbox.jsonl"))  # no UnsafeAuthConfig


@pytest.fixture
def open_on_a_public_host(monkeypatch):
    monkeypatch.setattr(settings, "auth_mode", "open")
    monkeypatch.setattr(settings, "gateway_host", "0.0.0.0")


def test_server_py_refuses_before_it_binds(open_on_a_public_host, monkeypatch):
    started = []
    monkeypatch.setattr(uvicorn, "run", lambda *args, **kwargs: started.append(kwargs))
    with pytest.raises(UnsafeAuthConfig):
        runpy.run_path(str(SERVER_PY), run_name="__main__")
    assert started == []


@pytest.mark.asyncio
async def test_the_app_refuses_however_it_is_launched(open_on_a_public_host):
    # "uvicorn app.main:app" never runs server.py, so the lifespan checks
    # again, first, before it opens any connection.
    from app.main import app, lifespan

    with pytest.raises(UnsafeAuthConfig):
        async with lifespan(app):
            pass


# Changed on purpose: both were warnings. A default tenant secret set right
# later re-keys every tenant (budgets, quotas and usage start afresh), and a
# short admin token can be guessed online.
@pytest.mark.parametrize("overrides,message", [
    ({"tenant_id_secret": "dev-only-change-me"}, "INFERROUTE_TENANT_ID_SECRET is the development default"),
    ({"admin_token": "short"}, "shorter than 32"),
    ({"auth_mode": "open", "admin_token": "hunter22"}, "shorter than 32"),
    ({"auth_mode": "open", "cors_allow_origins": "https://app.example, *"}, "any web page"),
    ({"admin_readonly_token": "short"}, "INFERROUTE_ADMIN_READONLY_TOKEN is shorter than 32"),
    ({"admin_readonly_token": "x" * 40}, "INFERROUTE_ADMIN_READONLY_TOKEN is the admin token"),
    # It read every /v1/admin route while /v1/experiments said admin_disabled and startup said both were off.
    ({"admin_token": "", "admin_readonly_token": "r" * 40}, "without INFERROUTE_ADMIN_TOKEN"),
])
def test_unsafe_secrets_and_origins_are_refused(overrides, message):
    with pytest.raises(UnsafeAuthConfig, match=message):
        check_auth_settings(config(**overrides))


def test_open_mode_may_keep_the_development_tenant_secret():
    check_auth_settings(config(auth_mode="open", tenant_id_secret="dev-only-change-me"))


# An empty one, a blank line in a settings file, was taken in silence, and tenant IDs could be worked out from names (RUN5-5).
@pytest.mark.parametrize("secret, what", [("", "is empty"), ("s" * 31, "shorter than 32")])
def test_an_empty_or_short_tenant_secret_is_refused_and_the_message_says_how_to_keep_one_in_use(secret, what):
    with pytest.raises(UnsafeAuthConfig, match=what) as refused:
        check_auth_settings(config(tenant_id_secret=secret))
    text = str(refused.value)
    # Told only "set a long one", an operator with tenants would start every budget afresh.
    assert "INFERROUTE_TENANT_ID_SECRET_ALLOW_SHORT=true" in text and "do not change it" in text
    assert not secret or secret not in text


def test_a_tenant_secret_of_32_characters_is_taken_without_a_word(caplog):
    check_auth_settings(config(tenant_id_secret="s" * 32))
    assert "TENANT_ID_SECRET" not in caplog.text


@pytest.mark.parametrize("secret", ["", "sk-31"])
def test_a_deployment_that_issued_keys_under_a_short_one_keeps_its_tenants_ids_and_is_warned(secret, caplog):
    check_auth_settings(config(tenant_id_secret=secret, tenant_id_secret_allow_short=True))
    assert "INFERROUTE_TENANT_ID_SECRET_ALLOW_SHORT keeps it" in caplog.text
    assert not secret or secret not in caplog.text


def test_nothing_lets_keys_mode_take_the_development_secret():
    with pytest.raises(UnsafeAuthConfig, match="development default"):
        check_auth_settings(config(tenant_id_secret="dev-only-change-me", tenant_id_secret_allow_short=True))


def test_the_short_one_is_refused_unless_somebody_asks():
    assert Settings.model_fields["tenant_id_secret_allow_short"].default is False


def test_the_authenticator_follows_the_settings(tmp_path):
    auth = build_authenticator(config(key_store_path=str(tmp_path / "keys.json")))
    assert auth.mode == "keys" and auth.registry is not None and auth.admin_enabled
    open_auth = build_authenticator(config(auth_mode="open", admin_token=""))
    assert open_auth.mode == "open" and not open_auth.admin_enabled


def test_the_read_only_admin_token_reaches_the_authenticator(tmp_path):
    readonly = "r" * 40
    auth = build_authenticator(config(key_store_path=str(tmp_path / "keys.json"), admin_readonly_token=readonly))
    assert asyncio.run(auth.authenticate(f"Bearer {readonly}")).role == "admin_readonly"


# What must outlive a process may not sit on one host's disk once the gateway serves others (OP-04).
@pytest.mark.parametrize("host", ["0.0.0.0", "::", "gateway.internal"])
def test_the_json_key_store_is_refused_off_loopback(host):
    # Two hosts on one JSON file each: a key revoked through one kept spending on the other.
    with pytest.raises(UnsafeAuthConfig, match="INFERROUTE_KEY_STORE=json"):
        check_auth_settings(config(gateway_host=host, usage_outbox_path="/var/lib/inferroute/usage_outbox.jsonl"))


@pytest.mark.parametrize("path", [".inferroute/usage_outbox.jsonl", "usage_outbox.jsonl"])
def test_a_relative_outbox_path_is_refused_off_loopback(path):
    # It lands in whatever directory the process started in, which a new container does not have.
    with pytest.raises(UnsafeAuthConfig, match="INFERROUTE_USAGE_OUTBOX_PATH .* relative path"):
        check_auth_settings(config(gateway_host="0.0.0.0", key_store="postgres", usage_outbox_path=path))


def test_on_loopback_the_json_store_and_a_relative_outbox_still_start():
    check_auth_settings(config())  # a developer's laptop: no UnsafeAuthConfig


def test_a_short_metrics_token_is_refused():
    # It reads every tenant's spend, and can be guessed at the gateway's speed like any bearer.
    with pytest.raises(UnsafeAuthConfig, match="INFERROUTE_METRICS_TOKEN is shorter than 32"):
        check_auth_settings(config(metrics_token="abc"))


def test_a_misspelt_setting_stops_every_entry_point(monkeypatch):
    # check_auth_settings runs first in the lifespan, server.py and app/serve.py.
    from app.core.config import UnknownSettings
    monkeypatch.setenv("INFERROUTE_BUDGET_DEFAULT_MONTLY_USD", "5")
    with pytest.raises(UnknownSettings):
        check_auth_settings(config())


class PostgresHolding:
    """A Postgres key store that holds the keys with these hashes."""

    def __init__(self, hashes: set[str]):
        self.hashes = hashes

    async def find_by_hash(self, key_hash: str):
        return object() if key_hash in self.hashes else None


@pytest.mark.asyncio
async def test_the_start_names_the_active_keys_only_the_key_file_holds(tmp_path, caplog):
    # An earlier image kept its keys in this file; the Postgres store never reads it, so their callers got 401.
    from app.auth.registry import KeyRegistry
    from app.auth.setup import warn_of_keys_only_in_the_key_file
    from app.auth.store import JsonFileKeyStore

    path = tmp_path / "keys.json"
    in_file = KeyRegistry(JsonFileKeyStore(path))
    _, copied = await in_file.issue("acme", "copied already")
    await in_file.issue("acme", "only in the file")
    _, revoked = await in_file.issue("acme", "revoked")
    await in_file.revoke(revoked.key_id)
    # Its caller gets 401 whichever store holds it: it was counted, and the warning never went quiet.
    a_year_ago = datetime.now(timezone.utc) - timedelta(days=365)
    await KeyRegistry(JsonFileKeyStore(path), clock=lambda: a_year_ago).issue(
        "acme", "expired", expires_at=a_year_ago + timedelta(days=1))
    postgres = KeyRegistry(PostgresHolding({copied.key_hash}))
    caplog.set_level(logging.WARNING, logger="inferroute")
    assert await warn_of_keys_only_in_the_key_file(postgres, config(key_store="postgres",
                                                                    key_store_path=str(path))) == 1
    assert f"1 active keys in {path} are not in Postgres" in caplog.text
    assert f"python -m app.admin keys import-json {path}" in caplog.text
    # The JSON store reads the file itself, and a missing file holds nothing.
    assert await warn_of_keys_only_in_the_key_file(postgres, config(key_store_path=str(path))) == 0
    assert await warn_of_keys_only_in_the_key_file(postgres, config(key_store="postgres")) == 0


def test_trusting_every_proxy_starts_with_a_warning(caplog):
    caplog.set_level(logging.WARNING, logger="inferroute")
    check_auth_settings(config(trusted_proxies="10.0.0.0/8"))
    assert "TRUSTED_PROXIES" not in caplog.text
    check_auth_settings(config(trusted_proxies="*"))
    assert "INFERROUTE_TRUSTED_PROXIES" in caplog.text


def test_the_authenticator_follows_the_stale_setting(tmp_path):
    auth = build_authenticator(config(key_store_path=str(tmp_path / "keys.json"), key_cache_stale_s=77.0))
    assert auth._stale_s == 77.0
