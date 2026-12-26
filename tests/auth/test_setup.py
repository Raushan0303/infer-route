"""Safe defaults, and the configurations the gateway refuses to start with."""
import asyncio
import logging
import runpy
from pathlib import Path
from types import SimpleNamespace

import pytest
import uvicorn

from app.auth.setup import UnsafeAuthConfig, build_authenticator, check_auth_settings
from app.core.config import Settings, settings

SERVER_PY = Path(__file__).resolve().parents[2] / "server.py"


def config(**overrides):
    values = dict(auth_mode="keys", gateway_host="127.0.0.1", tenant_id_secret="a-real-secret",
                  admin_token="x" * 40, metrics_token="", admin_readonly_token="", key_store="json", key_store_path="/nonexistent/keys.json",
                  key_cache_ttl_s=30.0, cors_allow_origins="", auth_failure_limit=20, auth_failure_window_s=60.0,
                  unknown_key_limit=300)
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
    check_auth_settings(config(gateway_host="0.0.0.0"))  # no UnsafeAuthConfig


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


def test_the_authenticator_follows_the_settings(tmp_path):
    auth = build_authenticator(config(key_store_path=str(tmp_path / "keys.json")))
    assert auth.mode == "keys" and auth.registry is not None and auth.admin_enabled
    open_auth = build_authenticator(config(auth_mode="open", admin_token=""))
    assert open_auth.mode == "open" and not open_auth.admin_enabled


def test_the_read_only_admin_token_reaches_the_authenticator(tmp_path):
    readonly = "r" * 40
    auth = build_authenticator(config(key_store_path=str(tmp_path / "keys.json"), admin_readonly_token=readonly))
    assert asyncio.run(auth.authenticate(f"Bearer {readonly}")).role == "admin_readonly"
