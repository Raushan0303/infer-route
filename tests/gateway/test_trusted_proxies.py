"""Behind a load balancer, each caller has its own address once the balancer is named in trusted_proxies (SEC-N2)."""
import contextlib
import logging

import httpx
import pytest
from fastapi import Request
from pydantic import ValidationError
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

from app.core.config import Settings
from app.gateway import middleware
from app.gateway.middleware import UntrustedProxyNotice
from app.main import app
from app.serve import production_config
from tests.gateway.app_harness import ADMIN_TOKEN

BALANCER = "10.1.2.3"
GUESSER, OPERATOR = "203.0.113.7", "198.51.100.1"


def trusted(proxies: str):
    return production_config(object(), Settings(_env_file=None, trusted_proxies=proxies)).forwarded_allow_ips


@contextlib.asynccontextmanager
async def behind_the_balancer(proxies: str):
    """The app as the production entrypoint serves it, reached from the balancer's address."""
    served = ProxyHeadersMiddleware(app, trusted_hosts=trusted(proxies))
    transport = httpx.ASGITransport(app=served, client=(BALANCER, 40000))
    async with httpx.AsyncClient(transport=transport, base_url="http://gateway") as client:
        yield lambda caller, token: client.get(
            "/v1/admin/keys", headers={"Authorization": f"Bearer {token}", "X-Forwarded-For": caller})


@pytest.mark.asyncio
@pytest.mark.parametrize("proxies, operator_gets", [("10.0.0.0/8", 200), ("", 429)])
async def test_one_callers_failures_hold_back_only_its_own_address(harness, proxies, operator_gets):
    harness.keys_mode()
    async with behind_the_balancer(proxies) as get:
        guesses = [(await get(GUESSER, f"guess-{n}")).status_code for n in range(21)]
        assert guesses == [401] * 20 + [429]
        assert (await get(OPERATOR, ADMIN_TOKEN)).status_code == operator_gets


@pytest.mark.asyncio
async def test_a_caller_cannot_choose_its_own_address(harness):
    # What it writes in the header itself comes before what the balancer adds, which is what counts.
    harness.keys_mode()
    async with behind_the_balancer("10.0.0.0/8") as get:
        codes = [(await get(f"192.0.2.{n}, {GUESSER}", "guess")).status_code for n in range(21)]
    assert codes[-1] == 429


def test_the_setting_reaches_uvicorn_and_empty_leaves_its_default(monkeypatch):
    assert trusted(" 10.0.0.0/8 , fd00::1 ") == "10.0.0.0/8,fd00::1"
    assert trusted("*") == "*"
    monkeypatch.setenv("FORWARDED_ALLOW_IPS", "10.9.9.9")
    assert trusted("") == "10.9.9.9"
    assert trusted("10.0.0.1") == "10.0.0.1"


@pytest.mark.parametrize("proxies", ["10.0.0.5/8", "load-balancer.internal", "10.0.0.1,*", "10.0.0.1;10.0.0.2"])
def test_an_entry_uvicorn_would_silently_never_match_refuses_the_start(proxies):
    with pytest.raises(ValidationError, match="trusted_proxies"):
        Settings(_env_file=None, trusted_proxies=proxies)


@pytest.fixture
def notice(monkeypatch):
    mine = UntrustedProxyNotice()
    monkeypatch.setattr(middleware, "_untrusted_proxies", mine)
    return mine


def named(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if "INFERROUTE_TRUSTED_PROXIES" in r.getMessage()]


@pytest.mark.asyncio
@pytest.mark.parametrize("proxies, times", [("", 1), ("10.0.0.0/8", 0)])
async def test_an_ignored_header_is_said_once(harness, notice, caplog, proxies, times):
    caplog.set_level(logging.WARNING, logger="inferroute")
    harness.keys_mode()
    async with behind_the_balancer(proxies) as get:
        for caller in (GUESSER, OPERATOR, f"[2001:db8::1]:443, {GUESSER}:1234"):
            await get(caller, ADMIN_TOKEN)
    assert len(named(caplog)) == times
    assert all(BALANCER in line for line in named(caplog))


def test_a_flood_of_headers_does_not_flood_the_log(notice, caplog):
    caplog.set_level(logging.WARNING, logger="inferroute")
    for n in range(100):
        notice.look_at(_request(f"203.0.113.{n}"))
    assert len(named(caplog)) == UntrustedProxyNotice.MOST_PEERS


def _request(peer: str):
    return Request({"type": "http", "client": (peer, 1), "headers": [(b"x-forwarded-for", b"192.0.2.1")]})
