"""Open mode spends the provider keys for anyone it serves, so it serves only callers on this machine.

A loopback socket is not proof of that: a web page the developer visits can
post to it, a DNS-rebinding page can reach it under its own name, and a
proxy or tunnel on this host can forward the internet to it.
"""
import json

import httpx
import pytest

from app.core.config import settings
from app.main import app
from tests.gateway.app_harness import ADMIN_TOKEN, reply

BODY = json.dumps({"model": "claude-sonnet-5-5", "max_tokens": 50, "messages": [{"role": "user", "content": "hi"}]})


async def post(*, client=("127.0.0.1", 50123), base_url="http://127.0.0.1:8070", headers=None, key="dev"):
    transport = httpx.ASGITransport(app=app, client=client)
    async with httpx.AsyncClient(transport=transport, base_url=base_url) as http:
        return await http.post("/v1/chat/completions", content=BODY, headers={
            "Content-Type": "application/json", "Authorization": f"Bearer {key}", **(headers or {})})


@pytest.fixture
def open_gateway(harness):
    adapter = harness.sonnet(reply())
    harness.open_mode(admin_token=ADMIN_TOKEN)
    return adapter


@pytest.mark.asyncio
async def test_a_local_client_is_served(open_gateway):
    for base_url in ("http://127.0.0.1:8070", "http://localhost:8070", "http://[::1]:8070"):
        assert (await post(base_url=base_url)).status_code == 200, base_url


@pytest.mark.asyncio
@pytest.mark.parametrize("case, request_kwargs", [
    ("a web page the developer visits", {"headers": {"Origin": "https://attacker.example",
                                                     "Content-Type": "text/plain;charset=UTF-8"}}),
    ("a page whose name was rebound to 127.0.0.1", {"base_url": "http://rebound.attacker.example:8070"}),
    ("a tunnel that forwards the internet", {"headers": {"X-Forwarded-For": "203.0.113.9"}}),
    ("a reverse proxy on this host", {"headers": {"Forwarded": "for=203.0.113.9"}}),
    ("a client elsewhere (uvicorn --proxy-headers)", {"client": ("203.0.113.9", 4242)}),
])
async def test_a_caller_that_is_not_on_this_machine_is_refused(open_gateway, case, request_kwargs):
    r = await post(**request_kwargs)
    assert r.status_code == 403, case
    assert r.json()["error"]["code"] == "open_mode_loopback_only"
    assert open_gateway.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize("interface", ["192.168.1.20", "[fe80::1]", "[fe80::1%25en0]"])
async def test_a_call_that_reached_a_network_interface_is_refused_whatever_it_says_of_itself(open_gateway, interface):
    """Bound to 0.0.0.0 by mistake: the socket's own address gives it away when the rest of the request looks local."""
    r = await post(base_url=f"http://{interface}:8070", headers={"Host": "localhost:8070"})
    assert r.status_code == 403 and "reached a network interface" in r.json()["error"]["message"]
    assert open_gateway.requests == []


@pytest.mark.asyncio
async def test_a_page_the_operator_lists_may_call(open_gateway, monkeypatch):
    monkeypatch.setattr(settings, "cors_allow_origins", "http://localhost:3000")
    assert (await post(headers={"Origin": "http://localhost:3000"})).status_code == 200


@pytest.mark.asyncio
async def test_the_admin_token_is_a_credential_wherever_it_comes_from(open_gateway):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as http:
        tunnelled = {"X-Forwarded-For": "203.0.113.9"}
        operator = await http.get("/v1/admin/tenants", headers={**tunnelled, "Authorization": f"Bearer {ADMIN_TOKEN}"})
        anyone = await http.get("/v1/admin/tenants", headers={**tunnelled, "Authorization": "Bearer dev"})
    assert operator.status_code == 200
    assert anyone.status_code == 403 and anyone.json()["error"]["code"] == "open_mode_loopback_only"


@pytest.mark.asyncio
async def test_health_details_are_for_local_callers_only(open_gateway):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://127.0.0.1") as http:
        local = await http.get("/v1/health")
        tunnelled = await http.get("/v1/health", headers={"X-Forwarded-For": "203.0.113.9"})
    assert "providers" in local.json()
    assert tunnelled.json() == {"status": "ok", "service": "inferroute"}
