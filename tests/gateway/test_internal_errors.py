"""A failure inside the gateway (not a provider's answer) tells the caller nothing about the gateway's insides.

Its exception text can name internal hosts, ports and credentials in URLs.
The caller gets a generic 500 with the request id; the log keeps the detail.
"""
import logging

import pytest

from app.auth.keys import Limits
from app.gateway.middleware import SPAN_ID_HEADER, TRACE_ID_HEADER
from app.main import app
from app.mcp.registry import MCPRegistry
from tests.gateway.app_harness import FakeAdapter, reply

LEAK = "Error 111 connecting to redis-rag.prod.internal:6379. Connection refused."


class BrokenRAG:
    async def query_with_usage(self, tenant_id, namespace, query, top_k=None):
        raise ConnectionError(LEAK)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_a_gateway_component_failing_is_a_generic_500_with_the_detail_in_the_log(harness, caplog, stream):
    harness.sonnet(reply())
    harness.keys_mode()
    key = await harness.issue("acme")
    harness.set_state(rag_service=BrokenRAG())
    with caplog.at_level(logging.ERROR, logger="inferroute"):
        r = await harness.chat(key, max_tokens=50, namespace="docs", stream=stream)
    # Changed on purpose: this was a 502 "Provider error: ConnectionError: <the text>".
    assert r.status_code == 500
    assert r.json()["error"]["code"] == "internal_error"
    assert "redis-rag" not in r.text and "ConnectionError" not in r.text
    assert LEAK in caplog.text


@pytest.mark.asyncio
async def test_an_adapter_bug_behind_a_failover_names_no_exception_text(harness):
    harness.providers(anthropic=("claude-sonnet-5-5", ("claude-*",), FakeAdapter(KeyError("choices at 10.2.3.4"))))
    harness.keys_mode()
    key = await harness.issue("acme")
    r = await harness.chat(key, max_tokens=50)
    assert r.status_code in (500, 502)
    assert "10.2.3.4" not in r.text and "KeyError" not in r.text


class DeadReplicas:
    async def invoke(self, tool_name, payload, *, caller=None, deadline_s=None, hold=None):
        raise RuntimeError(f"All replicas for tool '{tool_name}' failed. Tried: ['crm-1']. Last error: "
                           "connect to http://crm-mcp.internal:9000/mcp?token=s3cr3t refused")


@pytest.mark.asyncio
async def test_an_mcp_tool_whose_replicas_all_fail_does_not_show_their_endpoints(harness):
    harness.keys_mode()
    await harness.keys.set_tenant_limits("acme", Limits(mcp_tools=("crm_*",)))
    key = await harness.issue("acme")
    harness.set_state(mcp_gateway=DeadReplicas())
    r = await harness.request("POST", "/v1/mcp/tools/crm_lookup/invoke", key=key, json={"payload": {}})
    assert r.status_code == 502
    assert "crm-mcp.internal" not in r.text and "s3cr3t" not in r.text


async def _crash():
    raise RuntimeError("a bug inside a handler")


@pytest.mark.asyncio
async def test_a_crash_500_carries_the_trace_ids_like_every_other_response(harness, monkeypatch):
    harness.open_mode()
    monkeypatch.setattr(app.router, "routes", [*app.router.routes])  # the extra route goes with the test
    app.add_api_route("/v1/test-crash", _crash, methods=["GET"])
    transport_kwargs = {"raise_app_exceptions": False}
    import httpx
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app, **transport_kwargs),
                                 base_url="http://test") as client:
        r = await client.get("/v1/test-crash", headers={"Authorization": "Bearer anyone"})
    assert r.status_code == 500 and r.json()["error"]["code"] == "internal_error"
    assert r.headers.get("x-request-id")
    assert len(r.headers.get(TRACE_ID_HEADER, "")) == 32 and r.headers.get(SPAN_ID_HEADER)
