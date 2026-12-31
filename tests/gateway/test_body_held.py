"""A stream finishing after its client left still counts its request body (SEC-N1)."""
import asyncio

import pytest

from app.core.config import settings
from app.gateway.streaming import finishing_streams_done
from tests.gateway.app_harness import SONNET, FakeAdapter, reply
from tests.gateway.test_fair_share import _hang_up_mid_stream, _tenants, stream_events_with_a_pause


@pytest.mark.asyncio
async def test_a_hung_up_streams_body_counts_until_the_providers_stream_ends(harness, monkeypatch):
    a, b = await _tenants(harness)
    monkeypatch.setattr(settings, "max_body_bytes_in_flight_per_tenant", 100)
    finish = asyncio.Event()
    adapter = FakeAdapter(stream_events_with_a_pause(reply(content="a long answer"), finish), reply())
    harness.providers(anthropic=(*SONNET, adapter))

    await _hang_up_mid_stream(harness, a)
    refused = await harness.chat(a)
    assert (refused.status_code, refused.json()["error"]["code"]) == (429, "tenant_concurrency_limit")
    assert "bytes of request bodies" in refused.json()["error"]["message"]
    assert (await harness.chat(b)).status_code == 200
    finish.set()
    await finishing_streams_done(timeout_s=5)
    assert (await harness.chat(a)).status_code == 200
