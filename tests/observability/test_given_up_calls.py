"""A call its client gave up on is counted as one: what CallersGivingUp reads (ops/prometheus/alerts.yml).

A gateway that hangs answers nothing, so nothing fails: the only sign is that clients leave.
"""
import asyncio

import pytest
from prometheus_client import REGISTRY

from app.core.config import settings
from app.gateway.models import InferRouteUsage
from app.gateway.streaming import finishing_streams_done
from app.main import app as gateway
from app.observability.access_log import AccessLogMiddleware
from tests.gateway.app_harness import FakeAdapter, reply, stream_events
from tests.gateway.test_call_deadline import CHAT, SONNET, SlowAdapter, _call_and_leave

ROUTE = "/v1/chat/completions"


def _responses() -> dict[tuple[str, str], float]:
    """(status, cause) -> the chat responses counted so far."""
    counted: dict[tuple[str, str], float] = {}
    for family in REGISTRY.collect():
        if family.name == "inferroute_http_responses":
            for sample in family.samples:
                if sample.name.endswith("_total") and sample.labels["route"] == ROUTE:
                    key = sample.labels["status_code"], sample.labels["cause"]
                    counted[key] = counted.get(key, 0) + sample.value
    return counted


async def _give_up(harness, adapter, body: dict, waiting: asyncio.Event,
                   then: asyncio.Event | None = None) -> dict[tuple[str, str], float]:
    """The responses counted for one call whose client leaves once `waiting` is set; the gateway knows before `then`."""
    harness.providers(anthropic=(*SONNET, adapter))
    harness.keys_mode()
    key = await harness.issue()
    before, leave = _responses(), asyncio.Event()
    call = asyncio.ensure_future(_call_and_leave(key, body, leave))
    await waiting.wait()
    leave.set()
    if then is not None:
        for _ in range(100):  # turns of the loop, not time: the disconnect has been read by then
            await asyncio.sleep(0)
        assert not call.done()
        then.set()
    await call
    return {key: count - before.get(key, 0) for key, count in _responses().items() if count != before.get(key, 0)}


@pytest.mark.asyncio
async def test_a_client_that_leaves_a_call_that_hangs_is_counted_as_gone(harness):
    adapter = SlowAdapter(went_out=False)
    assert await _give_up(harness, adapter, CHAT, adapter.started) == {("499", "client_closed"): 1}


class _StallingStream(FakeAdapter):
    """Starts each stream, then writes nothing more until `resume` is set."""

    def __init__(self):
        super().__init__(reply(usage=InferRouteUsage(input_tokens=10, output_tokens=2)))
        self.stalled, self.resume = asyncio.Event(), asyncio.Event()

    async def stream(self, request, extra_headers=None):
        start, *rest = stream_events(self.replies[0])
        yield start
        self.stalled.set()
        await self.resume.wait()
        for event in rest:
            yield event


@pytest.mark.asyncio
@pytest.mark.parametrize("finished_for_the_bill", [True, False])
async def test_a_client_that_leaves_a_stream_that_hangs_under_its_200_is_counted_as_gone_too(
        harness, monkeypatch, finished_for_the_bill):
    """It was cause="none", a call served: a provider that stalled every stream made a healthy hour."""
    monkeypatch.setattr(settings, "finish_after_client_leaves", finished_for_the_bill)
    adapter = _StallingStream()
    counted = await _give_up(harness, adapter, {**CHAT, "stream": True}, adapter.stalled)
    adapter.resume.set()
    await finishing_streams_done(timeout_s=5)
    assert counted == {("200", "client_closed"): 1}


@pytest.mark.asyncio
async def test_a_reply_finished_only_for_the_bill_is_not_a_call_served(harness):
    """The provider had the request, so the gateway waits for the reply though its client has gone."""
    adapter = SlowAdapter(went_out=True)
    counted = await _give_up(harness, adapter, CHAT, adapter.started, then=adapter.release)
    assert counted == {("200", "client_closed"): 1}


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False])
async def test_a_reply_its_client_read_to_the_end_is_one_served(harness, stream):
    """The server says "disconnect" once the reply is complete, too."""
    before = _responses()
    harness.sonnet(reply())
    harness.open_mode()
    await harness.chat(max_tokens=50, stream=stream)
    gained = {key: count - before.get(key, 0) for key, count in _responses().items() if count != before.get(key, 0)}
    assert gained == {("200", "none"): 1}


async def _through_the_middleware(app, *, send) -> dict[tuple[str, str], float]:
    before = _responses()

    async def receive():
        return {"type": "http.disconnect"}  # what a server says when asked after the last byte

    scope = {"type": "http", "method": "POST", "path": ROUTE, "headers": [], "app": gateway}
    try:
        await AccessLogMiddleware(app)(scope, receive, send)
    except OSError:
        pass
    return {key: count - before.get(key, 0) for key, count in _responses().items() if count != before.get(key, 0)}


@pytest.mark.asyncio
async def test_a_disconnect_after_the_last_byte_is_no_client_that_left():
    async def app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})
        assert (await receive())["type"] == "http.disconnect"

    async def send(message):
        pass

    assert await _through_the_middleware(app, send=send) == {("200", "none"): 1}


@pytest.mark.asyncio
async def test_a_server_that_raises_for_a_client_that_left_counts_it_too():
    async def app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"o", "more_body": True})

    async def send(message):
        if message["type"] == "http.response.body":
            raise OSError("the client has gone")

    assert await _through_the_middleware(app, send=send) == {("200", "client_closed"): 1}
