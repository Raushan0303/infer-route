"""A request a server never read is sent again; one it may have run is not.

The pool keeps connections open between calls, and a server closes the idle
ones on its own clock (uvicorn and vLLM after 5 s, the same as httpx). When
it closes one just as a request arrives, it has not read the request, so
nothing ran: the adapter sends it again, once, instead of reporting a call
that may have run (ProviderError.no_answer), which the gateway charges at
its bound and never fails over. Such a close comes within a round trip of
the request (app/adapters/exchange.py). A kept connection the server holds
and drops later, a new connection that closes, an answer cut off after its
head, or a timeout may have run, and stay no_answer. An answer whose head
is not HTTP is unreadable: it fails over, like any reply the gateway cannot
parse.

Every test runs against a real server on 127.0.0.1 (loopback_server.py):
only a real connection can be kept, and closed under a request.
"""
import asyncio
import time

import pytest
from prometheus_client import REGISTRY

from app.adapters.anthropic import AnthropicAdapter
from app.adapters.errors import FailureKind, ProviderError, ProviderUnreachable
from app.adapters.exchange import IDLE_CLOSE_WINDOW_S, Exchange
from app.adapters.openai import OpenAIAdapter
from app.gateway.models import InferRouteRequest
from tests.adapters.anthropic_fake import message, sse_body, sse_events, text
from tests.adapters.loopback_server import (CUT_OFF_BODY, MALFORMED_HEAD, Held, answer, kept_once, loopback,
                                           loopback_on_own_thread)

REPLY = {"id": "chatcmpl-1", "object": "chat.completion", "model": "gpt-4o",
         "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
         "usage": {"prompt_tokens": 10, "completion_tokens": 2}}
STREAM = (b'data: {"id":"c1","model":"gpt-4o","choices":[{"index":0,"delta":{"content":"ok"},'
          b'"finish_reason":"stop"}]}\n\n'
          b'data: {"id":"c1","model":"gpt-4o","choices":[],"usage":{"prompt_tokens":10,"completion_tokens":2}}\n\n'
          b"data: [DONE]\n\n")
CLAUDE = answer(sse_body(sse_events(message(text("ok")))), "text/event-stream")
# How long a server works on a request before the connection drops: past the
# window in which an idle close can arrive, so the server had the request.
HELD_S = IDLE_CLOSE_WINDOW_S * 2


def _gpt(content: str = "hi") -> InferRouteRequest:
    return InferRouteRequest.model_validate({"model": "gpt-4o", "messages": [{"role": "user", "content": content}]})


def _claude(content: str = "hi") -> InferRouteRequest:
    return InferRouteRequest.model_validate({"model": "claude-sonnet-5-5",
                                             "messages": [{"role": "user", "content": content}]})


async def _events(adapter, request: InferRouteRequest) -> list:
    return [event async for event in adapter.stream(request)]


def _resent(provider: str) -> float:
    return REGISTRY.get_sample_value("inferroute_requests_resent_total", {"provider": provider}) or 0.0


# ----------------------------------------------------------------------
# OpenAI-compatible servers (OpenAI, Groq, vLLM)
# ----------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.usefixtures("every_close_is_soon")
@pytest.mark.parametrize("closing", [None, "reset"], ids=["closed", "reset"])
async def test_a_request_the_server_closed_a_kept_connection_on_goes_out_once_more(closing):
    async with loopback(lambda served, body: answer(REPLY) if served == 0 else closing) as server:
        adapter = OpenAIAdapter(base_url=f"{server.url}/v1", api_key="sk-test")
        try:
            await adapter.complete(_gpt("first"))
            reply = await adapter.complete(_gpt("second"))  # on the kept connection, which the server closes
        finally:
            await adapter.close()
    assert reply.content == "ok"
    # The request the server closed went out again, on a new connection, and was answered there.
    assert [b["messages"][0]["content"] for b in server.received] == ["first", "second", "second"]
    assert server.connections == 2


@pytest.mark.asyncio
@pytest.mark.usefixtures("every_close_is_soon")
async def test_a_stream_the_server_closed_a_kept_connection_on_goes_out_once_more():
    def reply(served, body):
        if served:
            return None
        return answer(STREAM, "text/event-stream") if body.get("stream") else answer(REPLY)

    async with loopback(reply) as server:
        adapter = OpenAIAdapter(base_url=f"{server.url}/v1", api_key="sk-test")
        try:
            await adapter.complete(_gpt("first"))
            events = await _events(adapter, _gpt("second"))
        finally:
            await adapter.close()
    assert events[-1].reply.content == "ok"
    assert len(server.received) == 3 and server.connections == 2


@pytest.mark.asyncio
@pytest.mark.usefixtures("every_close_is_soon")
async def test_a_request_sent_again_is_counted():
    before = _resent("openai")
    async with loopback(kept_once(answer(REPLY))) as server:
        adapter = OpenAIAdapter(base_url=f"{server.url}/v1", api_key="sk-test")
        try:
            await adapter.complete(_gpt("first"))
            await adapter.complete(_gpt("second"))
        finally:
            await adapter.close()
    assert _resent("openai") - before == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("streamed", [False, True], ids=["complete", "stream"])
@pytest.mark.parametrize("closing", [None, "reset"], ids=["closed", "reset"])
async def test_a_request_the_server_held_on_a_kept_connection_then_dropped_may_have_run(streamed, closing):
    # The server read the request and worked on it, then the connection
    # dropped with no byte of answer: the server crashed, or a proxy in front
    # of it dropped it while the model wrote. The provider may bill the call.
    # Sent again, it would run twice upstream and be recorded once.
    def reply(served, body):
        if served:
            return Held(HELD_S, closing)
        return answer(STREAM, "text/event-stream") if body.get("stream") else answer(REPLY)

    before = _resent("openai")
    async with loopback(reply) as server:
        adapter = OpenAIAdapter(base_url=f"{server.url}/v1", api_key="sk-test")
        try:
            await adapter.complete(_gpt("first"))
            with pytest.raises(ProviderError) as e:
                if streamed:
                    await _events(adapter, _gpt("second"))
                else:
                    await adapter.complete(_gpt("second"))
        finally:
            await adapter.close()
    assert (e.value.unanswered, e.value.status, e.value.model) == (True, 502, "gpt-4o")
    assert [b["messages"][0]["content"] for b in server.received] == ["first", "second"]
    assert _resent("openai") == before


@pytest.mark.asyncio
async def test_a_new_connection_closed_without_an_answer_may_have_run():
    # No earlier call kept this connection: the server read the request and
    # closed, and may have run it. The cautious reading stays, and it is not sent again.
    async with loopback(lambda served, body: None) as server:
        adapter = OpenAIAdapter(base_url=f"{server.url}/v1", api_key="sk-test")
        try:
            with pytest.raises(ProviderError) as e:
                await adapter.complete(_gpt())
        finally:
            await adapter.close()
    assert (e.value.unanswered, e.value.status, e.value.model) == (True, 502, "gpt-4o")
    assert len(server.received) == 1


@pytest.mark.asyncio
@pytest.mark.usefixtures("every_close_is_soon")
async def test_a_request_is_sent_again_once_at_most():
    # Three kept connections, and the server closes each on its next request:
    # the request goes out twice, then fails over for free.
    async with loopback(kept_once(answer(REPLY))) as server:
        adapter = OpenAIAdapter(base_url=f"{server.url}/v1", api_key="sk-test")
        try:
            await asyncio.gather(*(adapter.complete(_gpt(f"warm {n}")) for n in range(3)))
            with pytest.raises(ProviderError) as e:
                await adapter.complete(_gpt("unlucky"))
        finally:
            await adapter.close()
    assert isinstance(e.value, ProviderUnreachable) and e.value.unanswered is False
    assert [b["messages"][0]["content"] for b in server.received[3:]] == ["unlucky", "unlucky"]


@pytest.mark.asyncio
@pytest.mark.parametrize("kept", [False, True], ids=["new connection", "kept connection"])
async def test_an_answer_whose_head_is_not_http_is_unreadable_not_unanswered(kept):
    first = answer(REPLY) if kept else MALFORMED_HEAD
    async with loopback(lambda served, body: first if served == 0 else MALFORMED_HEAD) as server:
        adapter = OpenAIAdapter(base_url=f"{server.url}/v1", api_key="sk-test")
        try:
            if kept:
                await adapter.complete(_gpt("first"))
            with pytest.raises(ProviderError) as e:
                await adapter.complete(_gpt())
        finally:
            await adapter.close()
    # Not a call the provider may still be running: free to fail over, and not sent here again.
    assert (e.value.unanswered, e.value.kind, e.value.message) == (
        False, FailureKind.PROVIDER, "unreadable reply from the provider")
    assert len(server.received) == (2 if kept else 1)


@pytest.mark.asyncio
async def test_an_answer_cut_off_after_its_head_may_have_run():
    async with loopback(lambda served, body: answer(REPLY) if served == 0 else CUT_OFF_BODY) as server:
        adapter = OpenAIAdapter(base_url=f"{server.url}/v1", api_key="sk-test")
        try:
            await adapter.complete(_gpt("first"))
            with pytest.raises(ProviderError) as e:
                await adapter.complete(_gpt())
        finally:
            await adapter.close()
    # The server had begun to answer, so it ran the request: charged, and not sent again.
    assert (e.value.unanswered, e.value.status) == (True, 502)
    assert len(server.received) == 2


# ----------------------------------------------------------------------
# Claude, through the official SDK
# ----------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.usefixtures("every_close_is_soon")
@pytest.mark.parametrize("streamed", [False, True], ids=["complete", "stream"])
async def test_a_claude_request_the_server_closed_a_kept_connection_on_goes_out_once_more(streamed):
    async with loopback(kept_once(CLAUDE)) as server:
        adapter = AnthropicAdapter(base_url=server.url, api_key="sk-ant-test")
        try:
            await adapter.complete(_claude("first"))
            if streamed:
                content = (await _events(adapter, _claude("second")))[-1].reply.content
            else:
                content = (await adapter.complete(_claude("second"))).content
        finally:
            await adapter.close()
    assert content == "ok"
    assert [b["messages"][0]["content"] for b in server.received] == ["first", "second", "second"]
    assert server.connections == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("streamed", [False, True], ids=["complete", "stream"])
async def test_a_claude_request_the_server_held_on_a_kept_connection_then_dropped_may_have_run(streamed):
    async with loopback(lambda served, body: Held(HELD_S) if served else CLAUDE) as server:
        adapter = AnthropicAdapter(base_url=server.url, api_key="sk-ant-test")
        try:
            await adapter.complete(_claude("first"))
            with pytest.raises(ProviderError) as e:
                if streamed:
                    await _events(adapter, _claude("second"))
                else:
                    await adapter.complete(_claude("second"))
        finally:
            await adapter.close()
    assert (e.value.unanswered, e.value.status) == (True, 502)
    assert [b["messages"][0]["content"] for b in server.received] == ["first", "second"]


@pytest.mark.asyncio
async def test_a_new_claude_connection_closed_without_an_answer_may_have_run():
    async with loopback(lambda served, body: None) as server:
        adapter = AnthropicAdapter(base_url=server.url, api_key="sk-ant-test")
        try:
            with pytest.raises(ProviderError) as e:
                await adapter.complete(_claude())
        finally:
            await adapter.close()
    assert (e.value.unanswered, e.value.status) == (True, 502)
    assert len(server.received) == 1


@pytest.mark.asyncio
async def test_a_claude_answer_whose_head_is_not_http_is_unreadable_not_unanswered():
    async with loopback(lambda served, body: MALFORMED_HEAD) as server:
        adapter = AnthropicAdapter(base_url=server.url, api_key="sk-ant-test")
        try:
            with pytest.raises(ProviderError) as e:
                await adapter.complete(_claude())
        finally:
            await adapter.close()
    assert (e.value.unanswered, e.value.message) == (False, "unreadable reply from Anthropic")
    assert len(server.received) == 1


# ----------------------------------------------------------------------
# Both adapters: an event loop busy as the request goes out
# ----------------------------------------------------------------------

# The loop stalls this long right after the request goes out. The server
# holds the request for less than that, and longer than the window.
STALL_S = 1.0
HELD_WHILE_STALLED_S = IDLE_CLOSE_WINDOW_S + 0.15


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["openai", "anthropic"])
async def test_a_busy_event_loop_does_not_make_a_held_request_look_unread(monkeypatch, provider):
    # anyio yields to the event loop right after it writes a request, before
    # httpcore reports the write complete. Here the loop stalls for 1 s just
    # then, as a busy gateway's loop can. The server, on its own thread, reads
    # the request, works on it for 0.4 s and drops the connection meanwhile.
    # Timed from the late report, that close looked immediate, so the request
    # was sent again and ran twice upstream.
    stall = {"armed": False}
    record = Exchange._record

    async def record_then_stall(self, event: str, info: dict) -> None:
        if stall["armed"] and event.endswith(".send_request_body.started"):
            stall["armed"] = False
            asyncio.get_running_loop().call_soon(time.sleep, STALL_S)  # at the loop's next turn: after the write
        await record(self, event, info)

    monkeypatch.setattr(Exchange, "_record", record_then_stall)
    first = answer(REPLY) if provider == "openai" else CLAUDE
    async with loopback_on_own_thread(lambda served, body: Held(HELD_WHILE_STALLED_S) if served else first) as server:
        if provider == "openai":
            adapter, request = OpenAIAdapter(base_url=f"{server.url}/v1", api_key="sk-test"), _gpt
        else:
            adapter, request = AnthropicAdapter(base_url=server.url, api_key="sk-ant-test"), _claude
        try:
            await adapter.complete(request("first"))
            stall["armed"] = True
            with pytest.raises(ProviderError) as e:
                await adapter.complete(request("second"))  # on the kept connection
        finally:
            await adapter.close()
    assert (e.value.unanswered, e.value.status) == (True, 502)
    assert [b["messages"][0]["content"] for b in server.received] == ["first", "second"]
