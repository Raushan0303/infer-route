"""A kept connection closed after part of the answer's head arrived is not sent again (R2C2-01).

A close counts as "the server never read the request" only when no byte of
the answer came back. A server that wrote the first line of its answer had
read the request, and may have run it: closed within the idle window or not,
the request used to go out a second time, and so ran twice upstream. It is
now an attempt that may have run (ProviderError.no_answer): charged at its
bound, booked as attempt:unanswered, and not sent again.

Against a real server on 127.0.0.1 (loopback_server.py), since only a real
connection can be kept, and closed part way through an answer.
"""
import pytest

from app.adapters.anthropic import AnthropicAdapter
from app.adapters.errors import ProviderError
from app.adapters.exchange import _ObservedBackend
from app.adapters.openai import OpenAIAdapter
from app.gateway.models import InferRouteRequest
from tests.adapters.anthropic_fake import message, sse_body, sse_events, text
from tests.adapters.loopback_server import Abrupt, answer, loopback

REPLY = {"id": "chatcmpl-1", "object": "chat.completion", "model": "gpt-4o",
         "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
         "usage": {"prompt_tokens": 10, "completion_tokens": 2}}
CLAUDE = answer(sse_body(sse_events(message(text("ok")))), "text/event-stream")
PARTIAL_HEAD = Abrupt(b"HTTP/1.1 200 OK\r\n")  # the answer had begun, then the connection closed


def _request(model: str, content: str) -> InferRouteRequest:
    return InferRouteRequest.model_validate({"model": model, "messages": [{"role": "user", "content": content}]})


def _contents(server) -> list[str]:
    return [body["messages"][0]["content"] for body in server.received]


@pytest.mark.asyncio
async def test_an_openai_answer_cut_off_inside_its_head_on_a_kept_connection_is_not_sent_again():
    async with loopback(lambda served, body: answer(REPLY) if served == 0 else PARTIAL_HEAD) as server:
        adapter = OpenAIAdapter(base_url=f"{server.url}/v1", api_key="sk-test")
        try:
            await adapter.complete(_request("gpt-4o", "first"))
            with pytest.raises(ProviderError) as failure:
                await adapter.complete(_request("gpt-4o", "second"))  # on the kept connection
        finally:
            await adapter.close()
    assert failure.value.unanswered and failure.value.status == 502
    assert _contents(server) == ["first", "second"]


@pytest.mark.asyncio
async def test_a_claude_answer_cut_off_inside_its_head_on_a_kept_connection_is_not_sent_again():
    async with loopback(lambda served, body: CLAUDE if served == 0 else PARTIAL_HEAD) as server:
        adapter = AnthropicAdapter(api_key="sk-ant-test", base_url=server.url)
        try:
            await adapter.complete(_request("claude-sonnet-5-5", "first"))
            with pytest.raises(ProviderError) as failure:
                await adapter.complete(_request("claude-sonnet-5-5", "second"))
        finally:
            await adapter.close()
    assert failure.value.unanswered and failure.value.status == 502
    assert _contents(server) == ["first", "second"]


@pytest.mark.asyncio
async def test_a_kept_connection_closed_before_a_byte_of_answer_is_still_sent_again():
    # The idle race the resend is for: nothing of an answer came back.
    async with loopback(lambda served, body: answer(REPLY) if served == 0 else None) as server:
        adapter = OpenAIAdapter(base_url=f"{server.url}/v1", api_key="sk-test")
        try:
            await adapter.complete(_request("gpt-4o", "first"))
            reply = await adapter.complete(_request("gpt-4o", "second"))
        finally:
            await adapter.close()
    assert reply.content == "ok"
    assert _contents(server) == ["first", "second", "second"]


def _transport_for(adapter, url: str):
    """The transport `adapter`'s HTTP client sends a request for `url` through."""
    if isinstance(adapter, OpenAIAdapter):  # its transport is several clients: the first one a call goes to
        client = adapter._client._transport._shard_with_room().client
    else:
        client = adapter._client._client
    return client._transport_for_url(type(client._base_url)(url))


@pytest.mark.parametrize("make, url", [
    (lambda: OpenAIAdapter(base_url="https://api.example.invalid/v1", api_key="sk-test"),
     "https://api.example.invalid/v1/chat/completions"),
    (lambda: AnthropicAdapter(api_key="sk-ant-test", base_url="https://api.example.invalid"),
     "https://api.example.invalid/v1/messages"),
])
@pytest.mark.asyncio
async def test_the_proxy_a_deployment_sends_through_is_observed_too(monkeypatch, make, url):
    # With HTTPS_PROXY set (httpx honours it by default), every request goes
    # through the proxy transport httpx mounts for it. Only the default one
    # was observed, so on a proxied deployment no close ever counted as
    # unread: the idle kept-connection race that is sent again for free
    # became a charged 502, with no warning (SK-P2-4).
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
    adapter = make()
    try:
        transport = _transport_for(adapter, url)
        assert "Proxy" in type(transport._pool).__name__  # the request does go through the proxy
        assert isinstance(transport._pool._network_backend, _ObservedBackend)
    finally:
        await adapter.close()
