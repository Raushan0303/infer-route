"""A provider's connections in small pools (PERF-N1): what a call costs with hundreds in flight, and no lost place.

httpcore's pool goes over all its connections, once more for each idle one, whenever a request enters or
leaves: 400 calls in flight took half of the process's CPU for it, and at about 100 calls a second every
tenant waited.
"""
import asyncio
import contextlib
import random

import httpx
import pytest
from httpcore._async.connection import AsyncHTTPConnection
from httpcore2._async.connection import AsyncHTTPConnection as AsyncHTTPConnection2

from app.adapters.anthropic import AnthropicAdapter
from app.adapters.errors import ProviderError
from app.adapters.openai import OpenAIAdapter
from app.adapters.split_pool import SHARD_CONNECTIONS, SplitTransport
from app.gateway.models import InferRouteRequest
from tests.adapters.loopback_server import CUT_OFF_BODY, Held, answer, loopback

pytestmark = pytest.mark.asyncio

REPLY = answer({"id": "c", "object": "chat.completion", "created": 1, "model": "m",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})


def ask(text: str = "hi") -> InferRouteRequest:
    return InferRouteRequest(model="m", messages=[{"role": "user", "content": text}])


def split(adapter: OpenAIAdapter) -> SplitTransport:
    transport = adapter._client._transport
    assert isinstance(transport, SplitTransport)
    return transport


def assert_no_place_is_lost(transport: SplitTransport) -> None:
    assert transport.calls == 0
    assert transport._places._value == transport.max_connections


class Provider:
    """Answers at once, except a prompt that starts with "hold": that one waits until `release` is set."""

    def __init__(self) -> None:
        self.release = asyncio.Event()

    def __call__(self, served: int, body: dict):
        if body["messages"][-1]["content"].startswith("hold"):
            return Held(3600) if not self.release.is_set() else REPLY
        return REPLY


async def until(condition) -> None:
    for _ in range(2000):
        if condition():
            return
        await asyncio.sleep(0.005)
    raise AssertionError("never happened")


@contextlib.asynccontextmanager
async def holding(adapter, server, count: int):
    """`count` calls at the provider for as long as the block runs."""
    before = len(server.received)
    calls = [asyncio.create_task(adapter.complete(ask(f"hold {i}"))) for i in range(count)]
    try:
        await until(lambda: len(server.received) == before + count)
        yield calls
    finally:
        for call in calls:
            call.cancel()
        await asyncio.gather(*calls, return_exceptions=True)


@pytest.mark.parametrize("make, connection", [
    (lambda url: OpenAIAdapter(url, ""), AsyncHTTPConnection),
    (lambda url: AnthropicAdapter(url, "k"), AsyncHTTPConnection2),
], ids=["httpx", "httpx2"])
async def test_the_pool_work_of_a_call_does_not_grow_with_the_square_of_the_calls_in_flight(
        monkeypatch, make, connection):
    """Counted, not timed: how often a connection is asked about while one call is made beside 300."""
    looks, is_idle = 0, connection.is_idle

    def counted(self):
        nonlocal looks
        looks += 1
        return is_idle(self)

    monkeypatch.setattr(connection, "is_idle", counted)
    async with loopback(lambda served, body: Held(3600) if len(server.received) <= 300 else REPLY) as server:
        adapter = make(server.url)
        async with holding(adapter, server, 300):
            looks = 0
            with contextlib.suppress(ProviderError):  # Claude's adapter cannot read this reply; it was sent
                await adapter.complete(ask())
            assert len(server.received) == 301
            assert 0 < looks < 4 * 301 if connection is AsyncHTTPConnection2 else looks < 4 * SHARD_CONNECTIONS
        await adapter.close()


async def test_idle_connections_are_not_gone_over_once_more_for_each_other(monkeypatch):
    """The square itself: 300 connections kept after a burst cost the next call 90,000 looks."""
    looks, is_idle = 0, AsyncHTTPConnection.is_idle

    def counted(self):
        nonlocal looks
        looks += 1
        return is_idle(self)

    async with loopback(lambda served, body: Held(0.3, REPLY)) as server:
        adapter = OpenAIAdapter(server.url, "")
        await asyncio.gather(*(adapter.complete(ask()) for _ in range(300)))
        monkeypatch.setattr(AsyncHTTPConnection, "is_idle", counted)
        await adapter.complete(ask())
        await adapter.close()
    assert looks <= 4 * SHARD_CONNECTIONS ** 2


async def test_every_place_is_given_out_before_a_call_waits_and_the_first_to_wait_is_served_first(monkeypatch):
    provider = Provider()
    async with loopback(provider) as server:
        adapter = OpenAIAdapter(server.url, "", max_connections=SHARD_CONNECTIONS + 8)
        monkeypatch.setattr(adapter, "_timeout", lambda model: httpx.Timeout(60, pool=0.2))
        async with holding(adapter, server, SHARD_CONNECTIONS + 8) as calls:
            with pytest.raises(ProviderError) as refused:
                await adapter.complete(ask())
            assert refused.value.code == "gateway_overloaded"  # as with one pool: nothing was sent
            assert server.connections == len(server.received) == SHARD_CONNECTIONS + 8

            monkeypatch.setattr(adapter, "_timeout", lambda model: httpx.Timeout(60, pool=60))
            done: list[int] = []

            async def waits(number: int) -> None:
                await adapter.complete(ask())
                done.append(number)

            waiting = [asyncio.create_task(waits(i)) for i in range(3)]
            await asyncio.sleep(0.05)
            assert done == []
            waiting[0].cancel()  # one that leaves while it waits takes nothing with it
            for held in (calls[0], calls[-1]):  # a place in either shard serves whoever waits longest
                held.cancel()
            await asyncio.gather(*waiting, return_exceptions=True)
            assert done == [1, 2]
        assert_no_place_is_lost(split(adapter))
        await adapter.close()


@pytest.mark.parametrize("ends", ["served", "cut_off", "closed", "timeout", "hang_up", "stream_left", "refused"])
async def test_a_call_gives_its_place_back_however_it_ends(monkeypatch, ends):
    replies = {"cut_off": CUT_OFF_BODY, "closed": None, "timeout": Held(3600), "hang_up": Held(3600)}
    async with loopback(lambda served, body: replies.get(ends, REPLY)) as server:
        adapter = OpenAIAdapter(server.url if ends != "refused" else "http://127.0.0.1:1", "", max_connections=1)
        if ends == "timeout":
            monkeypatch.setattr(adapter, "_timeout", lambda model: httpx.Timeout(0.05, pool=1))
        for _ in range(3):  # each needs the one place there is
            if ends == "stream_left":
                request = adapter._client.build_request("POST", "/x", json={"messages": [{"content": "hi"}]})
                response = await adapter._client.send(request, stream=True)
                assert split(adapter).calls == 1
                await response.aclose()
                await response.aclose()  # a second close gives nothing back twice
            elif ends == "hang_up":
                call = asyncio.create_task(adapter.complete(ask()))
                await until(lambda: split(adapter).calls == 1)
                await asyncio.sleep(0.02)
                call.cancel()
                await asyncio.gather(call, return_exceptions=True)
            else:
                with contextlib.suppress(ProviderError):
                    await adapter.complete(ask())
            assert_no_place_is_lost(split(adapter))
        await adapter.close()


async def test_a_body_that_breaks_off_while_it_is_read_gives_its_place_back_before_anyone_closes_it():
    async with loopback(lambda served, body: CUT_OFF_BODY) as server:
        adapter = OpenAIAdapter(server.url, "", max_connections=1)
        request = adapter._client.build_request("POST", "/x", json={"messages": [{"content": "hi"}]})
        response = await adapter._client.send(request, stream=True)
        with pytest.raises(httpx.RemoteProtocolError):
            async for _ in response.aiter_raw():
                pass
        assert_no_place_is_lost(split(adapter))
        await adapter.close()


@pytest.mark.parametrize("step", range(15))
async def test_a_call_cancelled_at_any_step_loses_no_place(step):
    """httpcore itself does lose one: cancelled while an expired connection closes, its new one is never freed."""
    async with loopback(lambda served, body: REPLY) as server:
        transport = SplitTransport(1)
        transport._limits = httpx.Limits(max_connections=None, keepalive_expiry=0.01)
        async with httpx.AsyncClient(transport=transport, timeout=httpx.Timeout(5, pool=0.5)) as client:
            body = {"messages": [{"content": "hi"}]}
            await client.post(server.url, json=body)
            await asyncio.sleep(0.03)  # its connection has expired
            call = asyncio.create_task(client.post(server.url, json=body))
            for _ in range(step):
                await asyncio.sleep(0)
            call.cancel()
            await asyncio.gather(call, return_exceptions=True)
            assert_no_place_is_lost(transport)
            assert (await client.post(server.url, json=body)).status_code == 200


async def test_calls_cancelled_at_random_under_load_lose_no_place():
    rng = random.Random(7)
    async with loopback(lambda served, body: Held(rng.random() * 0.02, REPLY)) as server:
        adapter = OpenAIAdapter(server.url, "", max_connections=40)

        async def one() -> None:
            await asyncio.sleep(rng.random() * 0.1)
            with contextlib.suppress(TimeoutError):
                async with asyncio.timeout(rng.random() * 0.06):
                    await adapter.complete(ask())

        for _ in range(4):
            await asyncio.gather(*(one() for _ in range(150)))
            assert_no_place_is_lost(split(adapter))
        await asyncio.gather(*(adapter.complete(ask()) for _ in range(40)))
        await adapter.close()


async def test_few_calls_share_few_connections():
    async with loopback(lambda served, body: REPLY) as server:
        adapter = OpenAIAdapter(server.url, "")
        for _ in range(5):
            await asyncio.gather(*(adapter.complete(ask()) for _ in range(4)))
        assert server.connections == 4  # kept, and found again
        assert len(split(adapter)._shards) == 1
        await adapter.close()


async def test_the_connections_a_burst_leaves_are_closed_once_they_have_expired():
    now = [0.0]
    async with loopback(lambda served, body: Held(0.1, REPLY)) as server:
        async with httpx.AsyncClient(transport=SplitTransport(100, clock=lambda: now[0])) as client:
            body = {"messages": [{"content": "hi"}]}
            await asyncio.gather(*(client.post(server.url, json=body) for _ in range(70)))
            assert len(server._open) == 70
            now[0] = 4.0
            await client.post(server.url, json=body)
            assert len(server._open) == 70
            now[0] = 6.0
            await client.post(server.url, json=body)
            await until(lambda: len(server._open) <= SHARD_CONNECTIONS)
            await until(lambda: not client._transport._closing)
            await asyncio.gather(*(client.post(server.url, json=body) for _ in range(70)))  # and open again


async def test_a_shard_in_use_is_not_dropped_however_long_ago_a_call_last_ended_on_it():
    now, provider = [0.0], Provider()
    async with loopback(provider) as server:
        transport = SplitTransport(100, clock=lambda: now[0])
        async with httpx.AsyncClient(transport=transport, timeout=30) as client:
            body = {"messages": [{"content": "hi"}]}
            await client.post(server.url, json=body)
            now[0] = 3.0
            running = asyncio.create_task(client.post(server.url, json={"messages": [{"content": "hold"}]}))
            await until(lambda: len(server.received) == 2)
            now[0] = 60.0
            await client.post(server.url, json=body)
            assert len(transport._shards) == 1 and not running.done()
            running.cancel()
            await asyncio.gather(running, return_exceptions=True)
        assert_no_place_is_lost(transport)


async def test_a_call_neither_waits_for_the_close_of_an_unused_shard_nor_fails_with_it(caplog):
    now = [0.0]
    async with loopback(lambda served, body: REPLY) as server:
        transport = SplitTransport(100, clock=lambda: now[0])
        async with httpx.AsyncClient(transport=transport) as client:
            body = {"messages": [{"content": "hi"}]}
            await client.post(server.url, json=body)
            closing = asyncio.Event()

            async def fails_late() -> None:
                await closing.wait()
                raise RuntimeError("cannot close")

            unused = transport._shards[0]
            unused.client.aclose = fails_late
            now[0] = 6.0
            async with asyncio.timeout(10):
                assert (await client.post(server.url, json=body)).status_code == 200
            assert transport._closing and unused not in transport._shards
            asyncio.get_running_loop().call_later(0.1, closing.set)
        assert "cannot close" in caplog.text  # closing the adapter waited for it
        assert_no_place_is_lost(transport)


async def test_a_shard_that_cannot_be_made_loses_no_place(monkeypatch):
    monkeypatch.setenv("ALL_PROXY", "nonsense://x")
    transport = SplitTransport(2)
    for _ in range(3):
        with pytest.raises(ValueError, match="proxy"):
            await transport.handle_async_request(httpx.Request(
                "GET", "http://127.0.0.1:1", extensions={"timeout": {"pool": 1}}))
    assert_no_place_is_lost(transport)


async def test_calls_go_through_the_environment_s_proxy_and_past_it_for_no_proxy(monkeypatch):
    async with loopback(lambda served, body: REPLY) as proxy, loopback(lambda served, body: REPLY) as server:
        monkeypatch.setenv("HTTP_PROXY", proxy.url)
        monkeypatch.setenv("NO_PROXY", "")
        through = OpenAIAdapter("http://provider.invalid/v1", "")
        await through.complete(ask())
        assert (len(proxy.received), len(server.received)) == (1, 0)
        monkeypatch.setenv("NO_PROXY", "127.0.0.1")
        past = OpenAIAdapter(server.url, "")
        await past.complete(ask())
        assert (len(proxy.received), len(server.received)) == (1, 1)
        await through.close()
        await past.close()


async def test_closing_the_adapter_closes_every_connection():
    async with loopback(lambda served, body: Held(0.1, REPLY)) as server:
        adapter = OpenAIAdapter(server.url, "")
        await asyncio.gather(*(adapter.complete(ask()) for _ in range(70)))
        assert len(server._open) == 70
        await adapter.close()
        await until(lambda: not server._open)
