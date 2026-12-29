"""Once a provider has answered with a status, the status decides, whatever becomes of the body behind it.

httpx reads the body before it hands over the response, and raises when it cannot. A 429 whose compression was
broken, or whose connection dropped after its head, was then "a call that may have run": the caller was charged its
bound and the call went to no other provider, though the provider had refused it and bills no error status. From
Claude it was "an error inside the gateway", and from the embeddings API a 500. A 200 is the other half of the rule:
the provider took the call, so an answer nobody can read may be billed, as when the connection drops there.
"""
import asyncio
import gc
import json
import zlib

import httpx
import httpx2
import pytest

from app.adapters.anthropic import AnthropicAdapter
from app.adapters.base import UNSURE
from app.adapters.errors import FailureKind, ProviderError
from app.adapters.openai import OpenAIAdapter
from app.adapters.vllm import VLLMAdapter
from app.budget.ledger import to_nanos
from app.core.config import settings
from app.gateway.models import InferRouteRequest
from app.rag.embeddings import RAGEmbeddingService
from app.resilience.billable_attempts import collect_billable_attempts
from app.resilience.call_progress import tracking_progress
from app.routing.health_checker import HealthChecker
from app.routing.provider_registry import ProviderRegistry
from app.routing.replicas import Replica, ReplicaPool, VLLMReplicaAdapter
from tests.adapters.loopback_server import Abrupt, Held, loopback
from tests.adapters.loopback_server import answer as whole_answer
from tests.adapters.anthropic_fake import message, sse_body, sse_events, text
from tests.gateway.app_harness import FakeAdapter, reply
from tests.gateway.conftest import harness  # noqa: F401 - the fixture
from tests.gateway.test_budget_routes import month_ledger
from tests.gateway.test_embedding_attempts import BOUND_TOKENS, ROUTES, TEXT, USD_PER_TOKEN, _capped_key, _embeddings_from
from tests.virtual_time import run_in_virtual_time

GPT, SONNET = "gpt-4o-mini", "claude-sonnet-5-5"
KINDS = pytest.mark.parametrize("kind", ["openai", "anthropic"])
STREAM = pytest.mark.parametrize("stream", [False, True], ids=["plain", "stream"])
LIBRARY = {"openai": httpx, "vllm": httpx, "anthropic": httpx2}
MODEL = {"openai": GPT, "vllm": GPT, "anthropic": SONNET}


def broken(library, status: int, how: str, **headers: str):
    """An answer with `status` whose body cannot be read: `how` is "corrupt", "dropped" or "stalled"."""
    class Body(library.AsyncByteStream):
        async def __aiter__(self):
            yield b"\xff not gzip"
            raise {"corrupt": library.ReadError, "dropped": library.ReadError, "stalled": library.ReadTimeout}[how]("x")

    if how == "corrupt":
        headers["content-encoding"] = "gzip"
    return library.Response(status, headers={"content-type": "application/json", **headers}, stream=Body())


def adapter_for(kind: str, answer) -> OpenAIAdapter | AnthropicAdapter:
    """The real adapter of `kind`, every request of it answered by `answer(library)`."""
    library = LIBRARY[kind]
    transport = library.MockTransport(lambda request: answer(library))
    if kind == "anthropic":
        calls, probes = httpx2.AsyncClient(transport=transport), httpx2.AsyncClient(transport=transport)
        return AnthropicAdapter("http://claude.test", "k", http_client=calls, probe_http_client=probes)
    cls = OpenAIAdapter if kind == "openai" else VLLMAdapter
    return cls("http://t/v1", "", provider_id=kind, model_mapping={"auto": GPT, "default": GPT}, transport=transport)


async def failure(adapter, model: str, stream: bool) -> ProviderError:
    request = InferRouteRequest(model=model, messages=[{"role": "user", "content": "hi"}], stream=stream)
    with pytest.raises(ProviderError) as e:
        if stream:
            [_ async for _ in adapter.stream(request)]
        else:
            await adapter.complete(request)
    return e.value


# -- an error status ------------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["plain", "stream"])
@pytest.mark.parametrize("how", ["corrupt", "dropped", "stalled"])
@pytest.mark.parametrize("status", [400, 401, 429, 500, 503])
@pytest.mark.parametrize("kind", ["openai", "anthropic"])
async def test_an_error_status_with_a_body_nobody_can_read_is_that_status(kind, status, how, stream):
    error = await failure(adapter_for(kind, lambda library: broken(library, status, how, **{"retry-after": "7"})),
                          MODEL[kind], stream)
    said = ProviderError.from_status(kind, status, "", retry_after_s=7.0)  # from the status and the headers alone
    assert (error.status, error.kind, error.billable) == (said.status, said.kind, False)
    if status in (429, 503):
        assert error.retry_after_s == 7.0


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["plain", "stream"])
@pytest.mark.parametrize("how", ["corrupt", "dropped"])
@pytest.mark.parametrize("kind", ["openai", "anthropic"])
async def test_the_next_provider_answers_and_nothing_is_charged_for_the_refusal(harness, kind, how, stream):  # noqa: F811
    model, patterns = (GPT, ("gpt-*",)) if kind == "openai" else (SONNET, ("claude-*",))
    service = harness.providers(**{kind: (model, patterns, adapter_for(kind, lambda library: broken(library, 500, how)))},
                                vllm=("llama", ("llama*",), FakeAdapter(reply(model="llama", provider="vllm"))))
    harness.open_mode()
    for _ in range(2):  # round robin: one of the two asks the broken provider first
        r = await harness.chat(model="auto", stream=stream)
        assert r.status_code == 200 and '"model":"llama"' in r.text
    assert [row["provider"] for row in harness.usage_rows] == ["vllm", "vllm"]
    assert service._circuit_breakers[kind]._failure_count == 1  # as any 500 of the provider's counts


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["openai", "anthropic"])
async def test_over_a_real_connection_too(kind):
    # MockTransport opens none: here httpcore reads the head, unpacks and gives the connection back.
    head = b"HTTP/1.1 429 Slow down\r\ncontent-type: application/json\r\nretry-after: 7\r\n"
    corrupt = head + b"content-encoding: gzip\r\ncontent-length: 4\r\n\r\n\xff\xff\xff\xff"
    for answer in (corrupt, Abrupt(head + b'content-length: 100\r\n\r\n{"er')):
        async with loopback(lambda served, body, answer=answer: answer) as server:
            adapter = (OpenAIAdapter if kind == "openai" else AnthropicAdapter)(server.url, "k", max_connections=1)
            for stream in (False, True, False):  # one connection: a call that kept it would leave the next none
                error = await failure(adapter, MODEL[kind], stream)
                assert (error.status, error.retry_after_s, error.billable) == (429, 7.0, False)
            await adapter.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["plain", "stream"])
@pytest.mark.parametrize("kind", ["openai", "anthropic"])
@pytest.mark.parametrize("status", [429, 300])
async def test_a_call_cut_off_while_an_error_s_body_stalls_is_not_booked_as_one_that_may_have_run(status, kind, stream):
    # The deadline, or a client that leaves: the provider had refused the call already, and bills no 429.
    head = b"HTTP/1.1 %d No\r\ncontent-type: application/json\r\ncontent-length: 100\r\n\r\n" % status
    request = InferRouteRequest(model=MODEL[kind], messages=[{"role": "user", "content": "hi"}], stream=stream)
    async with loopback(lambda served, body: head + b'{"er') as server:  # and nothing more
        adapter = (OpenAIAdapter if kind == "openai" else AnthropicAdapter)(server.url, "k")
        with collect_billable_attempts() as attempts, tracking_progress() as progress:
            call = asyncio.ensure_future(anext(adapter.stream(request)) if stream else adapter.complete(request))
            async with asyncio.timeout(30):
                while not progress.sent or progress.in_doubt:  # until the status is in  # noqa: ASYNC110 - no event for it
                    await asyncio.sleep(0.005)
            call.cancel()
            await asyncio.gather(call, return_exceptions=True)
        await adapter.close()
    assert call.cancelled() and list(attempts) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["corrupt", "dropped"])
async def test_a_replica_told_to_wait_is_left_alone_and_the_next_call_goes_to_the_other(how):
    def replica(name: str, answer) -> Replica:
        return Replica(replica_id=name, adapter=adapter_for("vllm", answer))

    good = {"id": "c", "model": "m", "choices": [{"message": {"content": "from b"}, "finish_reason": "stop"}]}
    pool = VLLMReplicaAdapter(ReplicaPool(policy="least_outstanding", replicas=[
        replica("a", lambda library: broken(library, 429, how, **{"retry-after": "7"})),
        replica("b", lambda library: library.Response(200, json=good))]))
    error = await failure(pool, GPT, stream=False)
    assert (error.status, error.billable, error.retry_after_s) == (429, False, None)  # b is ready: no wait
    request = InferRouteRequest(model=GPT, messages=[{"role": "user", "content": "hi"}])
    assert [(await pool.complete(request)).content for _ in range(2)] == ["from b", "from b"]


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["corrupt", "dropped"])
@pytest.mark.parametrize("path", ROUTES)
async def test_an_embeddings_error_status_reaches_the_caller_and_costs_nothing(harness, path, how):  # noqa: F811
    _embeddings_from(harness, lambda request: broken(httpx, 429, how, **{"retry-after": "7"}))
    key = await _capped_key(harness)
    r = await harness.request("POST", path, key=key, json=ROUTES[path])
    assert (r.status_code, r.headers["retry-after"], r.headers["x-inferroute-billed"]) == (429, "7", "no")
    assert harness.usage_rows == [] and await month_ledger(harness) == (0, 0)


# -- how long, and how much, of an error's body is waited for -------------------------------------


def adapter_answered_by(kind: str, status: int, body, **headers: str):
    """The real adapter of `kind`, every request answered `status` with the pieces `body()` yields, and the closed ones."""
    library, closed = LIBRARY[kind], []

    class Body(library.AsyncByteStream):
        def __aiter__(self):
            return body()

        async def aclose(self):
            closed.append(self)

    headers = {"content-type": "application/json", "retry-after": "7", **headers}
    return adapter_for(kind, lambda library: library.Response(status, headers=headers, stream=Body())), closed


@STREAM
@KINDS
@pytest.mark.parametrize("pause_s", [0.5, 3600], ids=["drips", "stalls"])
def test_an_error_s_body_is_waited_for_two_seconds(kind, stream, pause_s):
    # A 429 that stalled kept the next provider waiting for the read timeout, 120 s; one that dripped, for the deadline.
    async def body():
        while True:
            yield b" "
            await asyncio.sleep(pause_s)

    async def refused_after() -> tuple[int, float | None, bool, float, int]:
        adapter, closed = adapter_answered_by(kind, 429, body)
        began = asyncio.get_running_loop().time()
        error = await failure(adapter, MODEL[kind], stream)
        return error.status, error.retry_after_s, error.billable, asyncio.get_running_loop().time() - began, len(closed)

    assert run_in_virtual_time(refused_after()) == (429, 7.0, False, pytest.approx(2.0), 1)


@pytest.mark.asyncio
@STREAM
@KINDS
async def test_an_error_s_body_without_an_end_is_left_at_64_kib(kind, stream):
    sent = 0

    async def body():
        nonlocal sent
        for _ in range(1024):  # 1 MiB stands for no end: read whole, it fails the test and not the machine
            sent += 1024
            yield b"x" * 1024

    adapter, closed = adapter_answered_by(kind, 429, body)
    error = await failure(adapter, MODEL[kind], stream)
    assert (error.status, error.retry_after_s, error.billable) == (429, 7.0, False)
    assert sent == 65 * 1024 and len(closed) == 1


@pytest.mark.asyncio
@KINDS
@pytest.mark.parametrize("over, said", [(0, True), (1, False)])
async def test_an_error_s_body_of_64_kib_is_still_read_and_part_of_a_longer_one_is_not_shown(kind, over, said):
    written = json.dumps({"type": "error", "error": {"type": "invalid_request_error", "message": "no such tool"}}).encode()

    async def body():
        yield written
        yield b" " * (64 * 1024 - len(written) + over)

    error = await failure(adapter_answered_by(kind, 400, body)[0], MODEL[kind], stream=False)
    assert error.status == 400 and ("no such tool" in error.message) is said


@pytest.mark.asyncio
@KINDS
async def test_a_body_that_cannot_be_unpacked_is_closed_by_the_gateway(kind):
    # httpx leaves it open: its connection came back only when the response was collected.
    async def body():
        yield b"not gzip"

    adapter, closed = adapter_answered_by(kind, 500, body, **{"content-encoding": "gzip"})
    gc.disable()
    try:
        assert (await failure(adapter, MODEL[kind], stream=False)).status == 500
        assert len(closed) == 1
    finally:
        gc.enable()


# -- a redirect -----------------------------------------------------------------------------------


@pytest.mark.asyncio
@STREAM
@KINDS
@pytest.mark.parametrize("how", ["whole", "corrupt", "dropped", "stalled"])
@pytest.mark.parametrize("status", [300, 307])  # the first status that is no reply, and a common one
async def test_a_redirect_nobody_follows_ran_nothing(kind, status, how, stream):
    # One with a broken body was "a call that may have run", and so was any that answered a stream.
    def redirect(library):
        return library.Response(status, text="moved") if how == "whole" else broken(library, status, how)

    error = await failure(adapter_for(kind, redirect), MODEL[kind], stream)
    assert (error.status, error.kind, error.billable) == (502, FailureKind.PROVIDER, False)
    if kind == "openai":  # the SDK words Claude's
        assert error.message == f"it answered with a redirect (HTTP {status})"


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["whole", "corrupt", "dropped"])
@pytest.mark.parametrize("path", ROUTES)
@pytest.mark.parametrize("status", [300, 307])
async def test_an_embeddings_redirect_costs_nothing(harness, status, path, how):  # noqa: F811
    _embeddings_from(harness, lambda request: httpx.Response(status, headers={"location": "/v2"}, text="moved")
                     if how == "whole" else broken(httpx, status, how, location="/v2"))
    key = await _capped_key(harness)
    r = await harness.request("POST", path, key=key, json=ROUTES[path])
    assert (r.status_code, r.headers["x-inferroute-billed"]) == (502, "no")
    assert "redirect" in r.text
    assert harness.usage_rows == [] and await month_ledger(harness) == (0, 0)


CORRUPT = b"content-encoding: gzip\r\ncontent-length: 4\r\n\r\n\xff\xff\xff\xff"
CLAUDES = whole_answer(sse_body(sse_events(message(text("from there")))), "text/event-stream")


def redirecting(then):
    """A server's replies: a 307 to itself, its body corrupt, then `then`."""
    asked = []

    def reply_to(served: int, body: dict):
        asked.append(body)
        return b"HTTP/1.1 307 Over there\r\nlocation: /elsewhere\r\n" + CORRUPT if len(asked) == 1 else then

    return reply_to


@pytest.mark.asyncio
@STREAM
async def test_a_redirect_claudes_client_follows_leaves_the_verdict_to_the_next_answer(stream):
    request = InferRouteRequest(model=SONNET, messages=[{"role": "user", "content": "hi"}], stream=stream)
    async with loopback(redirecting(CLAUDES)) as server:
        adapter = AnthropicAdapter(server.url, "k")
        reply_ = [e async for e in adapter.stream(request)][-1].reply if stream else await adapter.complete(request)
        assert reply_.content == "from there" and len(server.received) == 2
        await adapter.close()
    async with loopback(redirecting(b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n" + CORRUPT)) as server:
        adapter = AnthropicAdapter(server.url, "k")
        error = await failure(adapter, SONNET, stream)
        assert (error.status, error.unanswered, len(server.received)) == (502, True, 2)
        await adapter.close()


@pytest.mark.asyncio
@STREAM
@pytest.mark.parametrize("then", [Held(60), b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n\r\n"],
                         ids=["no answer yet", "a 200's head"])
async def test_a_call_cut_off_after_a_redirect_was_followed_is_booked(then, stream):
    # The redirect had refused the first request; the second is one that may be run.
    request = InferRouteRequest(model=SONNET, messages=[{"role": "user", "content": "hi"}], stream=stream)
    async with loopback(redirecting(then)) as server:
        adapter = AnthropicAdapter(server.url, "k")
        with collect_billable_attempts() as attempts:
            await cut_off_once(lambda: len(server.received) == 2,
                               anext(adapter.stream(request)) if stream else adapter.complete(request))
        await adapter.close()
    assert [attempt.unanswered for attempt in attempts] == [True]


async def cut_off_once(ready, call) -> None:
    """Cancel `call` a moment after `ready()`, as a deadline or a client that leaves does."""
    call = asyncio.ensure_future(call)
    async with asyncio.timeout(30):
        while not ready():  # noqa: ASYNC110 - no event for it
            await asyncio.sleep(0.005)
    await asyncio.sleep(0.1)  # what the server wrote has been read
    call.cancel()
    await asyncio.gather(call, return_exceptions=True)
    assert call.cancelled()


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["openai", "embeddings"])
async def test_the_other_clients_follow_no_redirect(kind):
    async with loopback(redirecting(whole_answer({"never": "asked for"}))) as server:
        client = OpenAIAdapter(server.url, "k") if kind == "openai" else RAGEmbeddingService(server.url, "k")
        with pytest.raises(ProviderError) as e:
            if kind == "openai":
                await client.complete(InferRouteRequest(model=GPT, messages=[{"role": "user", "content": "hi"}]))
            else:
                await client.embed_with_usage(["x"])
        await client.close()
    assert (e.value.status, e.value.billable, len(server.received)) == (502, False, 1)


# -- an embeddings call cut off -------------------------------------------------------------------

HEAD = b"content-type: application/json\r\ncontent-length: 100\r\n\r\n{"  # and no more of the body
CUTS = pytest.mark.parametrize("then, booked", [
    (b"HTTP/1.1 429 Slow down\r\n" + HEAD, False), (b"HTTP/1.1 300 Choose\r\n" + HEAD, False), (b"HTTP/1.1 200 OK\r\n" + HEAD, True), (Held(60), True)],
    ids=["a 429 stalls", "a 300 stalls", "a 200 stalls", "no answer"])


@pytest.mark.asyncio
@CUTS
async def test_an_embeddings_call_cut_off_is_booked_unless_it_was_refused(then, booked):
    async with loopback(lambda served, body: then) as server:
        client = RAGEmbeddingService(server.url, "k")
        with collect_billable_attempts() as attempts:
            await cut_off_once(lambda: server.received, client.embed_with_usage(["x"], model="m"))
        await client.close()
    assert [(attempt.unanswered, attempt.model) for attempt in attempts] == [(True, "m")] * booked


@pytest.mark.asyncio
@CUTS
@pytest.mark.parametrize("path", ["chat", "/v1/rag/upsert"])
async def test_a_deadline_that_cuts_an_embedding_off_charges_it_unless_it_was_refused(
        harness, monkeypatch, path, then, booked):  # noqa: F811
    chat = path == "chat"
    model = harness.sonnet(reply())
    # Under the 2 s that an error's body is waited for, and long enough for a slow machine to have read the status.
    monkeypatch.setattr(settings, "tenant_write_deadline_s", 1.5)
    async with loopback(lambda served, body: then) as server:
        _embeddings_from(harness, None, base_url=server.url)
        key = await _capped_key(harness)
        r = await (harness.chat(key, namespace="kb", max_tokens=5, headers={"X-Request-Timeout": "1.5"},
                                messages=[{"role": "user", "content": TEXT}]) if chat
                   else harness.request("POST", path, key=key, json=ROUTES[path]))
        assert (r.status_code, len(server.received), model.requests) == (504, 1, [])
    # A chat's header speaks of its model call, and none was made, whatever became of its retrieval's embedding.
    assert r.headers["x-inferroute-billed"] == ("maybe" if booked and not chat else "no")
    assert [row["routing_decision"] for row in harness.usage_rows] == ["attempt:unanswered"] * booked
    charged = to_nanos(BOUND_TOKENS * USD_PER_TOKEN, round_up=True) if booked else 0
    assert await month_ledger(harness) == (charged, 0)


# -- a 200 ----------------------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["plain", "stream"])
@pytest.mark.parametrize("kind", ["openai", "anthropic"])
async def test_a_200_unreadable_from_its_first_byte_may_be_billed_and_goes_to_no_other_provider(harness, kind, stream):  # noqa: F811
    other = FakeAdapter(reply(model="llama", provider="vllm"))
    model, patterns = (GPT, ("gpt-*",)) if kind == "openai" else (SONNET, ("claude-*",))
    harness.providers(**{kind: (model, patterns, adapter_for(kind, lambda library: broken(library, 200, "corrupt")))},
                      vllm=("llama", ("llama*",), other))
    harness.open_mode()
    r = await harness.chat(model=model, stream=stream)
    assert (r.status_code, r.headers["x-inferroute-billed"]) == (502, "maybe")
    assert "could not be unpacked" in r.text and "gateway" not in r.text
    [row] = harness.usage_rows
    assert (row["provider"], row["routing_decision"], row["cost_status"]) == (kind, "attempt:unanswered", "unknown")
    assert other.requests == []


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ROUTES)
async def test_an_embeddings_200_nobody_can_read_is_charged_its_bound_as_a_dropped_one_is(harness, path):  # noqa: F811
    _embeddings_from(harness, lambda request: broken(httpx, 200, "corrupt"))
    key = await _capped_key(harness)
    r = await harness.request("POST", path, key=key, json=ROUTES[path])
    assert (r.status_code, r.headers["x-inferroute-billed"]) == (502, "maybe")
    [row] = harness.usage_rows
    assert (row["routing_decision"], row["cost_status"]) == ("attempt:unanswered", "unknown")
    assert await month_ledger(harness) == (to_nanos(BOUND_TOKENS * USD_PER_TOKEN, round_up=True), 0)


def packed(body: bytes, wbits: int = 31) -> bytes:
    """`body` compressed, all of it readable before the last 4 bytes (gzip: half its trailer) come."""
    packer = zlib.compressobj(wbits=wbits)
    return packer.compress(body) + packer.flush(zlib.Z_SYNC_FLUSH) + packer.flush()


def cut_short(kind: str, encoding: str, keep: slice) -> httpx.Response | httpx2.Response:
    """A 200 of `kind`, compressed and cut to `keep`, its Content-Length that of what is left."""
    whole = (sse_body(sse_events(message(text("hello")))) if kind == "anthropic"
             else json.dumps({"data": [{"index": 0, "embedding": [0.1]}], "usage": {"prompt_tokens": 1}}).encode()
             if kind == "embeddings" else json.dumps(GOOD).encode())
    body = packed(whole, 31 if encoding == "gzip" else 15)[keep]
    library = httpx2 if kind == "anthropic" else httpx
    headers = {"content-encoding": encoding, "content-type": "text/event-stream" if kind == "anthropic" else "application/json"}

    class Body(library.AsyncByteStream):
        async def __aiter__(self):
            yield body

    return library.Response(200, headers={**headers, "content-length": str(len(body))}, stream=Body())


GOOD = {"id": "c", "model": "m", "choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}]}


@pytest.mark.asyncio
@pytest.mark.parametrize("arrived", [1, 40], ids=["one byte", "most of it"])
@pytest.mark.parametrize("encoding", ["gzip", "deflate"])
@pytest.mark.parametrize("kind", ["openai", "anthropic", "embeddings"])
async def test_a_200_whose_compression_ends_early_may_be_billed(kind, encoding, arrived):
    # httpx hands over what it unpacked, as if it were all: to OpenAI's client it was "unreadable", free, and asked again.
    def server(library=None):
        return cut_short(kind, encoding, slice(0, arrived))

    if kind == "embeddings":
        client = RAGEmbeddingService("http://t/v1", "k", transport=httpx.MockTransport(lambda request: server()))
        with pytest.raises(ProviderError) as e:
            await client.embed_with_usage(["x"])
        error = e.value
    else:
        error = await failure(adapter_for(kind, server), MODEL[kind], stream=False)
    assert (error.status, error.unanswered) == (502, True)
    if (kind, encoding) != ("anthropic", "deflate"):  # httpx2 does not see that one: "ended before Claude had finished it"
        assert "could not be unpacked" in error.message


@pytest.mark.asyncio
async def test_a_whole_answer_whose_compression_lacks_its_last_bytes_is_served():
    request = InferRouteRequest(model=GPT, messages=[{"role": "user", "content": "hi"}])
    adapter = adapter_for("openai", lambda library: cut_short("openai", "gzip", slice(0, -4)))
    assert (await adapter.complete(request)).content == "hello"


@pytest.mark.asyncio
@pytest.mark.parametrize("body, headers", [
    (b"<html>", {}), (b"", {}), (b"[1]", {}), (b'{"choices": [', {}), (packed(b"<html>"), {"content-encoding": "gzip"})],
    ids=["a page", "nothing", "a list", "half an object", "a packed page"])
async def test_a_200_that_is_whole_and_no_json_object_may_be_billed(body, headers):
    """The provider took the call, whatever it wrote (MONEY-S1). It used to be told as free, and sent on."""
    error = await failure(adapter_for("openai", lambda library: library.Response(
        200, headers=headers, content=body)), GPT, stream=False)
    assert (error.status, error.unanswered, error.billed, error.model) == (502, True, None, GPT)
    assert "unreadable" in error.message


@pytest.mark.asyncio
async def test_a_packed_200_with_no_body_at_all_may_be_billed():
    error = await failure(adapter_for("openai", lambda library: cut_short("openai", "gzip", slice(0, 0))), GPT, stream=False)
    assert (error.status, error.unanswered) == (502, True)


# -- the health check -----------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["corrupt", "dropped"])
@pytest.mark.parametrize("status, hosted, self_hosted", [
    # A self-hosted server's list says which model it serves: without it, up is not known to be of use.
    (200, True, UNSURE), (401, UNSURE, UNSURE), (429, True, True), (503, None, False)])
async def test_a_probe_judges_the_status_of_a_models_list_it_cannot_read(status, hosted, self_hosted, how):
    verdicts = [await adapter_for(kind, lambda library: broken(library, status, how)).health_check()
                for kind in ("openai", "anthropic", "vllm")]
    assert verdicts == [hosted, hosted, self_hosted]


@pytest.mark.parametrize("status, hosted, self_hosted", [
    # A list that does not come in time is one the server did not give: vLLM's is needed, a hosted API's is not.
    (200, True, False), (300, UNSURE, UNSURE), (401, UNSURE, UNSURE), (429, True, True), (503, None, False)])
def test_a_probe_does_not_wait_for_the_body_of_an_answer_it_judges_by_its_status(status, hosted, self_hosted):
    async def never():
        yield b"{"
        await asyncio.Event().wait()

    async def probed(kind: str) -> tuple[object, float]:
        registry = ProviderRegistry(strategy_name="round_robin")
        registry.register(kind, adapter_answered_by(kind, status, never)[0], base_url="", default_model=GPT, model_patterns=())
        began = asyncio.get_running_loop().time()
        verdict = await HealthChecker(registry, timeout_s=5.0)._probe(registry.get_all()[0])
        return verdict, asyncio.get_running_loop().time() - began

    for kind, verdict in (("openai", hosted), ("anthropic", hosted), ("vllm", self_hosted)):
        waited = 5.0 if (kind, status) == ("vllm", 200) else 0.0
        assert run_in_virtual_time(probed(kind)) == (verdict, pytest.approx(waited)), kind


@pytest.mark.asyncio
@pytest.mark.parametrize("body", [b"<html>Sign in</html>", b'["a list"]', b"[" * 1_000_000], ids=["html", "no object", "deep"])
async def test_a_models_list_that_is_no_list_leaves_a_vllm_server_a_last_resort(body):
    assert await adapter_for("vllm", lambda library: library.Response(200, content=body)).health_check() is UNSURE
