"""A stop of the gateway ends the calls still running itself, and says to each caller what it was billed.

The server used to cancel them: a plain call got a bare text 500, which the
OpenAI SDK repeats by itself, at another instance, and the tenant paid twice;
a stream just ended; and the usage row could be missing. Here end() stands
for the moment the stop's time for the calls is over
(tests/test_stop_of_a_process.py runs the real process).
"""
import asyncio
import json
import time

import anyio
import httpx
import pytest

from app.adapters.stream_events import StreamEnd, StreamStart, TextDelta
from app.budget.ledger import to_nanos
from app.core.config import settings
from app.core.open_calls import OpenCalls, cancelled_by_stop
from app.gateway.billing_signal import BilledHeaderMiddleware, mark_billed
from app.gateway.middleware import StopMiddleware
from app.gateway.streaming import ChatCompletionStream, drain_finishing_streams
from app.main import app
from app.mcp.gateway import MCPGateway, MCPNoAnswer, MCPStopped
from app.mcp.registry import MCPRegistry
from app.observability.access_log import AccessLogMiddleware
from app.resilience.call_progress import request_went_out
from tests.gateway.app_harness import SONNET, reply, until
from tests.gateway.test_budget_routes import month_ledger
from tests.gateway.test_call_deadline import CHAT, SlowAdapter, _call_and_leave, _capped, _month
from tests.gateway.test_embedding_attempts import BOUND_TOKENS, ROUTES, TEXT, USD_PER_TOKEN, _answers, _embeddings_from
from tests.gateway.test_embedding_attempts import _capped_key as _embeddings_key
from tests.gateway.test_embedding_attempts import _StoreDown
from tests.gateway.test_mcp_fair_share import invoke, issue, tool  # noqa: F401 - a fixture
from tests.gateway.test_stream_lifecycle import REPLY, SCOPE, Books, _body_of, _left_mid_stream, opened, receive, response
from tests.mcp.http_server import HTTPTool

pytestmark = pytest.mark.asyncio
WITHIN_S = 20  # far more than any of it takes: reached only by a call that the stop did not end


@pytest.fixture
def stop():
    yield app.state.open_calls
    app.state.open_calls.begin()


async def _stopped(call: asyncio.Task, started: asyncio.Event, stop) -> httpx.Response:
    async with asyncio.timeout(WITHIN_S):
        await started.wait()
        assert stop.end() == 1
        r = await call
        await stop.finished()
    return r


def _is_maybe(r: httpx.Response, code: str = "gateway_stopped_maybe_billed") -> bool:
    error = r.json()["error"]
    return ((r.status_code, error["code"], error["billed"]) == (504, code, "maybe")
            and (r.headers["x-inferroute-billed"], r.headers["x-should-retry"]) == ("maybe", "false")
            and bool(r.headers["x-request-id"]))


def _is_free(r: httpx.Response) -> bool:
    return ((r.status_code, r.json()["error"]["code"]) == (503, "gateway_stopping")
            and (r.headers["x-inferroute-billed"], r.headers["retry-after"]) == ("no", "1")
            and "x-should-retry" not in r.headers and bool(r.headers["x-request-id"]))


@pytest.mark.parametrize("stream", [False, True], ids=["plain", "a stream that has not begun"])
async def test_a_call_a_provider_has_is_ended_booked_and_not_to_be_repeated(harness, stop, stream):
    adapter = SlowAdapter(went_out=True)
    harness.providers(anthropic=(*SONNET, adapter))
    if stream:
        async def waits(request, extra_headers=None):
            yield await SlowAdapter.complete(adapter, request)
        adapter.stream = waits
    key = await _capped(harness)
    r = await _stopped(asyncio.create_task(harness.chat(key, max_tokens=50, stream=stream)), adapter.started, stop)
    assert _is_maybe(r) and "deploy" in r.json()["error"]["message"]
    assert len(adapter.requests) == 1 and adapter.cancelled
    [row] = harness.usage_rows
    spent, held = await _month(harness)
    assert row["routing_decision"] == "attempt:unanswered" and spent == to_nanos(row["charged_usd"]) > 0 == held


async def test_a_call_no_provider_got_costs_nothing_and_may_be_sent_again(harness, stop):
    adapter = SlowAdapter(went_out=False)
    harness.providers(anthropic=(*SONNET, adapter))
    key = await _capped(harness)
    r = await _stopped(asyncio.create_task(harness.chat(key, max_tokens=50)), adapter.started, stop)
    assert _is_free(r) and "so nothing was billed" in r.json()["error"]["message"]
    assert harness.usage_rows == [] and await _month(harness) == (0, 0)


async def test_a_call_that_comes_to_its_provider_after_the_end_is_not_sent(harness, stop):
    adapter = harness.sonnet()
    key = await _capped(harness)
    stop.end()
    for stream in (False, True):
        assert _is_free(await harness.chat(key, max_tokens=50, stream=stream))
    assert adapter.requests == [] and await _month(harness) == (0, 0)


async def test_a_call_whose_deadline_or_client_ended_it_is_not_put_down_to_the_stop(harness, stop):
    adapter = SlowAdapter(went_out=False)
    harness.providers(anthropic=(*SONNET, adapter))
    key = await _capped(harness)
    leave = asyncio.Event()
    left = asyncio.create_task(_call_and_leave(key, CHAT, leave))
    await adapter.started.wait()
    leave.set()
    assert (await left)[0]["status"] == 499
    r = await harness.chat(key, max_tokens=50, headers={"X-Request-Timeout": "0.05"})
    assert r.json()["error"]["code"] == "request_deadline_exceeded"

    with anyio.CancelScope() as scope, stop.serving(), cancelled_by_stop(scope) as mark:  # noqa: ASYNC100
        scope.cancel()
        stop.end()
    assert not mark.fired


async def test_a_stream_ends_with_an_error_event_that_says_maybe_billed(harness, stop):
    hangs = asyncio.Event()
    harness.sonnet([StreamStart("m", "claude-sonnet-5-5", usage=reply().usage), TextDelta("Hello"), hangs])
    key = await _capped(harness)
    call = asyncio.create_task(harness.chat(key, max_tokens=50, stream=True))
    await until(lambda: app.state.open_calls._waits and app.state.registry.get_all()[0].adapter.open_streams)
    await asyncio.sleep(0.05)  # the text goes out
    assert stop.end() == 1
    async with asyncio.timeout(WITHIN_S):
        r = await call
    events = [json.loads(line[6:]) for line in r.text.splitlines() if line.startswith("data: {")]
    assert events[1]["choices"][0]["delta"] == {"content": "Hello"} and "[DONE]" not in r.text
    error = events[-1]["error"]
    assert (error["code"], error["billed"]) == ("gateway_stopped_maybe_billed", "maybe")
    assert "The gateway stopped" in error["message"] and "returned" not in error["message"]  # not the provider's doing
    assert [row["routing_decision"] for row in harness.usage_rows] == ["stream:upstream_error"]


async def test_a_stream_the_stop_cut_off_is_no_failure_of_its_provider():
    closes, calls = [], OpenCalls()

    async def send(message):
        pass

    async with asyncio.timeout(WITHIN_S):
        with calls.serving():
            stream = ChatCompletionStream(opened(TextDelta("hi"), asyncio.Event(), closes=closes), Books(),
                                          include_usage=False, started_at=time.monotonic(), keepalive_s=0)
            answer = asyncio.create_task(response(stream)(SCOPE, receive, send))
        await until(lambda: calls._waits)
        calls.end()
        await answer
    (error,) = closes  # what the breaker is told
    assert error.provider_answered


async def test_a_stream_whose_reply_is_whole_ends_as_ever():
    sent, closes, calls = [], [], OpenCalls()
    lingers = asyncio.Event()  # the provider has said all it will, and keeps the connection open

    async def send(message):
        sent.append(message)

    async with asyncio.timeout(WITHIN_S):
        with calls.serving():
            stream = ChatCompletionStream(opened(StreamEnd(REPLY), lingers, closes=closes), Books(),
                                          include_usage=False, started_at=time.monotonic(), keepalive_s=0)
            answer = asyncio.create_task(response(stream)(SCOPE, receive, send))
        await until(lambda: stream.result.reply is not None)
        calls.end()
        await answer
    assert "[DONE]" in _body_of(sent) and closes == [None]


async def test_a_stream_whose_client_left_is_finished_after_the_calls_were_ended():
    """It has a time of its own after them (finishing_streams_grace_s), and then its bill is exact."""
    calls, books, goes_on = OpenCalls(), Books(), asyncio.Event()
    with calls.serving():
        stream = await _left_mid_stream((TextDelta("hi"), goes_on, StreamEnd(REPLY)), books)
    calls.end()
    await asyncio.sleep(0)
    goes_on.set()
    async with asyncio.timeout(WITHIN_S):
        await drain_finishing_streams(WITHIN_S)
    assert stream.result.reply == REPLY and len(books.settled) == 1


@pytest.mark.parametrize("path", ROUTES)
async def test_an_embedding_call_is_ended_and_booked(harness, stop, path):
    started = asyncio.Event()

    async def never(request: httpx.Request) -> httpx.Response:
        started.set()
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    _embeddings_from(harness, never)
    key = await _embeddings_key(harness)
    call = asyncio.create_task(harness.request("POST", path, key=key, json=ROUTES[path]))
    assert _is_maybe(await _stopped(call, started, stop))
    assert [row["routing_decision"] for row in harness.usage_rows] == ["attempt:unanswered"]
    assert await month_ledger(harness) == (to_nanos(BOUND_TOKENS * USD_PER_TOKEN, round_up=True), 0)


async def test_an_embedding_call_that_comes_after_the_end_is_not_made(harness, stop):
    asked = []
    _embeddings_from(harness, lambda request: asked.append(request) or _answers(request))
    key = await _embeddings_key(harness)
    stop.end()
    for path, body in ROUTES.items():
        assert _is_free(await harness.request("POST", path, key=key, json=body))
    assert asked == [] and harness.usage_rows == [] and await month_ledger(harness) == (0, 0)


async def test_a_chat_ended_in_its_retrieval_is_billed_no_and_its_embedding_is_booked(harness, stop):
    adapter = harness.sonnet(reply())
    store = _StoreDown(hangs=True)
    _embeddings_from(harness, _answers, store)
    key = await _embeddings_key(harness)
    call = asyncio.create_task(harness.chat(key, namespace="kb", max_tokens=5,
                                            messages=[{"role": "user", "content": TEXT}]))
    r = await _stopped(call, store.searching, stop)
    assert _is_free(r) and "only the search of its namespace (one embedding) was billed" in r.json()["error"]["message"]  # not "nothing"
    assert adapter.requests == [] and [r["routing_decision"] for r in harness.usage_rows] == ["attempt:unanswered"]


async def test_a_tool_that_has_the_call_may_have_run(harness, stop, tool):  # noqa: F811
    key = await issue(harness, "acme")
    call = asyncio.create_task(invoke(harness, key, "hang"))
    await until(lambda: tool.runs == 1)
    stop.end()
    r = await call
    assert (r.status_code, r.json()["error"]["code"]) == (504, "tool_may_have_run")
    assert r.headers["x-should-retry"] == "false" and "deploy" in r.json()["error"]["message"]
    assert _is_free(await invoke(harness, key))  # and one that comes now is not sent
    assert tool.runs == 1


async def test_a_stop_says_nothing_of_the_tools_replica(monkeypatch):
    """Not a failure of the replica: the one the others' next call would skip."""
    monkeypatch.setattr(settings, "mcp_circuit_breaker_threshold", 1)
    server, registry, calls = HTTPTool(), MCPRegistry(), OpenCalls()
    async with server.serving() as endpoint, asyncio.timeout(WITHIN_S):
        registry.register("search", "r1", endpoint)
        gateway = MCPGateway(registry)
        with calls.serving():
            call = asyncio.create_task(gateway.invoke("search", {"hang": True}, caller="u_a"))
        await until(lambda: server.runs == 1)
        calls.end()
        with pytest.raises(MCPNoAnswer) as raised:
            await call
        assert raised.value.stopped and raised.value.timed_out
        with calls.serving(), pytest.raises(MCPStopped):
            await gateway.invoke("search", {}, caller="u_a")
        assert [r["healthy"] for r in registry.get_status()] == [True] and server.runs == 1
        assert await gateway.invoke("search", {}, caller="u_a") == {"content": ["x"]}


async def test_a_request_whose_body_never_came_is_free(harness, stop):
    key = await _capped(harness)
    asked = asyncio.Event()

    async def body():
        yield b'{"model": '
        asked.set()
        await asyncio.Event().wait()

    # httpx's ASGITransport hands the app each chunk as it comes, as a server does.
    call = asyncio.create_task(harness.request("POST", "/v1/chat/completions", key=key, content=body(),
                                               headers={"content-type": "application/json"}))
    assert _is_free(await _stopped(call, asked, stop))


# ----------------------------------------------------------------------
# What the stop could not end where it waits, the server cancels
# ----------------------------------------------------------------------

def _app(inside, calls: OpenCalls):
    return AccessLogMiddleware(BilledHeaderMiddleware(StopMiddleware(inside, calls)))


async def _cancelled_by_the_server(inside, *, ended: bool = True) -> list[dict]:
    calls, started, sent = OpenCalls(), asyncio.Event(), []
    calls.ended = ended

    async def app_(scope, receive, send):
        started.set()
        await inside(scope, receive, send)

    async def send(message):
        sent.append(message)

    task = asyncio.create_task(_app(app_, calls)({**SCOPE, "app": app, "state": {}}, receive, send))
    await started.wait()
    await asyncio.sleep(0.01)
    assert calls._open == 1
    task.cancel()
    await asyncio.wait([task], timeout=WITHIN_S)
    assert calls._open == 0 and (task.cancelled() or task.exception() is None)
    return [] if task.cancelled() and not sent else sent


def _header(sent: list[dict], name: str) -> str | None:
    return {k.decode().lower(): v.decode() for k, v in sent[0]["headers"]}.get(name)


@pytest.mark.parametrize("billed", ["no", "yes"])
async def test_a_call_the_server_cancels_at_the_end_still_gets_a_reply(billed):
    async def stores(scope, receive, send):
        mark_billed(billed)
        await asyncio.Event().wait()

    sent = await _cancelled_by_the_server(stores)
    assert (sent[0]["status"], json.loads(sent[1]["body"])["error"]["code"]) == (504, "gateway_stopped")
    # How far it got is not known, so it is not repeated even where no provider was paid.
    assert (_header(sent, "x-inferroute-billed"), _header(sent, "x-should-retry")) == (billed, "false")


async def test_what_is_no_call_goes_through_and_is_not_waited_for():
    seen, calls = [], OpenCalls()

    async def inside(scope, receive, send):
        seen.append((scope["type"], calls._open))

    await StopMiddleware(inside, calls)({"type": "lifespan"}, receive, None)
    assert seen == [("lifespan", 0)]


async def test_a_cancel_after_the_reply_began_or_with_no_stop_is_the_servers():
    async def replying(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await asyncio.Event().wait()

    async def waiting(scope, receive, send):
        await asyncio.Event().wait()

    assert [m.get("status") for m in await _cancelled_by_the_server(replying)] == [200]
    assert await _cancelled_by_the_server(waiting, ended=False) == []


async def test_a_call_the_server_cancels_while_its_provider_has_it_is_a_maybe(harness, stop):
    """The end missed it (it had only just gone out, say): the bill of what went out is on its reply all the same."""
    class Unreported(SlowAdapter):
        async def complete(self, request, extra_headers=None):
            request_went_out()
            self.started.set()
            await self.release.wait()

    adapter = Unreported(went_out=True)
    harness.providers(anthropic=(*SONNET, adapter))
    key = await _capped(harness)
    sent: list[dict] = []
    raw = json.dumps(CHAT).encode()
    body = [{"type": "http.request", "body": raw, "more_body": False}]

    async def receive_():
        return body.pop() if body else await receive()

    async def send(message):
        sent.append(message)

    scope = {**SCOPE, "http_version": "1.1", "scheme": "http", "path": "/v1/chat/completions", "query_string": b"",
             "raw_path": b"/v1/chat/completions", "root_path": "", "client": ("127.0.0.1", 5), "server": ("t", 80),
             "headers": [(b"host", b"test"), (b"content-type", b"application/json"),
                         (b"authorization", f"Bearer {key}".encode())]}
    call = asyncio.create_task(app(scope, receive_, send))
    await adapter.started.wait()
    stop.ended = True
    call.cancel()
    await asyncio.wait([call], timeout=WITHIN_S)
    assert (sent[0]["status"], _header(sent, "x-inferroute-billed"), _header(sent, "x-should-retry")) == (
        504, "maybe", "false")


async def test_the_books_are_waited_for_until_the_last_call_is_done():
    calls = OpenCalls()
    done = []

    async def one(seconds):
        with calls.serving():
            await asyncio.sleep(seconds)
            done.append(seconds)

    tasks = [asyncio.create_task(one(seconds)) for seconds in (0.01, 0.1)]
    await asyncio.sleep(0)
    async with asyncio.timeout(WITHIN_S):
        await calls.finished()
    assert done == [0.01, 0.1]
    await asyncio.gather(*tasks)
