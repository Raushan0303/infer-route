"""Every way a tools/call can end, in both versions of the protocol: how often did the tool run, and what is the caller told?

The rule: a call goes to the next replica only when each HTTP reply to it says that no tool got it. A review found
that a call whose tool had answered ran again on the second replica, as the SDK's next question met a session that
was gone. The tool server here writes its HTTP by hand, since a real one ends few calls in these ways.
"""
import asyncio
import json
import socket
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

import httpx2
import pytest
from mcp_types import HEADER_MISMATCH, INTERNAL_ERROR, ErrorData, JSONRPCError, JSONRPCRequest, JSONRPCResponse

from app.core.config import settings
from app.gateway.errors import GatewayError
from app.mcp import connection
from app.mcp.connection import Exchange
from app.mcp.gateway import MCPGateway, MCPNoAnswer, MCPNoRoom, MCPToolError, MCPUnavailable
from app.mcp.registry import MCPRegistry

BOOKED = {"content": ["booked"]}


def http(status: int, body: bytes = b"", kind: str = "text/plain", headers: str = "") -> bytes:
    return (f"HTTP/1.1 {status} X\r\ncontent-type: {kind}\r\ncontent-length: {len(body)}\r\nconnection: close\r\n"
            f"{headers}\r\n").encode() + body


def rpc(message: dict, *, status: int = 200, headers: str = "", **what) -> bytes:
    body = {"jsonrpc": "2.0", "id": message.get("id"), **what}
    return http(status, json.dumps(body).encode(), "application/json", headers)


def json_error(status: int) -> Callable[[dict], bytes]:
    return lambda message: rpc(message, status=status, error={"code": -32600, "message": "Session not found"})


def plain(status: int, **options) -> Callable[[dict], bytes]:
    return lambda message: http(status, **options)


def cut_after(sent: bytes) -> Callable[[dict], bytes]:
    return lambda message: sent  # and the connection closes, as after every reply


def headers_refused(message: dict) -> bytes:
    return rpc(message, status=400, error={"code": HEADER_MISMATCH, "message": "the headers do not fit the tool"})


def more_input(message: dict) -> bytes:
    return rpc(message, result={"resultType": "input_required", "requestState": "s"})


@dataclass
class ToolServer:
    """One tool, "book". `answers`: by method, what it says to the first such request, the second, and so on in place
    of the usual (None: the usual). `never_ran`: the calls, counted from 0, that did not get past its door."""

    modern: bool
    answers: dict[str, list[Callable[[dict], bytes] | None]]
    never_ran: tuple[int, ...] = ()

    def __post_init__(self):
        self.runs = 0
        self._seen: Counter[str] = Counter()

    async def __aenter__(self) -> str:
        self._server = await asyncio.start_server(self._serve, "127.0.0.1", 0)
        return f"http://127.0.0.1:{self._server.sockets[0].getsockname()[1]}/mcp"

    async def __aexit__(self, *_):
        self._server.close()

    async def _serve(self, reader, writer):
        try:
            head = (await reader.readuntil(b"\r\n\r\n")).decode("latin1").lower()
            sizes = [line.partition(":")[2] for line in head.split("\r\n") if line.startswith("content-length:")]
            message = json.loads(await reader.readexactly(int(sizes[0]))) if sizes else {}
            writer.write(self._answer(head.split()[0], message, "last-event-id:" in head))
            await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()

    def _answer(self, verb: str, message: dict, resumes: bool) -> bytes:
        method = message.get("method", "resume" if resumes else verb)
        number = self._seen[method]
        self._seen[method] += 1
        self.runs += method == "tools/call" and number not in self.never_ran
        instead = self.answers.get(method, [])[number:number + 1]
        if instead and instead[0]:
            return instead[0](message)
        if "id" not in message:
            return http(202) if verb == "post" else http(405)
        extra = {"resultType": "complete", "ttlMs": 0, "cacheScope": "private"} if self.modern else {}
        about = {"capabilities": {"tools": {}}, "serverInfo": {"name": "x", "version": "1"}}
        if method == "server/discover" and self.modern:
            return rpc(message, result={**extra, **about, "supportedVersions": ["2026-07-28"]})
        if method == "initialize":
            return rpc(message, result={**about, "protocolVersion": "2025-06-18"}, headers="mcp-session-id: abc\r\n")
        if method == "tools/list":
            return rpc(message, result={**extra, "tools": [{"name": "book", "inputSchema": {"type": "object"}}]})
        if method == "tools/call":
            return rpc(message, result={**extra, "content": [{"type": "text", "text": "booked"}]})
        return rpc(message, error={"code": -32601, "message": "Method not found"})


RETRY = "retry-after: 1\r\n"
HERE = "location: /mcp\r\n"
EVENTS = b"HTTP/1.1 200 X\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\n"
RESUMABLE = EVENTS + b"id: 1\nretry: 1\ndata: \n\n"
HALF = b"HTTP/1.1 200 X\r\ncontent-type: application/json\r\ncontent-length: 500\r\n\r\n{\"jsonrpc\""

# What becomes of the call: another replica answers it, or the caller gets one of these.
NEXT, MAYBE, ANSWERED = "next", MCPNoAnswer, MCPToolError


def call(*answers) -> dict:
    return {"tools/call": list(answers)}


def then_list(answer) -> dict:
    return {"tools/list": [answer]}


@pytest.mark.asyncio
@pytest.mark.parametrize("modern", [False, True], ids=["2025-06-18", "2026-07-28"])
@pytest.mark.parametrize("answers, never_ran, end", [
    # Turned away at the door.
    pytest.param(call(plain(401)), (0,), NEXT, id="401"),
    pytest.param(call(plain(404)), (0,), NEXT, id="404"),
    pytest.param(call(plain(429)), (0,), NEXT, id="429"),
    pytest.param(call(plain(503, headers=RETRY)), (0,), NEXT, id="503 with Retry-After"),
    pytest.param(call(*[plain(307, headers=HERE)] * 50), range(50), NEXT, id="307 for ever"),
    pytest.param(call(plain(308, headers="location: https://elsewhere.example/\r\n")), (0,), NEXT, id="308 elsewhere"),
    pytest.param(call(plain(307, headers=HERE), plain(503, headers=RETRY)), (0, 1), NEXT, id="307, then 503"),
    # Sent, and nobody says how it went.
    pytest.param(call(plain(500)), (), MAYBE, id="500"),
    pytest.param(call(plain(502, headers=RETRY)), (), MAYBE, id="502"),
    pytest.param(call(plain(503)), (), MAYBE, id="503"),
    pytest.param(call(plain(504)), (), MAYBE, id="504"),
    pytest.param(call(plain(202)), (), MAYBE, id="202"),
    pytest.param(call(plain(204)), (), MAYBE, id="204"),
    pytest.param(call(plain(303, headers=HERE)), (), MAYBE, id="303"),
    pytest.param(call(plain(307, headers=HERE), plain(502)), (0,), MAYBE, id="307, then 502"),
    pytest.param(call(plain(200, body=b"<html>", kind="text/html")), (), MAYBE, id="a page"),
    pytest.param(call(plain(200, body=b"{oops", kind="application/json")), (), MAYBE, id="no JSON"),
    pytest.param(call(cut_after(b"")), (), MAYBE, id="dropped"),
    pytest.param(call(cut_after(HALF)), (), MAYBE, id="dropped in the answer"),
    pytest.param(call(cut_after(EVENTS)), (), MAYBE, id="events without an answer"),
    pytest.param(call(cut_after(RESUMABLE)) | {"resume": [plain(404)] * 9}, (), MAYBE, id="events, and no resuming"),
    # The tool has answered, and the SDK's question for its schema fails.
    pytest.param(then_list(json_error(404)), (), MAYBE, id="result, then a 404 in JSON-RPC"),
    pytest.param(then_list(json_error(200)), (), MAYBE, id="result, then an error in JSON-RPC"),
    pytest.param(then_list(json_error(429)), (), MAYBE, id="result, then a 429 in JSON-RPC"),
    pytest.param(then_list(plain(401)), (), MAYBE, id="result, then 401"),
    pytest.param(then_list(plain(404)), (), MAYBE, id="result, then 404"),
    pytest.param(then_list(plain(413)), (), MAYBE, id="result, then 413"),
    pytest.param(then_list(plain(503, headers=RETRY)), (), MAYBE, id="result, then 503 with Retry-After"),
    pytest.param(then_list(cut_after(b"")), (), MAYBE, id="result, then dropped"),
    # The tool server's answer to this call.
    pytest.param(call(json_error(400)), (0,), ANSWERED, id="400 in JSON-RPC"),
    pytest.param(call(json_error(200)), (0,), ANSWERED, id="an error in JSON-RPC"),
    pytest.param(call(plain(413)), (0,), ANSWERED, id="413"),
    pytest.param(call(plain(307, headers=HERE), plain(413)), (0, 1), ANSWERED, id="307, then 413"),
    pytest.param(call(plain(307, headers=HERE), json_error(400)), (0, 1), ANSWERED, id="307, then 400 in JSON-RPC"),
    pytest.param({}, (), BOOKED, id="a result"),
    pytest.param(call(plain(307, headers=HERE)), (0,), BOOKED, id="307, then a result"),
    pytest.param(then_list(plain(307, headers=HERE)), (), BOOKED, id="a result, then 307"),
])
async def test_a_call_that_may_have_run_is_not_sent_again_and_one_that_did_not_is(modern, answers, never_ran, end):
    await _ends(ToolServer(modern, answers, never_ran), end)


async def _ends(first: ToolServer, end, arguments: dict | None = None) -> None:
    second = ToolServer(False, {})
    async with first as one, second as other:
        registry = MCPRegistry()
        registry.register("book", "r1", one)
        registry.register("book", "r2", other)
        call = MCPGateway(registry).invoke("book", arguments or {"to": "Pune"}, caller="u_a")
        if end in (NEXT, BOOKED):
            assert await asyncio.wait_for(call, 20) == BOOKED
        else:
            with pytest.raises(end):
                await asyncio.wait_for(call, 20)
    ran = end in (MAYBE, BOOKED) or not first.never_ran
    assert (first.runs, second.runs) == (ran, end is NEXT)
    assert registry.get_status()[0]["healthy"] == (end in (ANSWERED, BOOKED))


@pytest.mark.asyncio
async def test_a_session_the_server_lost_never_ran_the_call():
    await _ends(ToolServer(False, call(json_error(404)), (0,)), NEXT)


@pytest.mark.asyncio
async def test_without_sessions_a_404_in_json_rpc_is_the_answer():
    await _ends(ToolServer(True, call(json_error(404)), (0,)), ANSWERED)


@pytest.mark.asyncio
@pytest.mark.parametrize("last", [plain(401), plain(404), plain(413), plain(429), plain(503, headers=RETRY),
                                  plain(307, headers="location: https://elsewhere.example/\r\n"), cut_after(b"")],
                         ids=["401", "404", "413", "429", "503 with Retry-After", "307 elsewhere", "dropped"])
async def test_a_tool_that_had_begun_and_asked_for_more_input_is_not_begun_again(last):
    """Only its second call was turned away: the first had reached it."""
    await _ends(ToolServer(True, call(more_input, last), (1,)), MAYBE)


@pytest.mark.asyncio
async def test_an_answer_the_sdk_resumed_for_is_an_answer():
    late = b'event: message\ndata: {"jsonrpc":"2.0","id":2,"error":{"code":-32600,"message":"no such field"}}\n\n'
    resumed = {"resume": [plain(200, body=late, kind="text/event-stream")]}
    await _ends(ToolServer(False, call(cut_after(RESUMABLE)) | resumed, ()), ANSWERED)


@pytest.mark.asyncio
@pytest.mark.parametrize("modern", [False, True], ids=["2025-06-18", "2026-07-28"])
@pytest.mark.parametrize("text", ["tools/list", "tools/call", '"method":"tools/list"'])
@pytest.mark.parametrize("answers, never_ran, end", [
    (call(json_error(200)), (0,), ANSWERED), (call(plain(401)), (0,), NEXT), (call(plain(502)), (), MAYBE)])
async def test_what_a_caller_writes_in_the_arguments_is_no_method(modern, text, answers, never_ran, end):
    """With "tools/list" as a value, an argument the tool refuses was "the tool may have run", and the replica's fault."""
    await _ends(ToolServer(modern, answers, never_ran), end, {text: text})


@pytest.mark.asyncio
async def test_a_server_that_drops_the_connection_before_the_call_has_failed():
    """No call went out, as for one that cannot be written. The replica stayed healthy, and took every call first."""
    drops = {"notifications/initialized": [cut_after(b"")] * 50}
    await _ends(ToolServer(False, drops, (0,)), NEXT)
    async with ToolServer(False, drops) as endpoint:
        registry = MCPRegistry()
        registry.register("book", "r1", endpoint)
        gateway = MCPGateway(registry)
        for _ in range(settings.mcp_circuit_breaker_threshold):
            with pytest.raises(MCPUnavailable) as failed:
                await gateway.invoke("book", {})
            assert failed.value.retry_after_s is None
        with pytest.raises(MCPUnavailable) as refused:
            await gateway.invoke("book", {})
        assert refused.value.retry_after_s > 0  # by the breaker


def cut_error(status: int, headers: str = "") -> Callable[[dict], bytes]:
    return cut_after(f"HTTP/1.1 {status} X\r\ncontent-type: application/json\r\ncontent-length: 500\r\n{headers}\r\n"
                     '{"jsonrpc"'.encode())


@pytest.mark.asyncio
@pytest.mark.parametrize("modern", [False, True], ids=["2025-06-18", "2026-07-28"])
@pytest.mark.parametrize("status, headers", [(400, ""), (401, ""), (404, ""), (429, ""), (503, RETRY)])
async def test_an_error_whose_words_were_not_read_may_be_the_tools_own(modern, status, headers):
    lost_session = status == 404 and not modern
    await _ends(ToolServer(modern, call(cut_error(status, headers)), (0,) if lost_session else ()),
                NEXT if lost_session else MAYBE)


@pytest.mark.asyncio
async def test_an_error_there_was_no_room_to_read_is_not_the_next_replicas_call():
    def full(more: int) -> None:
        if more > 10_000:
            raise GatewayError(429, "full")

    def error(message: dict) -> bytes:
        return rpc(message, status=429, error={"code": -32000, "message": "x" * 50_000})
    first, second = ToolServer(True, call(error)), ToolServer(True, {})
    async with first as one, second as other:
        registry = MCPRegistry()
        registry.register("book", "r1", one)
        registry.register("book", "r2", other)
        with pytest.raises(MCPNoRoom):
            await MCPGateway(registry).invoke("book", {}, hold=full)
    assert (first.runs, second.runs) == (1, 0) and registry.get_status()[0]["healthy"]


def _sent(message) -> bytes:
    return message.model_dump_json(by_alias=True, exclude_unset=True).encode()  # as the SDK writes it


@pytest.mark.asyncio
@pytest.mark.parametrize("body, calls", [
    (_sent(JSONRPCRequest(jsonrpc="2.0", id=1, method="tools/call", params={"name": "a"})), 1),
    (_sent(JSONRPCRequest(jsonrpc="2.0", id='a"b', method="tools/call")), 1),
    (_sent(JSONRPCRequest(jsonrpc="2.0", id=1, method="tools/list", params={"cursor": "tools/call"})), 0),
    # The gateway's reply to a request of the server's, which chose the id.
    (_sent(JSONRPCResponse(jsonrpc="2.0", id="tools/call", result={})), 0),
    (_sent(JSONRPCResponse(jsonrpc="2.0", id='","method":"tools/call', result={})), 0),
    (_sent(JSONRPCError(jsonrpc="2.0", id=-7, error=ErrorData(code=INTERNAL_ERROR, message="tools/call"))), 0),
    (_sent(JSONRPCError(jsonrpc="2.0", id=None, error=ErrorData(code=INTERNAL_ERROR, message=""))), 0),
    # Nobody can say what this asks for, so the tool may have run.
    (b'{"id":1,"jsonrpc":"2.0","method":"tools/list"}', 1),
    (b'[]', 1),
])
async def test_the_method_is_read_from_its_place_and_an_unreadable_message_may_be_a_call(body, calls):
    exchange = Exchange()
    await exchange.look_ahead(httpx2.Request("POST", "http://127.0.0.1/mcp", content=body))
    assert exchange.calls == calls and exchange.tool_never_got_it == (not calls)


CALLS, LISTS = (_sent(JSONRPCRequest(jsonrpc="2.0", id=3, method=method)) for method in ("tools/call", "tools/list"))
REPLIES = _sent(JSONRPCResponse(jsonrpc="2.0", id=1, result={}))


async def _goes(exchange: Exchange, body: bytes, status: int = 200) -> None:
    """One request of the SDK's and its HTTP reply."""
    request = httpx2.Request("POST", "http://127.0.0.1/mcp", content=body)
    await exchange.look_ahead(request)
    await exchange.look_at(httpx2.Response(status, headers={"content-type": "application/json"}, content=b"{}",
                                           request=request))


@pytest.mark.asyncio
async def test_a_reply_to_the_servers_ping_changes_nothing_that_is_known_of_the_call():
    """It goes out whenever the SDK comes to it: here, while the tools are asked for after the result."""
    exchange = Exchange()
    await _goes(exchange, CALLS)
    assert not exchange.after_the_result and not exchange.headers_refused
    await exchange.look_ahead(httpx2.Request("POST", "http://127.0.0.1/mcp", content=LISTS))
    await _goes(exchange, REPLIES, 202)
    assert exchange.after_the_result and exchange.fault is None and exchange.reply == "HTTP 202, JSON"
    await _goes(exchange, LISTS, 401)
    await _goes(exchange, REPLIES, 202)
    assert exchange.after_the_result and exchange.fault.status == 401 and not exchange.fault.of_the_arguments
    assert (exchange.calls, exchange.refusals) == (1, 0)


@pytest.mark.asyncio
async def test_a_202_brings_no_answer_whatever_its_type():
    exchange = Exchange()
    await _goes(exchange, CALLS, 202)
    assert exchange.fault.status == 202 and not exchange.fault.of_the_arguments


@pytest.mark.asyncio
async def test_a_list_asked_for_after_a_refused_call_is_not_after_a_result():
    exchange = Exchange()
    await _goes(exchange, CALLS, 401)
    await _goes(exchange, LISTS)
    assert not exchange.after_the_result and exchange.tool_never_got_it


@pytest.mark.asyncio
@pytest.mark.parametrize("answers, never_ran, end", [
    (call(headers_refused), (0,), BOOKED),
    (call(headers_refused) | then_list(plain(401)), (0,), NEXT),
    (call(headers_refused, plain(401)), (0, 1), NEXT),
    (call(headers_refused, plain(502)), (0,), MAYBE),
    (call(headers_refused, headers_refused), (0, 1), ANSWERED),
    (call(headers_refused) | {"tools/list": [None, plain(401)]}, (0,), BOOKED),
    (call(more_input, headers_refused) | then_list(plain(401)), (1,), MAYBE),
], ids=["then a result", "then no list", "then 401", "then 502", "twice", "its list is asked for once", "after more input"])
async def test_a_call_whose_headers_do_not_fit_the_tool_never_ran(answers, never_ran, end):
    """The server says so before it runs a tool, and the SDK asks for the list and calls again."""
    await _ends(ToolServer(True, answers, never_ran), end)


@pytest.mark.asyncio
async def test_an_error_to_the_handshake_is_no_answer_to_the_call():
    await _ends(ToolServer(False, _at_the_door(json_error(400)), (0,)), NEXT)


@pytest.mark.asyncio
async def test_in_the_older_protocol_such_an_error_is_the_answer():
    await _ends(ToolServer(False, call(headers_refused), (0,)), ANSWERED)


# -- what the operator reads of it ------------------------------------------------------------


def _at_the_door(answer) -> dict:
    return {method: [answer] * 50 for method in ("server/discover", "initialize")}


@pytest.mark.asyncio
@pytest.mark.parametrize("answers, says", [
    (_at_the_door(plain(401)), "HTTP 401"),
    (_at_the_door(plain(404)), "HTTP 404"),
    (_at_the_door(plain(500)), "HTTP 500"),
    (_at_the_door(plain(200, body=b"<html>", kind="text/html")), "HTTP 200, an HTML page"),
    (_at_the_door(plain(200, body=b"{oops", kind="application/json")), "failed to parse json response"),
    (_at_the_door(plain(307, headers=HERE)), "HTTP 307, a redirect"),
    (_at_the_door(cut_after(b"")), "RemoteProtocolError: server disconnected without sending a response"),
], ids=["401", "404", "500", "a login page", "broken JSON", "a redirect to itself", "dropped"])
async def test_the_log_says_in_one_line_which_fault_a_tool_server_has(caplog, answers, says):
    """They all read "unhandled errors in a TaskGroup (1 sub-exception)"."""
    async with ToolServer(False, answers) as endpoint:
        assert says in await _failure_line(caplog, endpoint)


@pytest.mark.asyncio
async def test_the_log_says_that_nobody_listens(caplog):
    assert "ConnectionRefusedError: [Errno " in await _failure_line(caplog, "http://127.0.0.1:1/mcp")


@pytest.mark.asyncio
async def test_the_log_says_that_a_host_is_unknown(caplog, monkeypatch):
    async def no_such_host(*_, **__):
        raise socket.gaierror(socket.EAI_NONAME, "nodename nor servname provided")
    monkeypatch.setattr(asyncio.get_running_loop(), "getaddrinfo", no_such_host)
    assert "(gaierror: [Errno " in await _failure_line(caplog, "http://tools.internal/mcp")


async def _failure_line(caplog, endpoint: str) -> str:
    registry = MCPRegistry()
    registry.register("book", "r1", endpoint)
    with pytest.raises(RuntimeError) as unreached:
        await asyncio.wait_for(MCPGateway(registry).invoke("book", {}, caller="u_a"), 20)
    with pytest.raises(RuntimeError) as unregistered:  # what the operator is told who registers it
        await asyncio.wait_for(MCPGateway(registry).discover(endpoint, "r1"), 20)
    [line] = [r.getMessage() for r in caplog.records if r.name == "inferroute" and "failed (the tool may" in r.message]
    said = line.partition("may have run: False): ")[2]
    assert said and said in str(unreached.value) and said == str(unregistered.value)
    return said


# -- an answer that comes as events -----------------------------------------------------------


def _events(message: dict, *, reports: int, end: str = "\n", text: str = "booked") -> bytes:
    """A result behind `reports` notifications of progress, its lines ending with `end`."""
    progress = {"jsonrpc": "2.0", "method": "notifications/progress",
                "params": {"progressToken": 1, "progress": 0.5, "message": "a row"}}
    result = {"jsonrpc": "2.0", "id": message["id"], "result": {"content": [{"type": "text", "text": text}]}}
    lines = [f"event: message{end}data: {json.dumps(one)}{end}{end}" for one in [progress] * reports + [result]]
    return http(200, "".join(lines).encode(), "text/event-stream")


async def _held(answer: Callable[[dict], bytes]) -> tuple[dict, int]:
    """The result of a call that is answered with `answer`, and the bytes of memory that were counted for it."""
    held: list[int] = []
    async with ToolServer(False, call(answer)) as endpoint:
        registry = MCPRegistry()
        registry.register("book", "r1", endpoint)
        result = await asyncio.wait_for(MCPGateway(registry).invoke("book", {}, caller="u_a", hold=held.append), 20)
    return result, sum(held)


@pytest.mark.asyncio
@pytest.mark.parametrize("end", ["\n", "\r\n", "\r"], ids=["LF", "CRLF", "CR"])
async def test_the_progress_a_tool_reports_is_no_part_of_its_result(monkeypatch, end):
    """7,400 reports before a result of four bytes were "larger than this gateway takes", after the tool had run."""
    monkeypatch.setattr(settings, "max_json_values", 100)
    monkeypatch.setattr(settings, "mcp_max_result_bytes", 1000)
    _, one = await _held(lambda message: _events(message, reports=1, end=end))
    result, many = await _held(lambda message: _events(message, reports=2000, end=end))
    assert result == BOOKED and many == one  # each is gone before the next is read


@pytest.mark.asyncio
@pytest.mark.parametrize("reports", [0, 300])
async def test_the_result_among_events_is_counted_and_limited_whole(monkeypatch, reports):
    size = 200_000  # in several reads of the socket
    _, small = await _held(lambda message: _events(message, reports=reports))
    result, large = await _held(lambda message: _events(message, reports=reports, text="x" * size))
    assert result == {"content": ["x" * size]} and large - small > 3.9 * size
    monkeypatch.setattr(settings, "mcp_max_result_bytes", size)
    with pytest.raises(MCPToolError, match="larger than this gateway takes"):
        await _held(lambda message: _events(message, reports=reports, text="x" * size))


def _stream(message: dict, *others: dict, between: str = "") -> bytes:
    """`others`, then the result, as events."""
    result = {"jsonrpc": "2.0", "id": message["id"], "result": {"content": [{"type": "text", "text": "booked"}]}}
    events = [f"data: {json.dumps({'jsonrpc': '2.0', **one})}\n\n{between}" for one in [*others, result]]
    return http(200, "".join(events).encode(), "text/event-stream")


def _pings(number: int, **params) -> list[dict]:
    return [{"id": f"p{n}", "method": "ping", "params": params} for n in range(number)]


@pytest.mark.asyncio
async def test_what_a_server_asks_in_a_stream_is_counted_together():
    """400 pings of 1 MB were 391 MiB of memory, counted as 4: the SDK keeps each until its reply is sent."""
    size = 50_000
    _, one = await _held(lambda message: _stream(message, *_pings(1, pad="x" * size)))
    result, ten = await _held(lambda message: _stream(message, *_pings(10, pad="x" * size)))
    assert result == BOOKED and ten - one > 9 * 2 * size  # as it came, and as Python has it


@pytest.mark.asyncio
@pytest.mark.parametrize("limit, value, params", [("mcp_max_result_bytes", 200_000, {"pad": "x" * 50_000}),
                                                  ("max_json_values", 2000, {"pad": [{}] * 250})])
@pytest.mark.parametrize("escaped", [False, True])
async def test_what_a_server_asks_in_a_stream_has_one_limit(monkeypatch, limit, value, params, escaped):
    monkeypatch.setattr(settings, limit, value)

    def answer(pings: int, message: dict) -> bytes:
        said = _stream(message, *_pings(pings, **params))
        return said.replace(b'"method"', b'"\\u006dethod"').replace(b'"id"', b'"\\u0069\\u0064"') if escaped else said

    if not escaped:
        assert (await _held(lambda message: answer(2, message)))[0] == BOOKED
    with pytest.raises(MCPToolError, match="larger than this gateway takes"):
        await _held(lambda message: answer(9, message))


@pytest.mark.asyncio
async def test_what_a_server_asks_beside_its_reports_leaves_each_report_its_own_limit(monkeypatch):
    monkeypatch.setattr(settings, "mcp_max_result_bytes", 200_000)
    # A log line with fields named as a request's own, and what a request brings after its id.
    log = {"method": "notifications/message", "params": {"level": "info", "data": {"id": 1, "method": "ping",
                                                                                   "text": "x" * 50_000}}}
    def answer(message: dict) -> bytes:  # "data:" may have a space after it or none
        return _stream(message, *[log] * 50, *_pings(1), *[log] * 50).replace(b"data: ", b"data:", 60)

    result, held = await _held(answer)
    assert result == BOOKED
    _, one = await _held(lambda message: _stream(message, log))
    assert held - one < 5000  # the ping's


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", ["mcp_max_result_bytes", "max_json_values"])
async def test_a_result_as_large_as_the_limit_is_taken_and_one_more_is_not(monkeypatch, limit):
    said: list[bytes] = []

    def answer(message: dict) -> bytes:
        rows = {"rows": [[1]] * 300, "text": "x" * 2000}
        said.append(rpc(message, result={"content": [], "structuredContent": rows}))
        return said[-1]

    await _held(answer)
    body = said[0].partition(b"\r\n\r\n")[2]
    scan = connection.JsonScan(max_values=10_000, max_depth=100)
    scan.feed(body)
    size = len(body) if limit == "mcp_max_result_bytes" else scan.values
    monkeypatch.setattr(settings, limit, size)
    await _held(answer)
    monkeypatch.setattr(settings, limit, size - 1)
    with pytest.raises(MCPToolError, match="larger than this gateway takes"):
        await _held(answer)


@pytest.mark.asyncio
async def test_a_stream_counts_the_same_however_it_is_cut_into_chunks():
    ping, log, answer = (b'data: {"jsonrpc":"2.0",%b}\n\n' % rest for rest in (
        b'"id":"a","method":"ping","params":{"n":[1,2]}', b'"method":"notifications/message","params":{"data":"x"}',
        b'"id":3,"result":{"content":[{"type":"text","text":"%b"}]}' % (b"x" * 300)))
    stream = ping + b": keep\n\n:\n\n" + log + answer

    def takes(event: bytes) -> int:
        scan = connection.JsonScan(max_values=1000, max_depth=100)
        scan.feed(event)
        return len(event) + scan.held_bytes + 2 * scan.held_by_texts

    class Chunks(httpx2.AsyncByteStream):
        def __init__(self, *chunks: bytes):
            self.chunks = chunks

        async def __aiter__(self):
            for chunk in self.chunks:
                yield chunk

    for cut in range(len(stream)):
        asked: list[int] = []
        exchange = Exchange(asked.append)
        response = httpx2.Response(200, headers={"content-type": "text/event-stream"}, request=httpx2.Request("GET", "http://a/"),
                                   stream=Chunks(stream[:cut], stream[cut:]))
        await exchange.look_at(response)
        assert await response.aread() == stream
        assert (sum(asked), exchange.kept_bytes, exchange.kept_values) == (takes(ping) + takes(answer), len(ping), 13), cut


def test_room_is_asked_for_only_past_the_most_that_was_held():
    asked: list[int] = []
    exchange = Exchange(asked.append)
    for more in (5, -5, 5, 2, -7, 8):
        exchange.takes(more)
    assert asked == [5, 2, 1]


@pytest.mark.asyncio
async def test_a_ping_every_few_seconds_of_a_long_call_stays_far_from_the_limits():
    result, held = await _held(lambda message: _stream(message, *_pings(100)))  # one in 3 s, for 300 s
    assert result == BOOKED
    assert held < settings.mcp_max_result_bytes / 10
    pings = json.dumps(_pings(100))
    assert len(pings) < settings.mcp_max_result_bytes / 100 and pings.count(":") < settings.max_json_values / 100


@pytest.mark.asyncio
async def test_the_reports_of_a_stream_that_was_resumed_are_gone_as_the_others_are():
    """Each part's largest event was added up: 300 polls of 200 KB counted as 128 MiB."""
    size = 50_000
    log = {"jsonrpc": "2.0", "method": "notifications/message", "params": {"level": "info", "data": "x" * size}}
    part = RESUMABLE + f"id: 2\ndata: {json.dumps(log)}\n\ndata: {json.dumps(log)[:-1]}".encode()  # and one cut short
    held: list[int] = []
    last = {"jsonrpc": "2.0", "id": 2, "result": {"content": [{"type": "text", "text": "booked"}]}}
    end = plain(200, body=f"data: {json.dumps(last)}\n\n".encode(), kind="text/event-stream")
    async with ToolServer(False, call(cut_after(part)) | {"resume": [cut_after(part)] * 10 + [end]}) as endpoint:
        registry = MCPRegistry()
        registry.register("book", "r1", endpoint)
        result = await asyncio.wait_for(MCPGateway(registry).invoke("book", {}, caller="u_a", hold=held.append), 20)
    assert result == BOOKED and sum(held) < 6 * size


@pytest.mark.asyncio
async def test_the_comments_that_keep_a_stream_open_are_passed_over(monkeypatch):
    """Each of `:` and a blank line was counted as an event: 42 ms of the event loop for 64 KiB of them."""
    scans: list[int] = []

    class Counted(connection.JsonScan):
        def __init__(self, **limits):
            scans.append(1)
            super().__init__(**limits)

    monkeypatch.setattr(connection, "JsonScan", Counted)
    monkeypatch.setattr(settings, "max_json_values", 100)
    ping = {"method": "notifications/progress", "params": {"progressToken": 1, "progress": 1}}
    result, _ = await _held(lambda message: _stream(message, *[ping] * 3, between=":\n\n: {\"a\": [1, 2]}\r\n\r\n" * 5000))
    assert result == BOOKED and len(scans) < 100
