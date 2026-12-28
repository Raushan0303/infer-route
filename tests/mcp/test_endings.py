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

import pytest

from app.core.config import settings
from app.mcp.gateway import MCPGateway, MCPNoAnswer, MCPToolError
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
    pytest.param({}, (), BOOKED, id="a result"),
    pytest.param(call(plain(307, headers=HERE)), (0,), BOOKED, id="307, then a result"),
    pytest.param(then_list(plain(307, headers=HERE)), (), BOOKED, id="a result, then 307"),
])
async def test_a_call_that_may_have_run_is_not_sent_again_and_one_that_did_not_is(modern, answers, never_ran, end):
    await _ends(ToolServer(modern, answers, never_ran), end)


async def _ends(first: ToolServer, end) -> None:
    second = ToolServer(False, {})
    async with first as one, second as other:
        registry = MCPRegistry()
        registry.register("book", "r1", one)
        registry.register("book", "r2", other)
        call = MCPGateway(registry).invoke("book", {"to": "Pune"}, caller="u_a")
        if end in (NEXT, BOOKED):
            assert await asyncio.wait_for(call, 20) == BOOKED
        else:
            with pytest.raises(end):
                await asyncio.wait_for(call, 20)
    ran = end in (MAYBE, BOOKED) or not first.never_ran
    assert (first.runs, second.runs) == (ran, end is NEXT)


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
