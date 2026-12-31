"""What each end of a tools/call leaves behind: the breakers' test place, the counts in flight, the metrics, and the
words of its error. Most of these faults show only on the next call, or on a dashboard."""
import asyncio
from contextlib import asynccontextmanager

import pytest
from mcp import Client
from prometheus_client import REGISTRY

from app.core.config import settings
from app.gateway.errors import GatewayError
from app.mcp.connection import NoRoomForResult
from app.mcp.gateway import (
    MCPBusy,
    MCPDeadline,
    MCPGateway,
    MCPNoAnswer,
    MCPNoRoom,
    MCPToolError,
    MCPUnavailable,
)
from app.mcp.registry import MCPRegistry
from app.observability.log_words import told_apart
from app.resilience.in_flight import CallInFlight, InFlight, serve_as
from tests.chaos.test_error_table import until
from tests.mcp.test_fair_tools import OK, Dropping, Silent, Tool, fails, gateway_of
from tests.virtual_time import run_in_virtual_time


def calls_ended(status: str) -> float:
    return REGISTRY.get_sample_value("inferroute_mcp_tool_invoke_total", {"tool_name": "search", "status": status}) or 0


# -- the one test call of a breaker that is half open --------------------------------------


@asynccontextmanager
async def _cannot_be_written(endpoint, exchange):
    exchange.in_use = True  # as after a handshake over HTTP

    class Session:
        async def call_tool(self, *_, **__):
            raise ValueError("no such character")
    yield Session()


@asynccontextmanager
async def _no_room(endpoint, exchange):
    raise NoRoomForResult(GatewayError(429, "full"))
    yield


@asynccontextmanager
async def _no_file(endpoint, exchange):
    exchange.no_file = True
    raise ConnectionError("all connection attempts failed")
    yield


@pytest.mark.asyncio
@pytest.mark.parametrize("connect, error, options", [
    (_cannot_be_written, MCPUnavailable, {}),
    (_no_room, GatewayError, {}),
    (_no_file, MCPBusy, {}),
    (lambda *_: Silent(), MCPDeadline, {"deadline_s": 0.05}),
    (lambda *_: Client(Tool().server), MCPNoAnswer, {"deadline_s": 0.5, "do": "hang"}),
], ids=["never left", "no room", "no file left", "little time to connect", "little time"])
async def test_an_end_that_says_nothing_of_the_replica_gives_the_test_place_back(monkeypatch, connect, error, options):
    monkeypatch.setattr(settings, "mcp_circuit_breaker_threshold", 1)
    monkeypatch.setattr(settings, "circuit_breaker_half_open_max_calls", 1)
    gateway = gateway_of(r1=lambda: ConnectionError("refused"))
    await fails(gateway, MCPUnavailable, caller=None)
    breaker = gateway._get_breaker("search", "r1")
    breaker._last_failure_time -= breaker.cooldown_s + 1
    gateway._client_factory = connect
    await fails(gateway, error, caller=None, **options)
    gateway._client_factory = lambda *_: Client(Tool().server)
    assert await gateway.invoke("search", {}) == OK


# -- how long a call takes, to the second --------------------------------------------------


class Replica:
    """A client whose call and whose close take the seconds they are given, in the loop's time."""

    def __init__(self, *, call: float = 0, close: float = 0, error: Exception | None = None):
        self.call, self.close, self.error, self.closed = call, close, error, False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        await asyncio.sleep(self.close)
        self.closed = True

    async def call_tool(self, *_, **__):
        await asyncio.sleep(self.call)
        if self.error is not None:
            raise self.error
        return type("Result", (), {"structured_content": OK, "is_error": False})


def _timed(replica: Replica, **options) -> tuple[object, float]:
    async def scenario():
        loop = asyncio.get_running_loop()
        begun = loop.time()
        try:
            ended = await gateway_of(r1=lambda: replica).invoke("search", {}, **options)
        except Exception as e:
            ended = e
        return ended, loop.time() - begun
    return run_in_virtual_time(scenario())


def test_a_connection_has_two_seconds_to_close_after_the_result():
    quick, hangs = Replica(close=1.5), Replica(close=1000)
    assert _timed(quick) == (OK, 1.5) and quick.closed
    assert _timed(hangs) == (OK, 2.0) and not hangs.closed


def test_and_the_answer_is_still_the_answer_when_it_does_not_close():
    ended, took = _timed(Replica(error=RuntimeError("the tool's result breaks its schema"), close=1000))
    assert isinstance(ended, MCPToolError) and took == 2.0


def test_a_deadline_is_kept_to_the_moment_and_one_the_caller_chose_counts_on_no_replica():
    async def scenario():
        gateway = gateway_of(r1=lambda: Replica(call=1000))
        with pytest.raises(MCPNoAnswer) as raised:
            await gateway.invoke("search", {}, deadline_s=8)
        return raised.value.timed_out, gateway._registry.get_status()[0]["healthy"]
    assert run_in_virtual_time(scenario()) == (True, True)


# -- the counts, and what the operator reads ----------------------------------------------


@pytest.mark.asyncio
async def test_a_call_leaves_its_tool_server_when_it_ends_and_a_server_with_too_many_is_passed_over():
    tool, other = Tool(), Tool()
    gateway = gateway_of(r1=lambda: Client(tool.server), r2=lambda: Client(other.server))
    in_flight = InFlight()
    serve_as(CallInFlight(in_flight, ceiling=2))
    held = asyncio.create_task(gateway.invoke("search", {"do": "hang"}))
    await until(lambda: tool.runs)
    assert in_flight._at_backend == {"tool:r1": 1}
    tool.release.set()
    assert await held == OK and in_flight._at_backend == {}
    serve_as(CallInFlight(in_flight, ceiling=0))
    before = calls_ended("busy"), calls_ended("no_replicas")
    refused = await fails(gateway, MCPBusy)
    assert refused.retry_after_s == 1 and "all the calls they may have" in str(refused)
    assert (calls_ended("busy"), calls_ended("no_replicas")) == (before[0] + 1, before[1])
    assert (tool.runs, other.runs) == (1, 0)
    serve_as(CallInFlight(in_flight, ceiling=1000))


@pytest.mark.asyncio
async def test_an_error_names_the_replicas_that_were_tried_and_when_to_call_again(monkeypatch):
    monkeypatch.setattr(settings, "mcp_circuit_breaker_threshold", 1)
    down = {f"r{n}": lambda: ConnectionError("refused") for n in (1, 2)}
    gateway = gateway_of(**down)
    before = calls_ended("no_replicas")
    failed = await fails(gateway, MCPUnavailable, caller=None)
    assert "Tried: ['r1', 'r2']. Last error: ConnectionError" in str(failed)
    assert failed.retry_after_s is None and calls_ended("no_replicas") == before
    refused = await fails(gateway, MCPUnavailable, caller=None)  # by both breakers
    assert "Tried: []" in str(refused) and refused.retry_after_s > 0 and calls_ended("no_replicas") == before + 1
    late = await fails(gateway_of(r1=Silent), MCPDeadline, deadline_s=0.05)
    assert str(late) == "No replica of tool 'search' was reached in 0.05 s. Tried: ['r1']"


@pytest.mark.asyncio
async def test_an_error_says_no_more_of_the_last_reply_than_there_was():
    dropped = str(await fails(gateway_of(r1=lambda: Dropping(Tool().server)), MCPNoAnswer))
    assert "Connection closed".lower() in dropped.lower() and "the last reply" not in dropped


@pytest.mark.asyncio
async def test_the_dashboard_shows_a_replica_that_refuses_its_only_tenant():
    """One tenant's failures open its own breaker, not the shared one, and nobody else calls."""
    registry = MCPRegistry()
    registry.register("search", "alone", "x")
    gateway = MCPGateway(registry, lambda *_: Dropping(Tool().server))
    await fails(gateway, MCPNoAnswer, caller="u_a", times=settings.mcp_circuit_breaker_threshold)
    assert REGISTRY.get_sample_value("inferroute_circuit_breaker_state", {"provider": "search:alone"}) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("others", [{}, {"r2": lambda: Client(Tool().server)}], ids=["the only one", "one of two"])
@pytest.mark.parametrize("end", ["ok", "drop"])
async def test_a_replica_removed_while_a_call_is_out_on_it_costs_the_call_nothing(others, end):
    def connect():
        gateway._registry.deregister("search", "r1")
        return Client(tool.server) if end == "ok" else Dropping(tool.server)
    tool = Tool()
    gateway = gateway_of(r1=connect, **others)
    if end == "ok":
        assert await gateway.invoke("search", {}) == OK
    else:
        await fails(gateway, MCPNoAnswer)
    assert [replica["replica_id"] for replica in gateway._registry.get_status()] == list(others)


@pytest.mark.asyncio
async def test_the_log_has_a_line_when_a_replica_works_again_and_none_for_each_call(caplog):
    caplog.set_level("INFO", logger="inferroute")
    ends = [ConnectionError("refused")]
    gateway = gateway_of(r1=lambda: ends.pop() if ends else Client(Tool().server))
    await fails(gateway, MCPUnavailable)
    assert "marked healthy" not in caplog.text
    for _ in range(3):
        assert await gateway.invoke("search", {}) == OK
    assert caplog.text.count("MCP replica marked healthy: tool=search replica=r1") == 1


def test_a_tools_own_words_are_not_for_the_log():
    assert "PROMPTSECRET" not in told_apart(MCPToolError("no record found for PROMPTSECRET"))


def test_the_errors_say_what_happened():
    assert "no room for the tool's result" in str(NoRoomForResult(GatewayError(429, "full")))
    assert str(MCPNoRoom("Tool 'search' ran", status=429)) == "Tool 'search' ran"
