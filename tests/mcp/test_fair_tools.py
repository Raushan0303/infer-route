"""One tenant's tool calls take nothing from another's (28 December, "missed" by the four reviewers).

Before: three calls with an argument the tool fails on, by one tenant, opened
the replica's one breaker, and every tenant's next call was refused; calls
to a tool had no deadline; and a call whose connection dropped ran again on
the next replica. The replicas are in-process MCP servers of the SDK's.
"""
import asyncio

import mcp_types as types
import pytest
from mcp import Client, MCPError
from mcp.server.lowlevel import Server
from mcp.shared.exceptions import ConnectionClosedError
from prometheus_client import REGISTRY

from app.core.config import settings
from app.mcp.gateway import MCPDeadline, MCPGateway, MCPNoAnswer, MCPToolError, MCPUnavailable
from app.mcp.registry import MCPRegistry
from tests.chaos.test_error_table import until


class Tool:
    """An MCP server with one tool, "search", that does what its argument `do` says, and counts its runs."""

    def __init__(self):
        self.runs = 0
        self.release = asyncio.Event()
        self.server = Server("s", on_list_tools=self._list, on_call_tool=self._call)

    async def _list(self, ctx, params):
        return types.ListToolsResult(tools=[types.Tool(name="search", input_schema={"type": "object"})])

    async def _call(self, ctx, params):
        self.runs += 1
        do = (params.arguments or {}).get("do")
        if do == "crash":
            raise ValueError("this argument breaks the tool")
        if do == "refuse":
            raise MCPError(code=types.INVALID_PARAMS, message="no such field")
        if do == "drop":  # as the SDK's client tells of a connection that closed under the call
            raise ConnectionClosedError(code=types.CONNECTION_CLOSED, message="Connection closed")
        if do == "hang":
            await self.release.wait()
        return types.CallToolResult(content=[types.TextContent(text="ok")], structured_content={"r": "ok"})


class Dropping(Client):
    """The client of a replica whose connection drops in the middle of each call."""

    async def call_tool(self, *args, **kwargs):
        await super().call_tool(*args, **kwargs)
        raise ConnectionClosedError(code=types.CONNECTION_CLOSED, message="Connection closed")


def gateway_of(**replicas) -> MCPGateway:
    """`name=client or exception`, in the order they are asked."""
    registry = MCPRegistry()
    for name in replicas:
        registry.register("search", name, name)

    def connect(endpoint, _):
        made = replicas[endpoint]()
        if isinstance(made, Exception):
            raise made
        return made
    return MCPGateway(registry, connect)


async def fails(gateway, error, caller="u_noisy", times=1, do="ok", **options):
    for _ in range(times):
        with pytest.raises(error) as raised:
            await asyncio.wait_for(gateway.invoke("search", {"do": do}, caller=caller, **options), 5)
    return raised.value


OK = {"r": "ok"}


@pytest.mark.asyncio
@pytest.mark.parametrize("do", ["crash", "refuse"])
async def test_an_error_the_tool_server_answered_counts_against_nobody_and_runs_once(do):
    tool, other = Tool(), Tool()
    gateway = gateway_of(r1=lambda: Client(tool.server), r2=lambda: Client(other.server))
    await fails(gateway, MCPToolError, do=do, times=10)
    assert (tool.runs, other.runs) == (10, 0)  # an answer is final: no other replica runs it again
    for caller in ("u_noisy", "u_quiet", None):
        assert await gateway.invoke("search", {}, caller=caller) == OK
    assert all(replica["healthy"] for replica in gateway._registry.get_status())


@pytest.mark.asyncio
async def test_one_tenants_unanswered_calls_stop_its_own_calls_and_no_other_tenants(monkeypatch):
    monkeypatch.setattr(settings, "request_deadline_s", 0.5)  # long enough to reach the tool on a busy machine
    tool = Tool()
    gateway = gateway_of(r1=lambda: Client(tool.server))
    await fails(gateway, MCPNoAnswer, do="hang", times=settings.mcp_circuit_breaker_threshold)
    refused = await fails(gateway, MCPUnavailable)  # its own breaker: the tool is not asked
    assert 0 < refused.retry_after_s <= settings.mcp_circuit_breaker_cooldown
    assert tool.runs == settings.mcp_circuit_breaker_threshold
    assert await gateway.invoke("search", {}, caller="u_quiet") == OK
    # Two tenants it does not answer are evidence for everyone.
    await fails(gateway, MCPNoAnswer, caller="u_a", do="hang", times=2)
    await fails(gateway, MCPNoAnswer, caller="u_b", do="hang")
    await fails(gateway, MCPUnavailable, caller="u_new")


@pytest.mark.asyncio
async def test_a_deadline_the_caller_made_short_proves_nothing_about_the_replica():
    tool = Tool()
    gateway = gateway_of(r1=lambda: Client(tool.server))
    for caller in ("u_a", "u_b"):
        # MCPDeadline: a busy machine did not even reach the replica in that time, which proves as little.
        await fails(gateway, (MCPNoAnswer, MCPDeadline), caller=caller, do="hang", times=5, deadline_s=0.02)
    assert await gateway.invoke("search", {}, caller="u_a") == OK
    assert gateway._registry.get_status()[0]["healthy"] and gateway._registry.get_status()[0]["in_flight"] == 0


@pytest.mark.asyncio
async def test_a_call_that_was_sent_and_not_answered_is_not_sent_to_another_replica():
    tool, other = Tool(), Tool()
    gateway = gateway_of(r1=lambda: Dropping(tool.server), r2=lambda: Client(other.server))
    error = await fails(gateway, MCPNoAnswer)
    assert not error.timed_out
    assert (tool.runs, other.runs) == (1, 0)
    assert await gateway.invoke("search", {}, caller="u_quiet") == OK  # r1 goes last from now on
    assert (tool.runs, other.runs) == (1, 1)


class Silent:
    """A replica that takes the connection and never answers the handshake."""

    async def __aenter__(self):
        await asyncio.Event().wait()

    async def __aexit__(self, *_):
        return None


@pytest.mark.asyncio
async def test_a_replica_that_hangs_in_the_handshake_costs_its_limit_and_the_next_one_answers(monkeypatch):
    monkeypatch.setattr(settings, "upstream_connect_timeout_s", 0.05)
    tool = Tool()
    gateway = gateway_of(r1=Silent, r2=lambda: Client(tool.server))
    assert await asyncio.wait_for(gateway.invoke("search", {}, caller="u_a"), 5) == OK
    assert {r["replica_id"]: r["healthy"] for r in gateway._registry.get_status()} == {"r1": False, "r2": True}


@pytest.mark.asyncio
async def test_an_error_in_the_words_of_the_protocol_before_the_call_is_no_answer_to_it():
    refusal = MCPError(code=types.INVALID_PARAMS, message="unsupported protocol version")
    gateway = gateway_of(r1=lambda: refusal, r2=lambda: Client(Tool().server))
    assert await gateway.invoke("search", {}, caller="u_a") == OK
    assert not gateway._registry.get_status()[0]["healthy"]


@pytest.mark.asyncio
async def test_a_deadline_that_passes_before_any_replica_was_reached_says_the_tool_did_not_run():
    tool = Tool()
    gateway = gateway_of(r1=Silent, r2=lambda: Client(tool.server))
    await fails(gateway, MCPDeadline, deadline_s=0.05)
    assert tool.runs == 0
    assert gateway._registry.get_status()[0]["healthy"]


@pytest.mark.asyncio
async def test_a_server_that_never_lists_its_tools_does_not_hold_the_operators_call(monkeypatch):
    monkeypatch.setattr(settings, "request_deadline_s", 0.05)
    gateway = gateway_of(r1=Silent)
    began = asyncio.get_running_loop().time()
    with pytest.raises(TimeoutError):
        await asyncio.wait_for(gateway.discover("r1", "r1"), 5)
    assert asyncio.get_running_loop().time() - began < 2  # its own limit, not the 5 s of this test


class SlowToClose(Client):
    async def __aexit__(self, *exc):
        try:
            await asyncio.Event().wait()
        finally:
            await super().__aexit__(*exc)


@pytest.mark.asyncio
async def test_a_result_in_hand_is_not_lost_to_a_connection_that_will_not_close(monkeypatch):
    monkeypatch.setattr("app.mcp.gateway._CLOSE_WITHIN_S", 0.05)
    tool = Tool()
    gateway = gateway_of(r1=lambda: SlowToClose(tool.server))
    assert await asyncio.wait_for(gateway.invoke("search", {}, caller="u_a"), 5) == OK
    assert tool.runs == 1


@pytest.mark.asyncio
async def test_a_cancelled_call_gives_back_its_place_and_the_breakers_test_slot(monkeypatch):
    monkeypatch.setattr(settings, "mcp_circuit_breaker_threshold", 1)
    monkeypatch.setattr(settings, "circuit_breaker_half_open_max_calls", 1)
    tool = Tool()
    replies = [ConnectionError("refused")]
    gateway = gateway_of(r1=lambda: replies.pop() if replies else Client(tool.server))
    await fails(gateway, MCPUnavailable, caller=None)
    breaker = gateway._get_breaker("search", "r1")
    breaker._last_failure_time -= breaker.cooldown_s + 1  # half-open: the next call is the test
    call = asyncio.create_task(gateway.invoke("search", {"do": "hang"}))
    await until(lambda: tool.runs)
    call.cancel()
    with pytest.raises(asyncio.CancelledError):
        await call
    assert gateway._registry.get_status()[0]["in_flight"] == 0
    assert await gateway.invoke("search", {}) == OK


@pytest.mark.asyncio
async def test_a_busy_replica_is_asked_after_an_idle_one():
    busy, idle = Tool(), Tool()
    gateway = gateway_of(r1=lambda: Client(busy.server), r2=lambda: Client(idle.server))
    slow = asyncio.create_task(gateway.invoke("search", {"do": "hang"}, caller="u_noisy"))
    await until(lambda: busy.runs)
    assert await gateway.invoke("search", {}, caller="u_quiet") == OK
    assert (busy.runs, idle.runs) == (1, 1)
    busy.release.set()
    assert await slow == OK


class Clock:
    """The registry's time.monotonic()."""

    now = 1000.0

    def monotonic(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch):
    clock = Clock()
    monkeypatch.setattr("app.mcp.registry.time", clock)
    monkeypatch.setattr(settings, "mcp_circuit_breaker_threshold", 1000)  # the breaker is another test's
    return clock


def health(replica: str) -> float | None:
    return REGISTRY.get_sample_value("inferroute_mcp_replica_health", {"tool_name": "search", "replica_id": replica})


@pytest.mark.asyncio
async def test_a_replica_that_works_again_gets_its_calls_back_while_the_others_answer(clock):
    """One refused connection kept it out for good: a call reached it only when every other replica failed too."""
    back, other, down = Tool(), Tool(), [ConnectionError("refused")]
    gateway = gateway_of(r1=lambda: down.pop() if down else Client(back.server), r2=lambda: Client(other.server))
    assert await gateway.invoke("search", {}) == OK and health("r1") == 0
    clock.now += settings.mcp_circuit_breaker_cooldown - 0.1
    assert await gateway.invoke("search", {}) == OK and back.runs == 0
    clock.now += 0.1
    assert await gateway.invoke("search", {}) == OK and back.runs == 1 and health("r1") == 1
    assert await gateway.invoke("search", {}) == OK and back.runs == 2  # as before it failed


@pytest.mark.asyncio
async def test_a_replica_that_stays_down_costs_few_calls_a_try_and_none_its_answer(clock):
    tries = []

    def refuse():
        tries.append(clock.now)
        return ConnectionError("refused")
    other = Tool()
    gateway = gateway_of(r1=refuse, r2=lambda: Client(other.server))
    begun = clock.now
    for _ in range(1500):
        for _ in range(2):  # of two calls at one moment, one is the trial
            assert await gateway.invoke("search", {}) == OK
        clock.now += 1
    waits = [b - a for a, b in zip(tries, tries[1:], strict=False)]
    assert tries[0] == begun and waits == [10, 20, 40, 80, 160, 300, 300, 300]
    assert other.runs == 3000 and health("r1") == 0


@pytest.mark.asyncio
async def test_a_replica_that_hangs_gets_one_trial_at_a_time_and_then_waits_fifteen_minutes(clock, monkeypatch):
    """Each trial cost a caller its whole deadline and its answer: ten callers an hour, up to five of them at once."""
    monkeypatch.setattr(settings, "request_deadline_s", 0.5)
    hung, other = Tool(), Tool()
    gateway = gateway_of(r1=lambda: Client(hung.server), r2=lambda: Client(other.server))
    gateway._registry.mark_unhealthy("search", "r1")
    clock.now += 10
    trial = asyncio.create_task(fails(gateway, MCPNoAnswer, do="hang"))
    await until(lambda: hung.runs)
    clock.now += 10_000
    assert await gateway.invoke("search", {}) == OK and hung.runs == 1  # none beside it
    assert (await trial).timed_out
    clock.now += 899
    assert await gateway.invoke("search", {}) == OK and hung.runs == 1
    clock.now += 1
    assert await gateway.invoke("search", {}) == OK and hung.runs == 2 and health("r1") == 1


@pytest.mark.asyncio
async def test_a_trial_that_finds_nobody_there_goes_back_to_every_five_minutes(clock):
    """The replica that dropped its trial was being restarted, and is now down: that costs no caller its answer."""
    ends = [Dropping(Tool().server), ConnectionError("refused"), ConnectionError("refused")]
    gateway = gateway_of(r1=lambda: ends.pop(0) if ends else Client(Tool().server), r2=lambda: Client(Tool().server))
    gateway._registry.mark_unhealthy("search", "r1")
    clock.now += 10
    await fails(gateway, MCPNoAnswer)
    for wait, left in ((899, 2), (1, 1), (299, 1), (1, 0)):
        clock.now += wait
        assert await gateway.invoke("search", {}) == OK and len(ends) == left


@pytest.mark.asyncio
async def test_when_every_replica_failed_a_call_that_is_lost_puts_none_away_for_long(clock):
    """No trial: with nobody else to ask, the call would have gone there all the same."""
    lost = [1]
    gateway = gateway_of(r1=lambda: Dropping(Tool().server) if lost and lost.pop() else Client(Tool().server),
                         r2=lambda: Client(Tool().server))
    for replica in ("r1", "r2"):
        gateway._registry.mark_unhealthy("search", replica)
    clock.now += 10
    await fails(gateway, MCPNoAnswer)
    gateway._registry.mark_healthy("search", "r2")
    assert await gateway.invoke("search", {}) == OK and health("r1") == 1


@pytest.mark.asyncio
async def test_a_call_with_little_time_is_no_trial(clock):
    tries = []
    gateway = gateway_of(r1=lambda: tries.append(1) or ConnectionError("refused"), r2=lambda: Client(Tool().server))
    assert await gateway.invoke("search", {}) == OK
    clock.now += 10_000
    assert await gateway.invoke("search", {}, deadline_s=settings.upstream_connect_timeout_s) == OK and len(tries) == 1
    assert await gateway.invoke("search", {}, deadline_s=settings.request_deadline_s) == OK and len(tries) == 2


@pytest.mark.asyncio
async def test_where_every_caller_asks_for_less_time_a_trial_waits_five_minutes_and_then_takes_one(clock):
    """No call was ever the trial, so a replica that was repaired got none for as long as the other answered."""
    tries, short = [], settings.upstream_connect_timeout_s + 1
    down = [ConnectionError("refused")] * 2

    def connect():
        tries.append(clock.now)
        return down.pop() if down else Client(Tool().server)
    gateway = gateway_of(r1=connect, r2=lambda: Client(Tool().server))
    assert await gateway.invoke("search", {}, deadline_s=short) == OK
    begun = clock.now
    while clock.now < begun + 700:
        clock.now += 1
        assert await gateway.invoke("search", {}, deadline_s=short) == OK
    assert [at - begun for at in tries[1:3]] == [10 + 300, 310 + 20 + 300] and health("r1") == 1


@pytest.mark.asyncio
async def test_a_trial_a_short_call_got_no_answer_from_is_the_last_for_fifteen_minutes(clock):
    hung = Tool()
    gateway = gateway_of(r1=lambda: Client(hung.server), r2=lambda: Client(Tool().server))
    gateway._registry.mark_unhealthy("search", "r1")
    clock.now += 10 + 300
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(settings, "upstream_connect_timeout_s", 0.9)
        await fails(gateway, MCPNoAnswer, do="hang", deadline_s=1)
    assert hung.runs == 1 and health("r1") == 0
    clock.now += 899
    assert await gateway.invoke("search", {}) == OK and hung.runs == 1
    clock.now += 1
    assert await gateway.invoke("search", {}) == OK and hung.runs == 2


@pytest.mark.asyncio
async def test_a_replica_registered_again_counts_its_own_calls_only():
    """The end of a call from before was taken off the count of the calls since: 0, with one still out."""
    tool = Tool()
    gateway = gateway_of(r1=lambda: Client(tool.server))
    before = asyncio.create_task(gateway.invoke("search", {"do": "hang"}))
    await until(lambda: tool.runs == 1)
    gateway._registry.register("search", "r1", "r1")
    since = asyncio.create_task(gateway.invoke("search", {"do": "hang"}))
    await until(lambda: tool.runs == 2)
    before.cancel()
    await asyncio.wait({before})
    assert gateway._registry.get_status()[0]["in_flight"] == 1
    tool.release.set()
    assert await since == OK and gateway._registry.get_status()[0]["in_flight"] == 0


@pytest.mark.asyncio
async def test_what_a_replica_that_failed_said_stands_in_no_exception_of_ours():
    said = ConnectionError("no record found for PROMPTSECRET")
    unreached = await fails(gateway_of(r1=lambda: said), MCPUnavailable)
    assert "found for" in str(unreached) and "PROMPTSECRET" not in str(unreached)
    refused = MCPGateway(gateway_of(r1=lambda: said)._registry, lambda *_: said)
    refused._get_breaker("search", "r1").admit = _refuses
    assert str(await fails(refused, MCPUnavailable)).endswith("Tried: []. Last error: None")


async def _refuses(*_):
    return None
