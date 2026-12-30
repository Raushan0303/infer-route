"""MCP gateway: load-balanced, circuit-broken tools/call to MCP server replicas.

Speaks the real Model Context Protocol through the official SDK client
(JSON-RPC over Streamable HTTP): replicas are MCP servers, discovery is
`tools/list`, invocation is `tools/call`. Per-replica circuit breakers and
failover are InferRoute's addition on top of the protocol.

What a call's end means, by the rules the chat route has:
  * no connection, or no MCP handshake within upstream_connect_timeout_s
    -> the replica failed, and nothing was sent: the next one is asked
  * every tools/call that went out was turned away before the tool, by its
    HTTP reply: a 401, 404 or 429, a 503 with a Retry-After, a redirect that
    was not followed (Exchange.tool_never_got_it) -> the same
  * none went out, as it could not be written -> the next one is asked, and
    that counts nowhere: it was the gateway's own doing, not the replica's.
    Had the replica dropped an earlier message, it is the replica's failure
  * no connection, as this process has no file left to open one with
    (app/core/open_files.py) -> MCPBusy. The next replica's needs one too,
    and no replica has failed: it counts nowhere
  * the tool server answered, with a result or with a JSON-RPC error of any
    kind -> the replica works; the answer is the caller's (MCPToolError). So
    is any other HTTP 4xx to the only call sent: the handshake went through,
    so it is this call's arguments that a proxy refuses (a 413)
  * the tool answered, and the calls in flight leave no room for what it
    said (app/mcp/connection.py) -> MCPNoRoom. The replica works.
  * tools/call was sent, and it ended in any other way: the connection
    dropped, the call's deadline passed, a proxy answered with another HTTP
    5xx (Envoy says 503 also when the server dropped a call it had taken) or
    a page of its own, or the SDK's question after the result failed
    -> MCPNoAnswer. The tool may have run, and it may have sent a mail or
    booked a flight, so no other replica is asked. An end nobody thought of
    is one of these.

A failure counts on the breakers as the failure of the tenant that called
(app/resilience/breakers.py): its own calls alone never switch a replica off
for the others. They did: three calls with an argument the tool fails on, by
one tenant, and every tenant's next call was refused. A deadline the caller
made shorter than the gateway's own proves nothing about the replica, and
counts nowhere, but for a trial (below): a replica that leaves one unanswered
is not tried again soon.

A replica that failed is not dropped: the next call tries it after the
replicas whose last call worked, and its circuit breaker alone stops calls
to it (after mcp_circuit_breaker_threshold failures), then lets one through
after mcp_circuit_breaker_cooldown seconds. One failed call used to mark it
unhealthy for good, so one tenant's bad luck switched the tool off for all.
While the others answer, a call now and then asks it first
(MCPRegistry.in_call_order), so it gets its share back once it works.

The tool server is told which tenant called, as an opaque ID in the call's
_meta (CALLER_META_KEY): the same ID providers see (tenancy.upstream_id_for).
"""
import logging
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field
from typing import cast

import anyio
from mcp import Client, MCPError
from mcp.shared.exceptions import ConnectionClosedError, RequestTimeoutError, SessionNotFoundError
from mcp_types import PARSE_ERROR, CallToolResult, RequestParamsMeta
from pydantic import ValidationError

from app.core.config import settings
from app.core.open_calls import cancelled_by_stop
from app.mcp.connection import Exchange, HTTPFailure, NoRoomForResult, ResultRefused, tool_server
from app.mcp.registry import MCPRegistry, MCPReplica
from app.observability.log_words import told_apart
from app.observability.metrics import mcp_tool_invoke_total
from app.resilience.breakers import BreakerBoard, Gate
from app.resilience.circuit_breaker import CircuitBreaker
from app.resilience.in_flight import backend_answered, backend_full, enter_backend

logger = logging.getLogger("inferroute")


class MCPToolError(Exception):
    """The tool server answered the call with an error: the tool's own, or a refusal of the call."""

    foreign_text = True  # its words are the tool server's, for the caller; a log line gets the known ones


class MCPToolNotFound(LookupError):
    """No replica was ever registered for the tool: the caller's mistake, not an outage."""


class MCPUnavailable(RuntimeError):
    """No replica got the call, so the tool did not run. `retry_after_s`: set when every breaker refused it."""

    def __init__(self, message: str, *, retry_after_s: float | None = None):
        super().__init__(message)
        self.retry_after_s = retry_after_s


class MCPBusy(MCPUnavailable):
    """The gateway had no place for the call, and the tool did not run. `full`: the cause that
    inferroute_gateway_overloaded_total counts. "provider_share": the tool's servers have all the calls one backend may
    have now (app/resilience/in_flight.py). "open_files": no file was left for the connection."""

    def __init__(self, message: str, *, full: str):
        super().__init__(message, retry_after_s=1)
        self.full = full


class MCPNoAnswer(RuntimeError):
    """A replica got the call, and no answer came that says how it went: the tool may have run. `timed_out`: the
    call's deadline passed. `stopped`: the gateway stopped first."""

    def __init__(self, message: str, *, timed_out: bool, stopped: bool = False):
        super().__init__(message)
        self.timed_out = timed_out
        self.stopped = stopped


class MCPNoRoom(RuntimeError):
    """The tool ran, and its result was dropped for want of memory. `status`: 429, the tenant's own calls hold too
    much; 503, everyone's do."""

    def __init__(self, message: str, *, status: int):
        super().__init__(message)
        self.status = status


class MCPStopped(RuntimeError):
    """The gateway stopped before any replica got the call: the tool did not run."""


class MCPDeadline(RuntimeError):
    """The call's deadline passed before any replica got it."""


# The tool_name label of a call to a tool nobody registered. The caller
# writes the name in the URL, so it must not become a series of its own.
UNKNOWN_TOOL_LABEL = "unknown"

# Where a tools/call names its caller: a _meta key under InferRoute's own
# prefix (MCP reserves io.modelcontextprotocol/ for itself).
CALLER_META_KEY = "inferroute/tenant"


def _payload(result) -> dict:
    if result.structured_content is not None:
        return result.structured_content
    return {"content": [getattr(c, "text", None) for c in result.content]}


# How long a connection may take to close once the result is in hand: the caller is waiting for it.
_CLOSE_WITHIN_S = 2.0

# The SDK's errors for a request nothing answered.
_NOT_ANSWERED = (ConnectionClosedError, RequestTimeoutError, SessionNotFoundError)
# What an answer raises: an error, a result the SDK or the gateway does not read, or one that breaks the tool's own schema.
_ANSWERED = (MCPError, ResultRefused, NoRoomForResult, RuntimeError, ValidationError)


@dataclass
class _Attempt:
    """One replica's part in a call, as far as it got."""

    exchange: Exchange = field(default_factory=Exchange)
    sent: bool = False  # the replica finished the handshake, and tools/call began to go out
    result: CallToolResult | None = None
    error: Exception | None = None
    cut_off: bool = False  # by the handshake's limit, the call's deadline or a stop of the gateway
    stopped: bool = False  # by the stop

    @property
    def may_have_run(self) -> bool:
        return self.sent and not self.exchange.tool_never_got_it

    @property
    def refusal(self) -> Exception | None:
        """The error the tool server answered the call with, if that is how it ended."""
        error = self.error
        if isinstance(error, HTTPFailure):
            answered = error.of_the_arguments
        elif isinstance(error, MCPError):
            # PARSE_ERROR is what the SDK says of an answer that is no JSON. Past the result, the error is of its question.
            answered = not (isinstance(error, _NOT_ANSWERED) or error.code == PARSE_ERROR
                            or self.exchange.after_the_result)
        else:
            answered = isinstance(error, _ANSWERED)
        got_there = self.may_have_run or self.exchange.headers_refused
        return error if got_there and not self.cut_off and answered else None

    @property
    def never_left(self) -> bool:
        """Whether the call failed on this side of the connection, which says nothing of the replica. Not so when the
        replica left an earlier message without a reply: then no call can follow it."""
        exchange = self.exchange
        return (self.sent and exchange.in_use and not exchange.calls and not exchange.unanswered
                and exchange.fault is None and not self.cut_off)

    @property
    def failure(self) -> str:
        """How it ended, for the operator: which fault it is, in the known words of whoever said so."""
        if self.error is None:
            said = "no answer in time"
        else:
            said = told_apart(self.error)
        if self.exchange.reply and not isinstance(self.error, HTTPFailure):
            said += f" (the last reply: {self.exchange.reply})"
        return said + (" when asked for its tools after the result" if self.exchange.after_the_result else "")


class MCPGateway:

    def __init__(self, registry: MCPRegistry,
                 client_factory: Callable[[str, Exchange], AbstractAsyncContextManager[Client]] = tool_server):
        self._registry = registry
        self._breakers: dict[str, CircuitBreaker] = {}  # one per replica of a tool, shared by every tenant
        self._board = BreakerBoard(self._breakers)  # and each tenant's own beside it
        # endpoint, and what to tell of the exchange -> a connected MCP client.
        # Injectable so tests can connect to in-process MCP servers.
        self._client_factory = client_factory

    def _breaker_key(self, tool_name: str, replica_id: str) -> str:
        return f"{tool_name}:{replica_id}"

    def _get_breaker(self, tool_name: str, replica_id: str) -> CircuitBreaker:
        key = self._breaker_key(tool_name, replica_id)
        if key not in self._breakers:
            self._breakers[key] = CircuitBreaker(
                provider_id=key,
                failure_threshold=settings.mcp_circuit_breaker_threshold,
                cooldown_seconds=settings.mcp_circuit_breaker_cooldown,
            )
            self._board.report(key)
        return self._breakers[key]

    def _gate(self, tool_name: str, replica_id: str, caller: str | None) -> Gate:
        self._get_breaker(tool_name, replica_id)
        return self._board.gate(self._breaker_key(tool_name, replica_id), tenant=caller)

    async def discover(self, endpoint: str, replica_id: str) -> list[str]:
        """tools/list on an MCP server; register it as a replica of each tool. Raises MCPUnavailable when it fails."""
        attempt = _Attempt()
        with anyio.fail_after(settings.request_deadline_s):
            try:
                async with self._client_factory(endpoint, attempt.exchange) as client:
                    result = await client.list_tools()
            except Exception as e:
                attempt.error = e
                raise MCPUnavailable(attempt.failure) from e
        names = [t.name for t in result.tools]
        for name in names:
            self._registry.register(name, replica_id, endpoint)
        logger.info("MCP discover endpoint=%s replica=%s tools=%s", endpoint, replica_id, names)
        return names

    async def invoke(self, tool_name: str, arguments: dict, *, caller: str | None = None,
                     deadline_s: float | None = None, hold: Callable[[int], None] | None = None) -> dict:
        """tools/call on the first replica that takes it.

        `caller`: the tenant's opaque upstream ID, whose failures these are.
        `deadline_s`: for the whole call, every replica together; the
        gateway's own (request_deadline_s) when not given.
        `hold`: counts the bytes of memory the answer takes, or raises the
        GatewayError when there is no room for them (BodyHold.grow_by).
        """
        if not self._registry.knows(tool_name):
            mcp_tool_invoke_total.labels(tool_name=UNKNOWN_TOOL_LABEL, status="not_found").inc()
            raise MCPToolNotFound(tool_name)

        # _meta is an open map (extra_items): any key under the caller's own prefix is allowed.
        meta = cast(RequestParamsMeta, {CALLER_META_KEY: caller}) if caller else None
        deadline_s = settings.request_deadline_s if deadline_s is None else deadline_s
        ends_at = anyio.current_time() + deadline_s
        replicas = self._registry.in_call_order(tool_name, deadline_s=deadline_s)
        # An unhealthy one stands before a healthy one only for its trial.
        trial = replicas[0] if replicas and any(r.healthy for r in replicas) and not replicas[0].healthy else None
        tried: list[str] = []
        last_failure: str | None = None
        breaker_waits: list[float] = []
        busy = False

        for replica in replicas:
            backend = f"tool:{replica.endpoint}"  # one server answers for all its tools
            if backend_full(backend):
                busy = True
                if replica is trial:
                    self._registry.trial_not_made(replica)
                continue
            gate = self._gate(tool_name, replica.replica_id, caller)
            if not await gate.admit():
                logger.debug("Skipping replica %s: breaker open", replica.replica_id)
                breaker_waits.append(gate.seconds_until_admitted())
                continue

            tried.append(replica.replica_id)
            leave_backend = enter_backend(backend)
            replica.in_flight += 1  # of this object: one registered again meanwhile has its own calls
            try:
                attempt = await self._attempt(replica, arguments, meta, ends_at, hold)
            except BaseException:
                await gate.no_verdict()  # cancelled (a shutdown): it says nothing about the replica
                raise
            finally:
                replica.in_flight -= 1
                leave_backend()
            if attempt.result is not None or attempt.refusal is not None or isinstance(attempt.error, HTTPFailure):
                backend_answered(backend)

            if isinstance(attempt.error, NoRoomForResult) and not attempt.may_have_run:
                await gate.no_verdict()  # not even for what comes before the call: the tool did not run
                raise attempt.error.refusal
            if attempt.result is not None or attempt.refusal is not None:
                await gate.succeeded()
                self._registry.mark_healthy(tool_name, replica.replica_id)
                return self._answer(tool_name, attempt)
            if attempt.exchange.no_file and not attempt.may_have_run:
                await gate.no_verdict()
                if replica is trial:
                    self._registry.trial_not_made(replica)
                mcp_tool_invoke_total.labels(tool_name=tool_name, status="busy").inc()
                raise MCPBusy(f"The gateway had no file left to open for a connection to a server of tool '{tool_name}'",
                              full="open_files")

            out_of_time = attempt.cut_off and anyio.current_time() >= ends_at
            if replica is trial and attempt.may_have_run:
                self._registry.put_off_trial(replica)
            if (attempt.stopped or attempt.never_left or attempt.exchange.no_file
                    or out_of_time and deadline_s < settings.request_deadline_s):
                # Not the replica's doing (nor is a stop), or the caller gave it less time than the gateway does.
                await gate.no_verdict()
            else:
                await gate.failed()
                self._registry.mark_unhealthy(tool_name, replica.replica_id)
            last_failure = attempt.failure
            mcp_tool_invoke_total.labels(tool_name=tool_name, status="no_answer" if attempt.may_have_run else "error").inc()
            logger.warning("MCP replica %s failed (the tool may have run: %s): %s", replica.replica_id,
                           attempt.may_have_run, last_failure)
            if attempt.may_have_run:
                raise MCPNoAnswer(f"Replica {replica.replica_id!r} of tool '{tool_name}' got the call and did not "
                                  f"answer: {last_failure}", timed_out=attempt.cut_off, stopped=attempt.stopped)
            if attempt.stopped:
                raise MCPStopped(f"The gateway stopped before a replica of tool '{tool_name}' was reached")
            if out_of_time:
                raise MCPDeadline(f"No replica of tool '{tool_name}' was reached in {deadline_s:g} s. Tried: {tried}")

        if not tried:
            mcp_tool_invoke_total.labels(tool_name=tool_name, status="busy" if busy else "no_replicas").inc()
            if busy:
                raise MCPBusy(f"The servers of tool '{tool_name}' have all the calls they may have now",
                              full="provider_share")
        raise MCPUnavailable(f"All replicas for tool '{tool_name}' failed. Tried: {tried}. Last error: {last_failure}",
                             retry_after_s=min(breaker_waits, default=None) if not tried else None)

    async def _attempt(self, replica: MCPReplica, arguments: dict, meta: RequestParamsMeta | None,
                       ends_at: float, hold: Callable[[int], None] | None) -> _Attempt:
        """The call at one replica. Only a cancel from outside is raised."""
        attempt = _Attempt(Exchange(hold))
        connect_by = anyio.current_time() + settings.upstream_connect_timeout_s
        # anyio's scope, not asyncio.timeout: the SDK closes its session with a request of its own, which a
        # server that hangs would hold for ever, and only a scope goes on cancelling it.
        with anyio.CancelScope(deadline=min(ends_at, connect_by)) as scope, cancelled_by_stop(scope) as stop:
            try:
                async with self._client_factory(replica.endpoint, attempt.exchange) as client:
                    scope.deadline = ends_at
                    attempt.sent = True
                    try:
                        attempt.result = await client.call_tool(replica.tool_name, arguments, meta=meta)
                    except Exception as e:  # kept here: the client's own exit would wrap it in an exception group
                        attempt.error = e
                    scope.deadline = min(ends_at, anyio.current_time() + _CLOSE_WITHIN_S)
            except Exception as e:
                if attempt.error is None:  # else it only failed to close
                    attempt.error = e
        attempt.error = attempt.exchange.fault or attempt.error
        attempt.cut_off = scope.cancel_called and attempt.result is None and attempt.error is None
        attempt.stopped = attempt.cut_off and stop.fired
        return attempt

    @staticmethod
    def _answer(tool_name: str, attempt: _Attempt) -> dict:
        """The tool's result, or the MCPToolError for the error it answered with, or MCPNoRoom."""
        result = attempt.result
        if result is None and isinstance(attempt.error, NoRoomForResult):
            mcp_tool_invoke_total.labels(tool_name=tool_name, status="no_room").inc()
            raise MCPNoRoom(f"Tool '{tool_name}' ran: {attempt.error}", status=attempt.error.refusal.status)
        if result is None:
            mcp_tool_invoke_total.labels(tool_name=tool_name, status="tool_error").inc()
            logger.warning("MCP tool %s answered with an error: %s: %s", tool_name, type(attempt.error).__name__,
                           attempt.error)
            raise MCPToolError(str(attempt.error) if isinstance(attempt.error, (MCPError, ResultRefused, HTTPFailure))
                               else "the tool's result could not be read") from attempt.error
        if result.is_error:
            mcp_tool_invoke_total.labels(tool_name=tool_name, status="tool_error").inc()
            raise MCPToolError(" ".join(getattr(c, "text", "") for c in result.content))
        mcp_tool_invoke_total.labels(tool_name=tool_name, status="success").inc()
        return _payload(result)

    async def close(self):
        pass
