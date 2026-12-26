"""MCP gateway: load-balanced, circuit-broken tools/call to MCP server replicas.

Speaks the real Model Context Protocol through the official SDK client
(JSON-RPC over Streamable HTTP): replicas are MCP servers, discovery is
`tools/list`, invocation is `tools/call`. Per-replica circuit breakers and
failover are InferRoute's addition on top of the protocol.

Error semantics:
  * transport / server failure  → breaker records a failure, fail over
  * tool error (is_error=True)  → MCPToolError to the caller, no failover
    and no breaker penalty: the replica is healthy, the arguments were bad

A replica that failed is not dropped: the next call tries it after the
replicas whose last call worked, and its circuit breaker alone stops calls
to it (after mcp_circuit_breaker_threshold failures), then lets one through
after mcp_circuit_breaker_cooldown seconds. One failed call used to mark it
unhealthy for good, so one tenant's bad luck switched the tool off for all.

The tool server is told which tenant called, as an opaque ID in the call's
_meta (CALLER_META_KEY): the same ID providers see (tenancy.upstream_id_for).
"""
import logging
from collections.abc import Callable
from typing import cast

from mcp import Client
from mcp_types import RequestParamsMeta

from app.core.config import settings
from app.mcp.registry import MCPRegistry
from app.observability.metrics import mcp_tool_invoke_total
from app.resilience.circuit_breaker import CircuitBreaker

logger = logging.getLogger("inferroute")


class MCPToolError(Exception):
    """The tool ran and reported an error (CallToolResult.is_error)."""


class MCPToolNotFound(LookupError):
    """No replica was ever registered for the tool: the caller's mistake, not an outage."""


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


class MCPGateway:

    def __init__(self, registry: MCPRegistry, client_factory: Callable[[str], Client] = Client):
        self._registry = registry
        self._breakers: dict[str, CircuitBreaker] = {}
        # endpoint → MCP client (a URL means Streamable HTTP). Injectable so
        # tests can connect to in-process MCP servers.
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
        return self._breakers[key]

    async def discover(self, endpoint: str, replica_id: str) -> list[str]:
        """tools/list on an MCP server; register it as a replica of each tool."""
        async with self._client_factory(endpoint) as client:
            result = await client.list_tools()
        names = [t.name for t in result.tools]
        for name in names:
            self._registry.register(name, replica_id, endpoint)
        logger.info("MCP discover endpoint=%s replica=%s tools=%s", endpoint, replica_id, names)
        return names

    async def invoke(self, tool_name: str, arguments: dict, *, caller: str | None = None) -> dict:
        """tools/call on the first replica that answers. `caller`: the tenant's opaque upstream ID."""
        tried = []
        last_error = None

        if not self._registry.knows(tool_name):
            mcp_tool_invoke_total.labels(tool_name=UNKNOWN_TOOL_LABEL, status="not_found").inc()
            raise MCPToolNotFound(tool_name)

        replicas = self._registry.in_call_order(tool_name)
        if not replicas:
            mcp_tool_invoke_total.labels(tool_name=tool_name, status="no_replicas").inc()
            raise RuntimeError(f"No healthy replicas for tool '{tool_name}'")
        # _meta is an open map (extra_items): any key under the caller's own prefix is allowed.
        meta = cast(RequestParamsMeta, {CALLER_META_KEY: caller}) if caller else None

        for replica in replicas:
            breaker = self._get_breaker(tool_name, replica.replica_id)
            if not await breaker.can_execute():
                logger.debug("Skipping replica %s — breaker open", replica.replica_id)
                continue

            tried.append(replica)
            self._registry.increment_in_flight(tool_name, replica.replica_id)
            try:
                async with self._client_factory(replica.endpoint) as client:
                    result = await client.call_tool(tool_name, arguments, meta=meta)
            except Exception as e:
                last_error = e
                await breaker.record_failure()
                self._registry.mark_unhealthy(tool_name, replica.replica_id)
                mcp_tool_invoke_total.labels(tool_name=tool_name, status="error").inc()
                logger.warning("MCP replica %s failed: %s. Trying next.", replica.replica_id, e)
                continue
            finally:
                self._registry.decrement_in_flight(tool_name, replica.replica_id)

            await breaker.record_success()
            self._registry.mark_healthy(tool_name, replica.replica_id)
            if result.is_error:
                mcp_tool_invoke_total.labels(tool_name=tool_name, status="tool_error").inc()
                raise MCPToolError(" ".join(getattr(c, "text", "") for c in result.content))
            mcp_tool_invoke_total.labels(tool_name=tool_name, status="success").inc()
            return _payload(result)

        raise RuntimeError(
            f"All replicas for tool '{tool_name}' failed. Tried: {[r.replica_id for r in tried]}. Last error: {last_error}"
        )

    async def close(self):
        pass
