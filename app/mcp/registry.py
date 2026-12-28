import logging
import time
from dataclasses import dataclass, field

from app.core.config import settings
from app.core.database import POOL_ACQUIRE_TIMEOUT_S, Database, UndefinedTableError
from app.observability.metrics import mcp_replica_health

logger = logging.getLogger("inferroute")

# The longest an unhealthy replica waits for its next trial call, while the tool's others answer.
_TRIAL_AT_LEAST_EVERY_S = 300.0
# The same after a trial that got the call and never answered: it cost its caller an error, and up to the call's
# whole deadline, where a refused connection costs a moment and nobody's answer.
# Default taken 2026-12-28, owner to confirm.
_TRIAL_AFTER_NO_ANSWER_S = 900.0


@dataclass
class MCPReplica:
    replica_id: str
    tool_name: str
    endpoint: str
    healthy: bool = True
    in_flight: int = 0
    # While it is unhealthy: when a call may try it before the healthy ones (time.monotonic()), and the wait before that.
    trial_at: float = 0.0
    trial_wait_s: float = 0.0


_SAVE = """INSERT INTO mcp_replicas (tool_name, replica_id, endpoint) VALUES ($1, $2, $3)
    ON CONFLICT (tool_name, replica_id) DO UPDATE SET endpoint = EXCLUDED.endpoint, registered_at = NOW()"""


class MCPRegistry:
    """The MCP replicas each tool may be served by: in memory for routing, and in Postgres (mcp_replicas) to outlive a restart.

    A registration lived in a dict only, so every restart or deploy forgot
    every server the operator had registered, and a tool call got a 404
    until someone registered it again (OP-04). Each instance loads the table
    at start (load()); one registered through another instance reaches this
    one at its next start.
    """

    def __init__(self, database: Database | None = None):
        self._replicas: dict[str, dict[str, MCPReplica]] = {}
        self._rr_index: dict[str, int] = {}
        self._db = database  # None: memory only (tests)
        # (tool, replica) pairs removed by this process: a start-time load that
        # read them before the removal must not bring them back.
        self._removed: set[tuple[str, str]] = set()

    def register(self, tool_name: str, replica_id: str, endpoint: str):
        if tool_name not in self._replicas:
            self._replicas[tool_name] = {}
            self._rr_index[tool_name] = 0

        replica = MCPReplica(replica_id=replica_id, tool_name=tool_name, endpoint=endpoint)
        self._replicas[tool_name][replica_id] = replica
        self._removed.discard((tool_name, replica_id))
        mcp_replica_health.labels(tool_name=tool_name, replica_id=replica_id).set(1)
        logger.info("MCP replica registered: tool=%s replica=%s", tool_name, replica_id)

    async def keep(self, tool_names: list[str], replica_id: str, endpoint: str) -> bool:
        """Store the registration of `replica_id` for each of `tool_names` in Postgres, in one transaction.

        True when Postgres has it. False when it could not be stored: it then
        lives in this process only, until the next restart, and is logged.
        """
        if self._db is None:
            return False
        try:
            pool = await self._db.get_pool()
            async with pool.acquire(timeout=POOL_ACQUIRE_TIMEOUT_S) as conn, conn.transaction():
                for tool_name in tool_names:
                    await conn.execute(_SAVE, tool_name, replica_id, endpoint)
        except Exception as e:
            logger.warning("MCP replica %s of %s not stored in Postgres (this process only, until it restarts): "
                           "%s: %s", replica_id, tool_names, type(e).__name__, e)
            return False
        return True

    async def load(self) -> int:
        """Register each replica Postgres has that this process does not know (at start): how many.

        0 when its table is not there. Raises when Postgres cannot be asked,
        so that the caller tries again. A replica this process registered or
        removed meanwhile (the load is retried while Postgres is away) is
        newer than the row and stays as it is: re-registering it would put an
        old endpoint back, and mark a failing replica healthy.
        """
        if self._db is None:
            return 0
        pool = await self._db.get_pool()
        try:
            async with pool.acquire(timeout=POOL_ACQUIRE_TIMEOUT_S) as conn:
                rows = await conn.fetch("SELECT tool_name, replica_id, endpoint FROM mcp_replicas "
                                        "ORDER BY registered_at")
        except UndefinedTableError:
            logger.warning("Postgres has no mcp_replicas table yet (run `python -m app.migrate`): "
                           "MCP registrations are kept in this process only")
            return 0
        unknown = [row for row in rows if not self._has_seen(row["tool_name"], row["replica_id"])]
        for row in unknown:
            self.register(row["tool_name"], row["replica_id"], row["endpoint"])
        return len(unknown)

    def _has_seen(self, tool_name: str, replica_id: str) -> bool:
        """Whether this process registered or removed the replica of the tool."""
        return replica_id in self._replicas.get(tool_name, {}) or (tool_name, replica_id) in self._removed

    async def remove(self, replica_id: str, tool_name: str | None = None) -> tuple[list[str], bool]:
        """Remove the replica (of `tool_name`, or of every tool) here and from Postgres.

        Returns the tools it served, and whether Postgres no longer has it
        (False: Postgres was not reached, so the next start loads it again).
        Since registrations outlive a restart, only this takes one back:
        a mistaken endpoint, or a host that changed hands, would otherwise
        get tenants' tool arguments at every start, for ever.
        """
        tools = {tool for tool, replicas in self._replicas.items()
                 if replica_id in replicas and tool_name in (None, tool)}
        for tool in tools:
            self.deregister(tool, replica_id)
        if self._db is None:  # memory only: no Postgres holds it
            return sorted(tools), True
        try:
            pool = await self._db.get_pool()
            async with pool.acquire(timeout=POOL_ACQUIRE_TIMEOUT_S) as conn:
                rows = await conn.fetch("DELETE FROM mcp_replicas WHERE replica_id = $1 "
                                        "AND ($2::text IS NULL OR tool_name = $2) RETURNING tool_name",
                                        replica_id, tool_name)
        except Exception as e:
            logger.warning("MCP replica %s not removed from Postgres (the next start loads it again): %s: %s",
                           replica_id, type(e).__name__, e)
            return sorted(tools), False
        return sorted(tools | {row["tool_name"] for row in rows}), True

    def deregister(self, tool_name: str, replica_id: str):
        if tool_name in self._replicas and replica_id in self._replicas[tool_name]:
            del self._replicas[tool_name][replica_id]
            self._removed.add((tool_name, replica_id))
            if not self._replicas[tool_name]:  # a tool no replica serves is no longer listed
                del self._replicas[tool_name]
                self._rr_index.pop(tool_name, None)
            try:
                mcp_replica_health.remove(tool_name, replica_id)
            except KeyError:
                pass
            logger.info("MCP replica deregistered: tool=%s replica=%s", tool_name, replica_id)

    def knows(self, tool_name: str) -> bool:
        """True when a replica of the tool was registered (healthy or not)."""
        return tool_name in self._replicas

    def get_healthy(self, tool_name: str) -> list[MCPReplica]:
        if tool_name not in self._replicas:
            return []
        return [r for r in self._replicas[tool_name].values() if r.healthy]

    def in_call_order(self, tool_name: str, *, may_try: bool = True) -> list[MCPReplica]:
        """Every replica of the tool: those whose last call worked first, and of those the least busy first.

        The first replica used to take every call, so one tenant's slow calls
        slowed every other tenant's while the next replica stood idle.

        A replica marked unhealthy comes last, so while the others answer no
        call would reach it, and after one failure it stayed out for good.
        One call puts it first once the breakers' cooldown has passed, then
        after twice that, and so on up to _TRIAL_AT_LEAST_EVERY_S. A replica
        that is still down costs that call the wait for a connection, and the
        next replica is asked. One that takes the call and hangs costs the
        caller its answer, so there is no other trial while a call is out on
        it, and the next waits _TRIAL_AFTER_NO_ANSWER_S. `may_try` is False
        for a call that has less time than the gateway gives: it is no trial.
        """
        replicas = list(self._replicas.get(tool_name, {}).values())
        now = time.monotonic()
        trial = None
        if may_try and any(r.healthy for r in replicas):  # else calls reach them all, and none is spared
            due = [r for r in replicas if not r.healthy and now >= r.trial_at and not r.in_flight]
            trial = min(due, key=lambda r: r.trial_at, default=None)  # the longest due, so that none keeps others out
        if trial is not None:
            trial.trial_wait_s = min(2 * trial.trial_wait_s, _TRIAL_AT_LEAST_EVERY_S)
            trial.trial_at = now + trial.trial_wait_s
        return sorted(replicas, key=lambda r: (r is not trial, not r.healthy, r.in_flight))

    def select(self, tool_name: str) -> MCPReplica | None:
        healthy = self.get_healthy(tool_name)
        if not healthy:
            return None

        idx = self._rr_index.get(tool_name, 0) % len(healthy)
        self._rr_index[tool_name] = idx + 1
        return healthy[idx]

    def mark_unhealthy(self, tool_name: str, replica_id: str, *, trial_unanswered: bool = False):
        """`trial_unanswered`: the call was its trial, and it got the call and never answered."""
        if tool_name in self._replicas and replica_id in self._replicas[tool_name]:
            replica = self._replicas[tool_name][replica_id]
            if replica.healthy:  # else its trials go on as they were
                replica.trial_wait_s = float(settings.mcp_circuit_breaker_cooldown)
                replica.trial_at = time.monotonic() + replica.trial_wait_s
            elif trial_unanswered:
                replica.trial_wait_s = _TRIAL_AFTER_NO_ANSWER_S
                replica.trial_at = time.monotonic() + replica.trial_wait_s
            replica.healthy = False
            mcp_replica_health.labels(tool_name=tool_name, replica_id=replica_id).set(0)
            logger.warning("MCP replica marked unhealthy: tool=%s replica=%s", tool_name, replica_id)

    def mark_healthy(self, tool_name: str, replica_id: str):
        if tool_name in self._replicas and replica_id in self._replicas[tool_name]:
            replica = self._replicas[tool_name][replica_id]
            if not replica.healthy:  # every successful call lands here: log the recovery only
                logger.info("MCP replica marked healthy: tool=%s replica=%s", tool_name, replica_id)
            replica.healthy = True
            mcp_replica_health.labels(tool_name=tool_name, replica_id=replica_id).set(1)

    def increment_in_flight(self, tool_name: str, replica_id: str):
        if tool_name in self._replicas and replica_id in self._replicas[tool_name]:
            self._replicas[tool_name][replica_id].in_flight += 1

    def decrement_in_flight(self, tool_name: str, replica_id: str):
        if tool_name in self._replicas and replica_id in self._replicas[tool_name]:
            self._replicas[tool_name][replica_id].in_flight = max(0, self._replicas[tool_name][replica_id].in_flight - 1)

    def get_status(self) -> list[dict]:
        status = []
        for tool_name, replicas in self._replicas.items():
            for replica_id, replica in replicas.items():
                status.append({
                    "tool_name": tool_name,
                    "replica_id": replica_id,
                    "endpoint": replica.endpoint,
                    "healthy": replica.healthy,
                    "in_flight": replica.in_flight,
                })
        return status

    def list_tools(self) -> list[str]:
        return list(self._replicas.keys())
