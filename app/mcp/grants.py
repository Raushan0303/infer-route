"""Which MCP tools a caller may list and call (SEC-G5).

A tool is granted by the tenant's plan: its limits' `mcp_tools`, names or
globs, set by the admin with PUT /v1/admin/tenants/{tenant}. A plan that sets
none gets INFERROUTE_MCP_DEFAULT_TOOLS, which is empty by default: no tool
until one is granted. A key's own `mcp_tools` can only narrow its plan's, so
a provisioning token, which may set a key's limits, can never grant a tool.

Unlike a model allowlist, an empty list grants nothing: a tool runs with the
operator's credentials on the operator's servers, so it is opted into.
"""
from collections.abc import Iterable
from fnmatch import fnmatchcase

from app.auth.authenticator import Principal
from app.core.config import settings


def default_tool_grants() -> tuple[str, ...]:
    """INFERROUTE_MCP_DEFAULT_TOOLS: what a plan that names no tools is granted."""
    return tuple(p.strip() for p in settings.mcp_default_tools.split(",") if p.strip())


def _matches(patterns: Iterable[str], tool: str) -> bool:
    return any(fnmatchcase(tool, pattern) for pattern in patterns)


def tool_granted(principal: Principal, tool: str) -> bool:
    """True when the caller's plan grants `tool` and its key does not filter it out."""
    plan = principal.tenant_limits.mcp_tools
    if not _matches(default_tool_grants() if plan is None else plan, tool):
        return False
    narrowed = principal.key_limits.mcp_tools
    return narrowed is None or _matches(narrowed, tool)
