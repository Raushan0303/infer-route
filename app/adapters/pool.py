"""How many connections each provider's calls may hold (WIRE-R4, PERF-02b).

Every call in flight holds one, a stream for as long as it runs. The pool was
fixed at 100 while the gateway let in 512 calls, so four tenants at their
default limit filled a provider's pool and everyone else got a 503. The pool
now has room for every call the gateway lets in, and
INFERROUTE_UPSTREAM_MAX_CONNECTIONS sets it per provider, comma-separated:

    anthropic=800,vllm=64

A provider not listed has INFERROUTE_GATEWAY_MAX_IN_FLIGHT connections, and
while another provider can serve, its calls hold no more than three quarters
of the gateway's places (INFERROUTE_PROVIDER_IN_FLIGHT_SHARE), fewer when it
looks hung (app/resilience/in_flight.py). Each
vLLM replica has a pool of its own, of vllm's size: 4 replicas hold 256. A
smaller number is allowed, to protect a small self-hosted server: calls past
it wait 5 s for a connection, then get a 503 gateway_overloaded.
"""
import logging

logger = logging.getLogger("inferroute")

# An adapter's pool when nobody sets one: the default of INFERROUTE_GATEWAY_MAX_IN_FLIGHT.
DEFAULT_MAX_CONNECTIONS = 512
# A health probe has a client of its own, so a full pool cannot make a healthy provider look down.
PROBE_CONNECTIONS = 2
# Shorter than a probe may take (INFERROUTE_HEALTH_CHECK_TIMEOUT_S, 5 s), so a
# probe that got no connection says so, instead of being cut off as a failure.
PROBE_POOL_WAIT_S = 1.0


def parse_max_connections(setting: str) -> dict[str, int]:
    """The setting as {provider: connections}. A malformed entry is a ValueError naming it, at startup."""
    parsed: dict[str, int] = {}
    for entry in (part.strip() for part in setting.split(",")):
        if not entry:
            continue
        provider, _, value = (part.strip() for part in entry.partition("="))
        if not provider or not value.isascii() or not value.isdigit() or int(value) < 1:
            raise ValueError(f"INFERROUTE_UPSTREAM_MAX_CONNECTIONS: {entry!r} is not provider=connections, with "
                             "connections a whole number of at least 1")
        parsed[provider] = int(value)
    return parsed


def max_connections_for(provider_id: str, setting: str, max_in_flight: int) -> int:
    """The pool size of `provider_id`'s calls: its own from the setting, else one for each call let in."""
    connections = parse_max_connections(setting).get(provider_id, max_in_flight)
    if connections < max_in_flight:
        logger.warning("%s has %d connections, fewer than the %d calls the gateway lets in at once: calls past "
                       "them get a 503 gateway_overloaded", provider_id, connections, max_in_flight)
    return connections
