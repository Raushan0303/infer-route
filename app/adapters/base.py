from collections.abc import AsyncIterator
from typing import Protocol

from app.adapters.stream_events import StreamEvent
from app.gateway.models import InferRouteRequest, InferRouteResponse

# Of the headers the gateway hands to adapters, only W3C trace context goes
# upstream. x-tenant-id and the upstream-share weight are InferRoute's own
# routing inputs: a provider has no use for them and should not learn our
# tenant ids.
_UPSTREAM_HEADERS = ("traceparent", "tracestate")


def upstream_headers(extra_headers: dict | None) -> dict[str, str] | None:
    if not extra_headers:
        return None
    kept = {k: v for k, v in extra_headers.items() if k.lower() in _UPSTREAM_HEADERS and v}
    return kept or None


class LLMProviderAdapter(Protocol):

    async def complete(self, request: InferRouteRequest, extra_headers: dict | None = None) -> InferRouteResponse:
        ...

    def stream(self, request: InferRouteRequest, extra_headers: dict | None = None) -> AsyncIterator[StreamEvent]:
        """An async generator of stream events: StreamStart first, StreamEnd last (app/adapters/stream_events.py)."""
        ...

    async def health_check(self) -> bool | None:
        """True: up. False: down. None: no result, since the probe never went out (it leaves the last verdict)."""
        ...

    async def close(self) -> None:
        ...
