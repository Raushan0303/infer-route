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


def shows_up(models_status: int) -> bool | None:
    """What the status of a provider's models list says of its chat calls, in health_check()'s words.

    A 429 is about the rate, and proves the provider is up, as its breaker
    takes a 429 to a call. An overloaded one (a 529, a 503) answers some calls
    and not others: the calls themselves show which, to the breaker.
    """
    if models_status in (503, 529):
        return None
    return models_status in (200, 429)


class LLMProviderAdapter(Protocol):

    async def complete(self, request: InferRouteRequest, extra_headers: dict | None = None) -> InferRouteResponse:
        ...

    def stream(self, request: InferRouteRequest, extra_headers: dict | None = None) -> AsyncIterator[StreamEvent]:
        """An async generator of stream events: StreamStart first, StreamEnd last (app/adapters/stream_events.py)."""
        ...

    async def health_check(self) -> bool | None:
        """True: up. False: down. None: no result (it never went out, or was told "overloaded"): the last verdict stays."""
        ...

    async def close(self) -> None:
        ...
