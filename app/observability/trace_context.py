"""W3C Trace Context for one request: the caller's trace when it sent a valid one, a new trace otherwise.

    traceparent: 00-<trace-id, 32 hex>-<parent-id, 16 hex>-<trace-flags, 2 hex>

A traceparent that does not parse is ignored, and the request starts a new
trace, as the spec requires (https://www.w3.org/TR/trace-context/,
"traceparent Header"): an id passed on unchecked would break every system
downstream that validates it. tracestate is kept only with a valid
traceparent, for the same reason.

The gateway is one hop in the trace. Its span id is the parent of every
upstream call (the traceparent adapters forward), and X-Trace-Id on every
response lets a caller find the request in its own traces and in usage_log.
"""
import re
import secrets
from dataclasses import dataclass

from app.core.config import settings

# Lowercase hex only: the spec defines the fields as HEXDIGLC.
_TRACEPARENT = re.compile(r"([0-9a-f]{2})-([0-9a-f]{32})-([0-9a-f]{16})-([0-9a-f]{2})(-.*)?")
_ZERO_TRACE_ID = "0" * 32
_ZERO_SPAN_ID = "0" * 16
_INVALID_VERSION = "ff"
SAMPLED, NOT_SAMPLED = "01", "00"
_RATIO_BITS = (1 << 64) - 1


@dataclass(frozen=True)
class Traceparent:
    version: str
    trace_id: str
    parent_id: str
    flags: str


def parse_traceparent(value: str | None) -> Traceparent | None:
    """The traceparent's fields, or None when it is missing or invalid."""
    if not value:
        return None
    match = _TRACEPARENT.fullmatch(value.strip())
    if match is None:
        return None
    version, trace_id, parent_id, flags, rest = match.groups()
    if version == _INVALID_VERSION or trace_id == _ZERO_TRACE_ID or parent_id == _ZERO_SPAN_ID:
        return None
    if version == "00" and rest:
        return None  # version 00 has exactly four fields; later versions may append more
    return Traceparent(version, trace_id, parent_id, flags)


def is_sampled(flags: str) -> bool:
    """Whether trace-flags ("01", "03") have the sampled bit set."""
    return bool(int(flags, 16) & 1)


def in_sampled_share(trace_id: int, ratio: float) -> bool:
    """Whether a trace is in the share `ratio` of all traces: OpenTelemetry's rule (the id's low 64 bits).

    Worked out from the id, so the flag sent upstream when the request
    arrives and the export when it ends (app/observability/trace_export.py)
    agree with nothing passed between them.
    """
    return trace_id & _RATIO_BITS < round(ratio * (_RATIO_BITS + 1))


def new_trace_id() -> str:
    return secrets.token_hex(16)


def new_span_id() -> str:
    return secrets.token_hex(8)


@dataclass
class TraceContext:
    """This request's place in a trace."""

    trace_id: str
    span_id: str  # the gateway's own span: the parent of the upstream calls
    parent_id: str = ""  # the caller's span, when it sent a valid traceparent
    flags: str = SAMPLED
    tracestate: str = ""

    @classmethod
    def from_headers(cls, traceparent: str | None, tracestate: str | None = None, *,
                     sampled: bool = True) -> "TraceContext":
        """The caller's trace, continued, with the caller's sampled flag; or a new one.

        A new one is sampled when the gateway records traces and the trace is
        in the share INFERROUTE_TRACE_SAMPLE_RATIO exports.
        """
        parsed = parse_traceparent(traceparent)
        if parsed is None:
            trace_id = new_trace_id()
            sampled = sampled and in_sampled_share(int(trace_id, 16), settings.trace_sample_ratio)
            return cls(trace_id=trace_id, span_id=new_span_id(), flags=SAMPLED if sampled else NOT_SAMPLED)
        return cls(trace_id=parsed.trace_id, span_id=new_span_id(), parent_id=parsed.parent_id,
                   flags=parsed.flags, tracestate=(tracestate or "").strip())

    def traceparent(self) -> str:
        """The traceparent for an upstream call, whose parent is this gateway span."""
        return f"00-{self.trace_id}-{self.span_id}-{self.flags}"

    def upstream_headers(self) -> dict[str, str]:
        headers = {"traceparent": self.traceparent()}
        if self.tracestate:
            headers["tracestate"] = self.tracestate
        return headers
