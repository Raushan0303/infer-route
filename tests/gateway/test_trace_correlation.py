"""Trace correlation: the caller's W3C trace is honoured, the provider call joins it, every response names it."""
import re

import pytest

from app.observability.tracing import TracingContext
from app.observability.tracing_backend import NoopBackend

TRACE_ID = "0af7651916cd43dd8448eb211c80319c"
CALLER_SPAN = "b7ad6b7169203331"
TRACEPARENT = f"00-{TRACE_ID}-{CALLER_SPAN}-01"
HEX32, HEX16 = re.compile(r"[0-9a-f]{32}"), re.compile(r"[0-9a-f]{16}")


def upstream_trace(adapter) -> tuple[str, str, str, str]:
    """(version, trace id, parent span id, flags) of the traceparent the provider call carried."""
    version, trace_id, parent_id, flags = adapter.headers[-1]["traceparent"].split("-")
    return version, trace_id, parent_id, flags


@pytest.mark.asyncio
async def test_the_caller_s_trace_runs_through_the_gateway_to_the_provider(harness):
    harness.open_mode()
    adapter = harness.sonnet()
    r = await harness.chat(headers={"traceparent": TRACEPARENT})
    assert r.headers["x-trace-id"] == TRACE_ID
    gateway_span = r.headers["x-span-id"]
    assert HEX16.fullmatch(gateway_span) and gateway_span != CALLER_SPAN
    # The provider call is a child of the gateway's span, in the caller's trace.
    assert upstream_trace(adapter) == ("00", TRACE_ID, gateway_span, "01")
    assert harness.usage_rows[0]["trace_id"] == TRACE_ID


@pytest.mark.asyncio
async def test_with_tracing_on_the_recorded_span_is_the_provider_call_s_parent(harness):
    tracing = TracingContext(backend=NoopBackend())
    spans = []
    real_start = tracing.start_span
    tracing.start_span = lambda **fields: spans.append(real_start(**fields)) or spans[-1]
    harness.set_state(tracing_ctx=tracing)
    harness.open_mode()
    adapter = harness.sonnet()
    r = await harness.chat(headers={"traceparent": TRACEPARENT})
    span = spans[0]
    assert (span.trace_id, span.parent_id) == (TRACE_ID, CALLER_SPAN)
    assert r.headers["x-span-id"] == span.span_id
    assert upstream_trace(adapter)[1:3] == (TRACE_ID, span.span_id)


@pytest.mark.asyncio
async def test_an_invalid_traceparent_starts_a_new_trace_and_its_tracestate_is_dropped(harness):
    harness.open_mode()
    adapter = harness.sonnet()
    r = await harness.chat(headers={"traceparent": "00-abc123-def456-01", "tracestate": "vendor=opaque"})
    trace_id = r.headers["x-trace-id"]
    assert HEX32.fullmatch(trace_id)
    assert upstream_trace(adapter)[1] == trace_id
    assert "tracestate" not in adapter.headers[-1]


@pytest.mark.asyncio
async def test_the_caller_s_flags_and_tracestate_go_upstream_with_its_trace(harness):
    harness.open_mode()
    adapter = harness.sonnet()
    await harness.chat(headers={"traceparent": f"00-{TRACE_ID}-{CALLER_SPAN}-00", "tracestate": "vendor=opaque"})
    assert upstream_trace(adapter)[3] == "00"  # the caller chose not to sample: the gateway does not override it
    assert adapter.headers[-1]["tracestate"] == "vendor=opaque"


@pytest.mark.asyncio
async def test_a_request_refused_before_any_route_still_names_its_trace(harness):
    harness.keys_mode()
    harness.sonnet()
    refused = await harness.chat(headers={"traceparent": TRACEPARENT})  # no key
    assert refused.status_code == 401
    assert refused.headers["x-trace-id"] == TRACE_ID


@pytest.mark.asyncio
async def test_every_response_names_a_trace_with_tracing_off(harness):
    harness.open_mode()
    harness.sonnet()
    first, second = await harness.request("GET", "/v1/models"), await harness.request("GET", "/v1/models")
    assert HEX32.fullmatch(first.headers["x-trace-id"]) and HEX16.fullmatch(first.headers["x-span-id"])
    assert first.headers["x-trace-id"] != second.headers["x-trace-id"]  # a new trace per request


@pytest.mark.asyncio
@pytest.mark.parametrize("tracing_on, flags", [(True, "01"), (False, "00")])
async def test_a_trace_the_gateway_starts_is_marked_recorded_only_when_it_records_it(harness, tracing_on, flags):
    if tracing_on:
        harness.set_state(tracing_ctx=TracingContext(backend=NoopBackend()))
    harness.open_mode()
    adapter = harness.sonnet()
    await harness.chat()
    assert upstream_trace(adapter)[3] == flags


@pytest.mark.asyncio
async def test_a_streamed_reply_names_the_caller_s_trace(harness):
    harness.open_mode()
    adapter = harness.sonnet()
    r = await harness.chat(stream=True, headers={"traceparent": TRACEPARENT})
    assert r.headers["x-trace-id"] == TRACE_ID
    assert upstream_trace(adapter)[1] == TRACE_ID
    assert harness.usage_rows[0]["trace_id"] == TRACE_ID


@pytest.mark.asyncio
@pytest.mark.parametrize("tracing_on", [True, False])
async def test_the_health_check_says_whether_tracing_is_on(harness, tracing_on):
    # It used to read app.state.tracing, which nothing sets, and so always said "disabled".
    harness.sonnet()
    harness.set_state(tracing_ctx=TracingContext(backend=NoopBackend()) if tracing_on else None)
    body = (await harness.request("GET", "/v1/health")).json()
    assert body["tracing"] == ("enabled" if tracing_on else "disabled")
