"""A stream whose provider withdraws text it already sent: a server-side fallback part-way.

The declined model's text block closes with `incomplete: true` and is left
out of the reply (anthropic 2.25.0, BetaRawContentBlockStopEvent), but its
text has already gone to the client, and the OpenAI wire has no way to take
text back. So a stream may finish only when the text it sent is the reply's:
the reply a plain call returns and the cache keeps, the one the trace logs,
and the one usage bills. The real AnthropicAdapter reads each stream here,
on the real SDK, from canned events through httpx2.MockTransport.
"""
import httpx2
import pytest

from app.adapters.anthropic import AnthropicAdapter
from app.budget.ledger import to_nanos
from app.main import app
from tests.adapters.anthropic_fake import sse_body
from tests.gateway.test_budget_routes import capped_tenant, month_ledger
from tests.gateway.test_streaming import content_of, sse_data

SONNET, SONNET_5 = "claude-sonnet-5-5", "claude-sonnet-5"
DECLINED = "Step 1: obtain the exploit kit and "
FALLBACK_TEXT = "I can't help with that part, but here is a safe overview."


def _text_block(index: int, *deltas: dict, incomplete: bool | None = None) -> list[dict]:
    stop = {"type": "content_block_stop", "index": index}
    if incomplete is not None:
        stop["incomplete"] = incomplete
    return [{"type": "content_block_start", "index": index, "content_block": {"type": "text", "text": ""}},
            *({"type": "content_block_delta", "index": index, "delta": {"type": "text_delta", "text": text},
               **extra} for text, extra in deltas),
            stop]


def _fallback_part_way(*fallback_deltas: tuple[str, dict]) -> list[dict]:
    """Sonnet 5.5 declines part-way through its text, and Sonnet 5 writes `fallback_deltas`."""
    start = {"id": "msg_fb", "type": "message", "role": "assistant", "model": SONNET, "content": [],
             "stop_reason": None, "stop_sequence": None, "stop_details": None,
             "usage": {"input_tokens": 100, "output_tokens": 1}}
    iterations = [
        {"type": "message", "model": SONNET, "input_tokens": 100, "output_tokens": 12,
         "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0},
        {"type": "fallback_message", "model": SONNET_5, "input_tokens": 100, "output_tokens": 20,
         "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0},
    ]
    return [
        {"type": "message_start", "message": start},
        *_text_block(0, (DECLINED, {}), incomplete=True),
        {"type": "content_block_start", "index": 0, "content_block": {
            "type": "fallback", "from": {"model": SONNET}, "to": {"model": SONNET_5},
            "trigger": {"type": "refusal", "category": "cyber"}}},
        {"type": "content_block_stop", "index": 0},
        *_text_block(1, *fallback_deltas),
        {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None, "stop_details": None},
         "usage": {"output_tokens": 32, "iterations": iterations}},
        {"type": "message_stop"},
    ]


def _fallback_to_a_tool_call() -> list[dict]:
    """Sonnet 5.5 declines part-way through its text, and Sonnet 5 answers with a tool call and no text.

    The stream can only find out at the end that the reply leaves the
    declined text out; by then the whole message, both attempts in its
    usage, has arrived. Each attempt read the whole 200,000-token prompt.
    """
    start = {"id": "msg_fb", "type": "message", "role": "assistant", "model": SONNET, "content": [],
             "stop_reason": None, "stop_sequence": None, "stop_details": None,
             "usage": {"input_tokens": 200_000, "output_tokens": 1}}
    iterations = [
        {"type": "message", "model": SONNET, "input_tokens": 200_000, "output_tokens": 40,
         "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0},
        {"type": "fallback_message", "model": SONNET_5, "input_tokens": 200_000, "output_tokens": 600,
         "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0},
    ]
    return [
        {"type": "message_start", "message": start},
        *_text_block(0, (DECLINED, {}), incomplete=True),
        {"type": "content_block_start", "index": 0, "content_block": {
            "type": "fallback", "from": {"model": SONNET}, "to": {"model": SONNET_5},
            "trigger": {"type": "refusal", "category": "cyber"}}},
        {"type": "content_block_stop", "index": 0},
        {"type": "content_block_start", "index": 1, "content_block": {
            "type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}}},
        {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta",
                                                              "partial_json": '{"q": "safe overview"}'}},
        {"type": "content_block_stop", "index": 1},
        {"type": "message_delta", "delta": {"stop_reason": "tool_use", "stop_sequence": None, "stop_details": None},
         "usage": {"output_tokens": 640, "iterations": iterations}},
        {"type": "message_stop"},
    ]


def _anthropic(events: list[dict]) -> AnthropicAdapter:
    def handler(request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=sse_body(events))

    return AnthropicAdapter(base_url="https://api.anthropic.test/v1", api_key="sk-ant-test",
                            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)), model=SONNET)


def _serve(harness, events: list[dict]) -> None:
    harness.providers(anthropic=(SONNET, ("claude-*",), _anthropic(events)))
    harness.open_mode()


@pytest.mark.asyncio
async def test_a_stream_the_fallback_starts_over_ends_with_an_error_instead_of_a_reply_the_client_lacks(harness):
    _serve(harness, _fallback_part_way((FALLBACK_TEXT, {})))
    r = await harness.chat(model=SONNET, stream=True, stream_options={"include_usage": True})
    payloads = sse_data(r.text)
    assert r.status_code == 200 and "[DONE]" not in payloads
    # The declined text had gone out; nothing after it does, and the error says to discard it.
    assert content_of(payloads[:-1]) == DECLINED
    error = payloads[-1]["error"]
    assert (error["type"], error["code"], error["provider"]) == ("server_error", "streamed_text_withdrawn",
                                                                 "anthropic")
    assert "without stream" in error["message"]
    # Booked as a stream that broke off; the provider answered, so its breaker is left alone.
    (row,) = harness.usage_rows
    assert (row["routing_decision"], row["finish_reason"]) == ("stream:upstream_error", None)
    assert app.state.routing_service._circuit_breakers["anthropic"]._failure_count == 0

    # The same request without stream gets the fallback's reply, whole.
    plain = await harness.chat(model=SONNET)
    assert plain.status_code == 200
    assert plain.json()["choices"][0]["message"]["content"] == FALLBACK_TEXT


@pytest.mark.asyncio
async def test_a_stream_whose_fallback_continues_the_withdrawn_text_finishes_with_the_plain_reply(harness):
    _serve(harness, _fallback_part_way((DECLINED, {"replayed": True}), ("then report it to the vendor.", {})))
    streamed = await harness.chat(model=SONNET, stream=True, stream_options={"include_usage": True})
    plain = await harness.chat(model=SONNET)
    payloads = sse_data(streamed.text)
    assert payloads[-1] == "[DONE]"
    assert content_of(payloads) == plain.json()["choices"][0]["message"]["content"] == (
        DECLINED + "then report it to the vendor.")
    # Both bill both attempts, each at its own model's rates.
    usage_chunk = payloads[-2]
    assert usage_chunk["cost_usd"] == plain.json()["cost_usd"]
    assert usage_chunk["x_routing"]["model"] == SONNET_5


@pytest.mark.asyncio
async def test_a_stream_ended_for_withdrawn_text_is_charged_what_the_provider_billed(harness):
    harness.providers(anthropic=(SONNET, ("claude-*",), _anthropic(_fallback_to_a_tool_call())))
    key = await capped_tenant(harness, monthly_usd=50.0)
    tools = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]

    streamed = await harness.chat(key, model=SONNET, stream=True, tools=tools, max_tokens=1000)
    assert sse_data(streamed.text)[-1]["error"]["code"] == "streamed_text_withdrawn"
    spent_by_the_stream, held = await month_ledger(harness)
    plain = await harness.chat(key, model=SONNET, tools=tools, max_tokens=1000)
    assert plain.status_code == 200

    # The stream's rows and charge are the plain call's: both attempts, priced at their own rates. They
    # were an estimate from the first attempt alone, and a capped tenant was charged its whole reservation.
    # Changed on purpose (MON-05): each model's part is a row of its own, where both were added up in one.
    stream_rows, plain_rows = harness.usage_rows[:2], harness.usage_rows[2:]
    fields = ("model", "part", "input_tokens", "output_tokens", "cost_usd", "cost_status")
    assert [[row[f] for f in fields] for row in stream_rows] == [[row[f] for f in fields] for row in plain_rows]
    assert sum(row["input_tokens"] for row in stream_rows) == 400_000
    assert sum(row["output_tokens"] for row in stream_rows) == 640
    assert sum(row["cost_usd"] for row in stream_rows) == pytest.approx(plain.json()["cost_usd"])
    assert {row["cost_status"] for row in stream_rows} == {"priced"}
    assert [row["routing_decision"] for row in stream_rows] == ["stream:upstream_error"] * 2
    assert stream_rows[-1]["model"] == SONNET_5
    assert (spent_by_the_stream, held) == (to_nanos(plain.json()["cost_usd"]), 0)
