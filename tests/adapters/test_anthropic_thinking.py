"""Claude's thinking, carried by the client as reasoning_details, and reasoning_effort "none" (G1).

Claude's preserved-thinking check (claude-api reference, shared/model-migration.md,
"thinking blocks are tied to the model and the conversation") needs every
thinking block passed back unmodified and in its original place in the
assistant turn. The gateway stores nothing: it returns the blocks in OpenRouter's
reasoning_details shape, with where each sat among the text and the tool
calls, and rebuilds the turn from them when the client sends them back.

Everything runs through the real SDK against tests/adapters/anthropic_fake.py.
"""
import json
import re

import pytest
from pydantic import ValidationError

from app.adapters.anthropic import AnthropicAdapter
from app.adapters.openai import build_payload
from app.adapters.stream_events import ReasoningDelta, StreamEnd, ToolCallDelta
from app.gateway.models import InferRouteMessage, InferRouteRequest
from app.gateway.openai_format import assistant_message, routing_block
from app.routing.pricing import CallCost
from tests.adapters.anthropic_fake import FakeAnthropic, fallback, message, text, tool_use

API_KEY = "sk-ant-test-key"
QUESTION = {"role": "user", "content": "Is order 7 refundable?"}

# Opaque values as Claude returns them: quotes, newlines, non-ASCII text, base64.
THOUGHT = 'The user asks about "order 7".\nCheck the policy first — then the order.'
SIGNATURE = "EqQBCkYIBRgCKkCx+/9Zr3w=="
REDACTED = "EmwKAhgBEgy3va3pzix/LafPsn4aDFIT2Xlxh0L5L8rLVyIwxtE3rAFBa8cr3qpP=="


def _thinking(value: str, signature: str) -> dict:
    return {"type": "thinking", "thinking": value, "signature": signature}


def _redacted(data: str) -> dict:
    return {"type": "redacted_thinking", "data": data}


def _adapter(fake: FakeAnthropic) -> AnthropicAdapter:
    return AnthropicAdapter(base_url="https://api.anthropic.test/v1", api_key=API_KEY,
                            http_client=fake.http_client())


def _request(*messages: dict, model: str = "claude-sonnet-5-5", **fields) -> InferRouteRequest:
    return InferRouteRequest.model_validate({"model": model, "messages": list(messages), **fields})


def _as_the_client_sends_it_back(reply) -> dict:
    """The assistant message of the chat.completion body, after a trip through JSON, as a client replays it."""
    return json.loads(json.dumps(assistant_message(reply)))


async def _round_trip(*content: dict, stop_reason: str = "tool_use", model: str = "claude-sonnet-5-5") -> list[dict]:
    """The assistant turn Claude gets back on the next request, after `content` went to the client and back."""
    fake = FakeAnthropic(message(*content, stop_reason=stop_reason, model=model), message(text("done")))
    adapter = _adapter(fake)
    reply = await adapter.complete(_request(QUESTION, model=model))
    turn = _as_the_client_sends_it_back(reply)
    results = [{"role": "tool", "tool_call_id": call["id"], "content": "ok"} for call in turn.get("tool_calls", [])]
    follow_up = results or [{"role": "user", "content": "thanks"}]
    await adapter.complete(_request(QUESTION, turn, *follow_up, model=model))
    return fake.last_body["messages"][1]["content"]


def _encoded(blocks: list[dict]) -> list[str]:
    return [json.dumps(block, sort_keys=True, ensure_ascii=False) for block in blocks]


# ----------------------------------------------------------------------
# The round trip
# ----------------------------------------------------------------------

@pytest.mark.asyncio
async def test_a_thinking_block_goes_back_to_claude_byte_for_byte():
    original = [_thinking(THOUGHT, SIGNATURE), text("Let me look it up."), tool_use("toolu_1", "lookup", {"id": 7})]
    assert _encoded(await _round_trip(*original)) == _encoded(original)


@pytest.mark.asyncio
async def test_interleaved_and_redacted_blocks_keep_their_places():
    # Claude 5.5 models return the notes between tool calls as thinking blocks of their own.
    original = [
        _thinking(THOUGHT, SIGNATURE),
        text("Checking the order."),
        tool_use("toolu_1", "lookup", {"id": 7}),
        _redacted(REDACTED),
        _thinking("", "EqQBCkYIBRgCKkDempty=="),  # display "omitted": empty text, the signature carries it
        tool_use("toolu_2", "policy", {"topic": "refunds"}),
    ]
    assert _encoded(await _round_trip(*original)) == _encoded(original)


@pytest.mark.asyncio
async def test_text_after_thinking_comes_back_in_two_blocks_around_it():
    original = [_thinking(THOUGHT, SIGNATURE), text("First, "), _thinking("more", "EqQsig2=="), text("then.")]
    assert _encoded(await _round_trip(*original, stop_reason="end_turn")) == _encoded(original)


@pytest.mark.asyncio
async def test_a_fallback_turn_comes_back_as_the_api_asks():
    # shared/model-migration.md, "Echoing fallback turns back": leave out the
    # thinking and tool_use blocks before the final fallback block, keep the
    # fallback block where it appeared, and echo everything after it.
    content = [
        text("Part one. "),
        _thinking("declined model's thought", "EqQdeclined=="),
        tool_use("toolu_declined", "run", {"cmd": "x"}),
        fallback("claude-opus-5-5", "claude-opus-5"),
        _thinking(THOUGHT, SIGNATURE),
        text("Part two."),
        tool_use("toolu_kept", "run", {"cmd": "y"}),
    ]
    sent_back = await _round_trip(*content, model="claude-opus-5-5")
    boundary = {"type": "fallback", "from": {"model": "claude-opus-5-5"}, "to": {"model": "claude-opus-5"}}
    assert _encoded(sent_back) == _encoded([content[0], boundary, *content[4:]])


# ----------------------------------------------------------------------
# The question the thinking answered (RAG context changes between turns)
# ----------------------------------------------------------------------
#
# The rest of what thinking is tied to: test_thinking_after_an_edit.py.
# Claude binds a thinking block to the conversation before it. The gateway
# puts RAG context on the last question only, and what it retrieves can
# change between turns, so a question can go out differently from how it
# went when the thinking was written: that block would be refused with a 400.

def _asked(question: str, context: str | None = None) -> dict:
    content = f"Context:\n{context}\n\nQuestion: {question}" if context else question
    return {"role": "user", "content": content}


async def _answered(adapter: AnthropicAdapter, *messages: dict) -> dict:
    """The assistant message the client gets for `messages`, after a trip through JSON."""
    return _as_the_client_sends_it_back(await adapter.complete(_request(*messages)))


def _result(turn: dict) -> dict:
    return {"role": "tool", "tool_call_id": turn["tool_calls"][0]["id"], "content": "delivered"}


def _sent_types(adapter: AnthropicAdapter, *messages: dict) -> list[list[str]]:
    """The block types of each assistant turn Claude gets for `messages`."""
    params, _ = adapter.build_params(_request(*messages))
    return [[block["type"] for block in m["content"]] for m in params["messages"] if m["role"] == "assistant"]


@pytest.mark.asyncio
async def test_thinking_goes_back_only_while_its_question_is_sent_as_it_was():
    fake = FakeAnthropic(message(_thinking(THOUGHT, SIGNATURE), tool_use("toolu_1", "lookup", {"id": 7}),
                                 stop_reason="tool_use"))
    adapter = _adapter(fake)
    turn = await _answered(adapter, _asked("Is order 7 refundable?", "Refunds take 5 days."))

    same = _asked("Is order 7 refundable?", "Refunds take 5 days.")
    changed = _asked("Is order 7 refundable?", "Order 7 is final sale.\n\nRefunds take 5 days.")
    assert _sent_types(adapter, same, turn, _result(turn)) == [["thinking", "tool_use"]]
    assert _sent_types(adapter, changed, turn, _result(turn)) == [["tool_use"]]


@pytest.mark.asyncio
async def test_a_new_question_keeps_the_thinking_of_an_earlier_one_that_went_out_bare():
    # No context was ever added: the history is append-only, and Claude's
    # reasoning (and the prompt cache) is kept.
    fake = FakeAnthropic(message(_thinking(THOUGHT, SIGNATURE), text("5 days.")))
    adapter = _adapter(fake)
    turn = await _answered(adapter, _asked("refund time?"))
    assert _sent_types(adapter, _asked("refund time?"), turn, _asked("and for order 8?")) == [["thinking", "text"]]


@pytest.mark.asyncio
async def test_an_earlier_question_that_now_goes_bare_loses_the_thinking_written_with_its_context():
    fake = FakeAnthropic(message(_thinking(THOUGHT, SIGNATURE), text("5 days.")))
    adapter = _adapter(fake)
    turn = await _answered(adapter, _asked("refund time?", "Refunds take 5 days."))
    next_question = _asked("and for order 8?", "Order 8 is final sale.")
    assert _sent_types(adapter, _asked("refund time?"), turn, next_question) == [["text"]]


@pytest.mark.asyncio
async def test_thinking_left_out_once_stays_out_and_the_thinking_written_since_goes_back():
    # Turn 2 retrieved other documents: turn 1's thinking was left out, and
    # Claude wrote turn 2's without it. Turn 3 must send that same history.
    fake = FakeAnthropic(
        message(_thinking("first", "EqQfirst=="), tool_use("toolu_1", "lookup", {"id": 7}), stop_reason="tool_use"),
        message(_thinking("second", "EqQsecond=="), tool_use("toolu_2", "policy", {"id": 7}), stop_reason="tool_use"))
    adapter = _adapter(fake)
    before, after = _asked("order 7?", "Refunds take 5 days."), _asked("order 7?", "Order 7 is final sale.")
    first = await _answered(adapter, before)
    second = await _answered(adapter, after, first, _result(first))
    assert [b["type"] for b in fake.last_body["messages"][1]["content"]] == ["tool_use"]

    assert _sent_types(adapter, after, first, _result(first), second, _result(second)) == [
        ["tool_use"], ["thinking", "tool_use"]]


@pytest.mark.asyncio
async def test_a_fallback_block_stays_in_place_when_the_thinking_around_it_is_left_out():
    fake = FakeAnthropic(message(fallback("claude-opus-5-5", "claude-opus-5"), _thinking(THOUGHT, SIGNATURE),
                                 tool_use("toolu_1", "run", {"cmd": "y"}), stop_reason="tool_use",
                                 model="claude-opus-5-5"))
    adapter = _adapter(fake)
    turn = await _answered(adapter, _asked("run it", "Docs v1."))
    assert _sent_types(adapter, _asked("run it", "Docs v2."), turn, _result(turn)) == [["fallback", "tool_use"]]


def test_reasoning_the_gateway_did_not_stamp_goes_back_as_it_came():
    turn = {"role": "assistant", "content": "Hi.", "reasoning_details": [
        {"type": "reasoning.text", "text": THOUGHT, "signature": SIGNATURE, "format": "anthropic-claude-v1"}]}
    adapter = _adapter(FakeAnthropic())
    assert _sent_types(adapter, _asked("q", "ctx"), turn, _asked("?")) == [["thinking", "text"]]


@pytest.mark.asyncio
async def test_a_reply_with_reasoning_reaches_the_client_as_reasoning_details():
    fake = FakeAnthropic(message(_thinking(THOUGHT, SIGNATURE), text("Yes."), _redacted(REDACTED)))
    reply = await _adapter(fake).complete(_request(QUESTION))
    sent_back = _as_the_client_sends_it_back(reply)["reasoning_details"]
    notes = [detail.pop("question_digest") for detail in sent_back]
    assert all(re.fullmatch(r"[0-9a-f]{8}\.[0-9a-f]{32}\.[0-9a-f]{16}", note) for note in notes)
    assert notes[0] != notes[1]  # the second was written after the text, and after the first
    assert sent_back == [
        {"type": "reasoning.text", "text": THOUGHT, "signature": SIGNATURE, "format": "anthropic-claude-v1",
         "index": 0, "text_offset": 0, "tool_call_offset": 0},
        {"type": "reasoning.encrypted", "data": REDACTED, "format": "anthropic-claude-v1",
         "index": 1, "text_offset": 4, "tool_call_offset": 0},
    ]
    assert reply.content == "Yes."  # thinking never reaches content


@pytest.mark.asyncio
async def test_a_declined_reply_carries_no_reasoning():
    fake = FakeAnthropic(message(_thinking(THOUGHT, SIGNATURE), stop_reason="refusal",
                                 stop_details={"type": "refusal", "category": "cyber", "explanation": "no"}))
    reply = await _adapter(fake).complete(_request(QUESTION))
    assert reply.finish_reason == "content_filter" and reply.reasoning_details is None


@pytest.mark.asyncio
async def test_a_stream_sends_the_reasoning_before_the_tool_calls_and_ends_with_the_same_reply():
    fake = FakeAnthropic(message(_thinking(THOUGHT, SIGNATURE), tool_use("toolu_1", "lookup", {"id": 7}),
                                 stop_reason="tool_use"))
    events = [event async for event in _adapter(fake).stream(_request(QUESTION))]
    kinds = [type(event) for event in events]
    assert kinds.index(ReasoningDelta) < kinds.index(ToolCallDelta)
    reasoning = next(event for event in events if isinstance(event, ReasoningDelta))
    assert reasoning.details == events[-1].reply.reasoning_details and isinstance(events[-1], StreamEnd)
    assert reasoning.details[0].signature == SIGNATURE
    plain = await _adapter(FakeAnthropic(message(_thinking(THOUGHT, SIGNATURE), tool_use("toolu_1", "lookup", {"id": 7}),
                                                 stop_reason="tool_use"))).complete(_request(QUESTION))
    assert reasoning.details == plain.reasoning_details and reasoning.details[0].question_digest


def test_reasoning_from_another_provider_is_not_sent_to_claude():
    turn = {"role": "assistant", "content": "Hi.", "reasoning_details": [
        {"type": "reasoning.summary", "summary": "thought about it", "format": "openai-responses-v1"},
        {"type": "reasoning.text", "text": "no signature", "format": "anthropic-claude-v1"}]}
    params, _ = _adapter(FakeAnthropic()).build_params(_request(QUESTION, turn, {"role": "user", "content": "?"}))
    assert params["messages"][1]["content"] == [{"type": "text", "text": "Hi."}]


def test_other_providers_never_get_reasoning_details():
    turn = {"role": "assistant", "content": "Hi.", "reasoning_details": [
        {"type": "reasoning.text", "text": THOUGHT, "signature": SIGNATURE, "format": "anthropic-claude-v1"}]}
    payload = build_payload(_request(QUESTION, turn, {"role": "user", "content": "?"}), "gpt-4o-mini")
    assert "reasoning_details" not in payload["messages"][1]


def test_only_an_assistant_message_carries_reasoning_details():
    with pytest.raises(ValidationError, match="only assistant messages may carry reasoning_details"):
        InferRouteMessage.model_validate({"role": "user", "content": "hi", "reasoning_details": [
            {"type": "reasoning.text", "text": "x", "signature": "y"}]})


# ----------------------------------------------------------------------
# reasoning_effort "none" and "minimal"
# ----------------------------------------------------------------------

@pytest.mark.parametrize("effort", ["none", "minimal"])
@pytest.mark.parametrize("model,thinking,sent_effort", [
    ("claude-sonnet-5-5", {"type": "between_tools"}, None),  # its "thinking off"; disabled is a 400 there
    ("claude-haiku-5-5", {"type": "disabled"}, None),
    ("claude-opus-5", {"type": "disabled"}, None),
    ("claude-sonnet-5", {"type": "disabled"}, None),
    ("claude-opus-5-5", None, "low"),  # thinking cannot be turned off: the lowest effort instead
    ("claude-fable-5-2", None, "low"),
    ("claude-haiku-4-5", None, None),  # thinks only when asked to
])
def test_reasoning_effort_none_turns_thinking_off_where_the_model_can(effort, model, thinking, sent_effort):
    params, _ = _adapter(FakeAnthropic()).build_params(_request(QUESTION, model=model, reasoning_effort=effort))
    assert params.get("thinking") == thinking
    assert params.get("output_config", {}).get("effort") == sent_effort


@pytest.mark.asyncio
async def test_the_reply_says_when_a_lower_effort_stood_in_for_none():
    fake = FakeAnthropic(message(text("4"), model="claude-opus-5-5"))
    request = _request(QUESTION, model="claude-opus-5-5", reasoning_effort="none")
    reply = await _adapter(fake).complete(request)
    assert reply.adjusted_params == {"reasoning_effort": "low"}
    routing = routing_block(request, reply, cost=CallCost(usd=0.0, status="priced"), cache_status="miss",
                            strategy="s", latency_ms=1.0, complexity=None, tier=None, ab_variant=None)
    assert routing["adjusted_params"] == {"reasoning_effort": "low"}


@pytest.mark.asyncio
async def test_an_effort_claude_takes_is_sent_as_asked_and_reported_as_unchanged():
    fake = FakeAnthropic(message(text("4")))
    reply = await _adapter(fake).complete(_request(QUESTION, reasoning_effort="high"))
    assert fake.last_body["output_config"] == {"effort": "high"} and "thinking" not in fake.last_body
    assert reply.adjusted_params == {}
