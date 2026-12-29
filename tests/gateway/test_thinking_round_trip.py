"""Claude's thinking through the real app: out as reasoning_details, back unchanged, stored nowhere (G1).

The provider end is the real AnthropicAdapter on the official SDK, over
tests/adapters/anthropic_fake.py. A client here is plain JSON: what it read
from one reply is what it sends with the next request.
"""
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.adapters.anthropic import AnthropicAdapter
from app.budget.estimate import input_token_bound
from app.cache.exact_cache import canonical_json
from app.gateway.models import InferRouteRequest, InferRouteResponse, InferRouteUsage, ReasoningDetail
from tests.adapters.anthropic_fake import FakeAnthropic, message, text, tool_use

QUESTION = {"role": "user", "content": "Is order 7 refundable?"}
THOUGHT = 'Check "order 7" — then the policy.\n'
SIGNATURE = "EqQBCkYIBRgCKkCx+/9Zr3w=="
TOOLS = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]
TURN_1 = [{"type": "thinking", "thinking": THOUGHT, "signature": SIGNATURE},
          {"type": "text", "text": "Looking it up."},
          tool_use("toolu_1", "lookup", {"id": 7})]


def _claude(harness, *replies) -> FakeAnthropic:
    fake = FakeAnthropic(*replies)
    adapter = AnthropicAdapter(base_url="https://api.anthropic.test/v1", api_key="sk-ant-test",
                               http_client=fake.http_client())
    harness.providers(anthropic=("claude-sonnet-5-5", ("claude-*",), adapter))
    harness.open_mode()
    return fake


def _streamed_message(response) -> dict:
    """The assistant message a client assembles from the chunks: content, tool calls and reasoning_details."""
    assembled: dict = {"role": "assistant", "content": "", "tool_calls": []}
    for line in response.text.splitlines():
        if not line.startswith("data: {"):
            continue
        for choice in json.loads(line[6:]).get("choices", []):
            delta = choice["delta"]
            assembled["content"] += delta.get("content") or ""
            assembled.setdefault("reasoning_details", []).extend(delta.get("reasoning_details", []))
            for piece in delta.get("tool_calls", []):
                if "id" in piece:
                    assembled["tool_calls"].append({"id": piece["id"], "type": "function",
                                                    "function": {"name": piece["function"]["name"], "arguments": ""}})
                assembled["tool_calls"][piece["index"]]["function"]["arguments"] += piece["function"]["arguments"]
    return assembled


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_a_tool_loop_sends_claude_its_own_thinking_back_unchanged(harness, stream):
    fake = _claude(harness, message(*TURN_1, stop_reason="tool_use"), message(text("Yes, within 30 days.")))
    first = await harness.chat(messages=[QUESTION], tools=TOOLS, stream=stream)
    assert first.status_code == 200
    turn = _streamed_message(first) if stream else first.json()["choices"][0]["message"]
    assert turn["reasoning_details"][0]["signature"] == SIGNATURE

    result = {"role": "tool", "tool_call_id": "toolu_1", "content": "delivered on 2 Dec"}
    second = await harness.chat(messages=[QUESTION, turn, result], tools=TOOLS)

    assert second.status_code == 200
    replayed = fake.last_body["messages"][1]["content"]
    assert [json.dumps(b, sort_keys=True) for b in replayed] == [json.dumps(b, sort_keys=True) for b in TURN_1]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_an_agent_with_the_time_in_its_system_prompt_gets_an_answer_and_is_told_its_thinking_was_left_out(
        harness, stream):
    # Claude ties thinking to everything before it and refuses the whole request once that changed: turn 2 was a
    # 400 the client could neither read nor fix, for its SDK sends reasoning_details back by itself.
    fake = _claude(harness, message(*TURN_1, stop_reason="tool_use"), message(text("Yes, within 30 days.")))

    def asked(clock: str, *turns: dict) -> list[dict]:
        return [{"role": "system", "content": f"It is {clock}."}, QUESTION, *turns]

    first = await harness.chat(messages=asked("10:00"), tools=TOOLS)
    turn = first.json()["choices"][0]["message"]
    result = {"role": "tool", "tool_call_id": "toolu_1", "content": "delivered on 2 Dec"}
    said = []
    for clock in ("10:00", "10:01"):
        r = await harness.chat(messages=asked(clock, turn, result), tools=TOOLS, stream=stream,
                               **({"stream_options": {"include_usage": True}} if stream else {}))
        assert r.status_code == 200, r.text
        last = json.loads([x for x in r.text.splitlines() if x.startswith("data: {")][-1][6:]) if stream else r.json()
        said.append(([block["type"] for block in fake.last_body["messages"][1]["content"]],
                     last["x_routing"]["dropped_params"]))
    assert said == [(["thinking", "text", "tool_use"], []), (["text", "tool_use"], ["messages.reasoning_details"])]


@pytest.mark.asyncio
async def test_reasoning_effort_none_on_a_model_that_always_thinks_says_what_was_sent(harness):
    fake = _claude(harness, message(text("4"), model="claude-opus-5-5"))
    r = await harness.chat(model="claude-opus-5-5", reasoning_effort="none")
    assert r.status_code == 200
    assert fake.last_body["output_config"] == {"effort": "low"} and "thinking" not in fake.last_body
    assert r.json()["x_routing"]["adjusted_params"] == {"reasoning_effort": "low"}


@pytest.mark.asyncio
async def test_reasoning_effort_none_turns_sonnet_thinking_off(harness):
    fake = _claude(harness, message(text("4")))
    r = await harness.chat(reasoning_effort="none")
    assert r.status_code == 200 and fake.last_body["thinking"] == {"type": "between_tools"}
    assert "adjusted_params" not in r.json()["x_routing"]


# ----------------------------------------------------------------------
# Caches and budgets
# ----------------------------------------------------------------------

def _thinking_reply() -> InferRouteResponse:
    return InferRouteResponse(
        content="ok", model="claude-sonnet-5-5", provider="anthropic",
        usage=InferRouteUsage(input_tokens=10, output_tokens=5),
        reasoning_details=[ReasoningDetail(type="reasoning.text", text="t", signature=SIGNATURE,
                                           format="anthropic-claude-v1", text_offset=0, tool_call_offset=0)])


@pytest.mark.asyncio
@pytest.mark.parametrize("source,kept", [("semantic", False), ("exact", True), ("upstream", True)])
async def test_a_semantic_hit_never_hands_out_another_conversations_thinking(harness, source, kept):
    harness.sonnet()
    harness.open_mode()
    pipeline = MagicMock()
    pipeline.process = AsyncMock(return_value=(_thinking_reply(), source))
    harness.set_state(cache_pipeline=pipeline)
    r = await harness.chat()
    assert r.status_code == 200
    assert ("reasoning_details" in r.json()["choices"][0]["message"]) is kept


def _turns(*assistant_fields) -> InferRouteRequest:
    return InferRouteRequest.model_validate({"model": "claude-sonnet-5-5", "messages": [
        QUESTION, {"role": "assistant", "content": "Looking.", **dict(assistant_fields)},
        {"role": "user", "content": "and?"}]})


def test_cache_keys_stay_as_they_were_and_reasoning_is_part_of_them():
    plain = _turns()
    assert "reasoning_details" not in canonical_json(plain)  # every key from before this field still matches
    detail = {"type": "reasoning.text", "text": "t", "signature": SIGNATURE, "format": "anthropic-claude-v1"}
    assert canonical_json(_turns(("reasoning_details", [detail]))) != canonical_json(plain)


def test_thinking_sent_back_counts_toward_the_budget_bound():
    detail = {"type": "reasoning.text", "text": "x" * 4_000, "signature": "s" * 4_000,
              "format": "anthropic-claude-v1"}
    bare = input_token_bound(_turns(), bytes_per_token=4.0, tokens_per_image=0)
    carried = input_token_bound(_turns(("reasoning_details", [detail])), bytes_per_token=4.0, tokens_per_image=0)
    # 8,000 bytes at 4 a token, and the few that wrap them in JSON.
    assert 2_000 <= carried - bare <= 2_050


@pytest.mark.asyncio
async def test_reasoning_details_on_a_user_message_is_a_400_naming_it(harness):
    adapter = harness.sonnet()
    harness.open_mode()
    detail = {"type": "reasoning.text", "text": "t", "signature": SIGNATURE, "format": "anthropic-claude-v1"}
    r = await harness.chat(messages=[{**QUESTION, "reasoning_details": [detail]}])
    assert r.status_code == 400 and not adapter.requests
    error = r.json()["error"]
    assert (error["code"], error["param"]) == ("unsupported_value", "messages[0].reasoning_details")
