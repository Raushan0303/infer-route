"""Claude's thinking through the real app: out as reasoning_details, back unchanged, stored nowhere (G1).

The provider end is the real AnthropicAdapter on the official SDK, over
tests/adapters/anthropic_fake.py. A client here is plain JSON: what it read
from one reply is what it sends with the next request.
"""
import hashlib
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


def _claude(harness, *replies, api_key: str = "sk-ant-test") -> FakeAnthropic:
    fake = FakeAnthropic(*replies)
    adapter = AnthropicAdapter(base_url="https://api.anthropic.test/v1", api_key=api_key,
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


# ----------------------------------------------------------------------
# The note that says what a piece of thinking was written after
# ----------------------------------------------------------------------

SYSTEM = {"role": "system", "content": "It is 10:00."}
LATER = {"role": "system", "content": "It is 10:01."}
NEXT = {"role": "user", "content": "and order 8?"}
# What became of a turn's thinking on the next call: the signatures Claude got, and what the caller was told.
KEPT, LEFT_OUT = ([SIGNATURE], []), ([], ["messages.reasoning_details"])


def _answered() -> dict:
    return message({"type": "thinking", "thinking": "", "signature": SIGNATURE}, text("Yes."))


async def _asked(harness, key=None, **fields) -> dict:
    """The assistant message that answers the question, as the client keeps it."""
    r = await harness.chat(key, messages=[SYSTEM, QUESTION], **fields)
    assert r.status_code == 200, r.text
    return r.json()["choices"][0]["message"]


async def _sent_back(harness, fake: FakeAnthropic, turn: dict, *, system: dict = SYSTEM, key=None) -> tuple:
    r = await harness.chat(key, messages=[system, QUESTION, turn, NEXT])
    assert r.status_code == 200, r.text
    turns = fake.last_body["messages"]
    assert [t["role"] for t in turns] == ["user", "assistant", "user"]
    said = turns[1]["content"]
    assert [b["text"] for b in said if b["type"] != "thinking"] == ["Yes."]
    return [b["signature"] for b in said if b["type"] == "thinking"], r.json()["x_routing"]["dropped_params"]


@pytest.mark.asyncio
async def test_a_conversation_goes_on_with_its_thinking_after_the_provider_key_was_changed(harness):
    _claude(harness, _answered())
    turn = await _asked(harness)
    fake = _claude(harness, _answered(), api_key="sk-ant-the-next-one")
    assert await _sent_back(harness, fake, turn) == KEPT
    # The old key's note says nothing under the new one, so an edit is not seen: the one thing that is lost.
    assert await _sent_back(harness, fake, turn, system=LATER) == KEPT
    turn = await _asked(harness)  # what is written under the new key is covered again
    assert await _sent_back(harness, fake, turn) == KEPT
    assert await _sent_back(harness, fake, turn, system=LATER) == LEFT_OUT


@pytest.mark.asyncio
async def test_two_tenants_that_say_the_same_get_notes_that_have_nothing_in_common(harness):
    fake = _claude(harness, _answered())
    harness.keys_mode()
    ours, theirs = await harness.issue("ours"), await harness.issue("theirs")
    turns = [await _asked(harness, ours), await _asked(harness, ours), await _asked(harness, theirs),
             await _asked(harness, theirs, user="ours")]  # `user` is the caller's to choose, and does not choose the key
    note, same, foreign, named = (turn["reasoning_details"][0]["question_digest"] for turn in turns)
    assert note == same and foreign == named
    assert len(note.split(".")) == 3 and not set(note.split(".")) & set(foreign.split("."))
    # Nor can a tenant ask the gateway whether a guess at another's prompt is right: it hears the same either way.
    assert await _sent_back(harness, fake, turns[0], key=theirs) == KEPT
    assert await _sent_back(harness, fake, turns[0], key=theirs, system=LATER) == KEPT
    assert await _sent_back(harness, fake, turns[0], key=ours, system=LATER) == LEFT_OUT


@pytest.mark.asyncio
async def test_a_forged_note_is_no_error_and_decides_about_its_own_thinking_alone(harness):
    fake = _claude(harness, _answered())
    turn = await _asked(harness)
    honest = turn["reasoning_details"][0]["question_digest"]
    key, conversation, thought = honest.split(".")
    wrong = f"{key}.{'0' * 32}.{thought}"
    for forged in ("", ".", "..", "...", "x", "\u00e9.\U0001f600.\u2028", honest + ".", honest[:-1], "9" * 100_000,
                   wrong, f"{key}.{conversation}.{'0' * 16}", f"{key}.", honest.upper()):
        turn["reasoning_details"][0]["question_digest"] = forged
        assert await _sent_back(harness, fake, turn) in (KEPT, LEFT_OUT), forged
    # The next turn's thinking is judged by its own note, whatever came of the one before.
    turn["reasoning_details"][0]["question_digest"] = wrong
    fake.replies = [message({"type": "thinking", "thinking": "", "signature": "second"}, text("No."))]
    history = [SYSTEM, QUESTION, turn, NEXT]
    second = (await harness.chat(messages=history)).json()["choices"][0]["message"]
    assert (await harness.chat(messages=[*history, second, QUESTION])).status_code == 200
    answers = [t["content"] for t in fake.last_body["messages"] if t["role"] == "assistant"]
    assert [[b.get("signature") for b in blocks] for blocks in answers] == [[None], ["second", None]]


@pytest.mark.asyncio
async def test_thinking_the_release_before_handed_out_goes_back_as_it_did(harness):
    fake = _claude(harness, _answered())
    turn = await _asked(harness)
    # What that release put there: the start of the SHA-256 of the question alone.
    old = hashlib.sha256(json.dumps({"content": QUESTION["content"]}, separators=(",", ":")).encode()).hexdigest()[:32]
    turn["reasoning_details"][0]["question_digest"] = old
    assert await _sent_back(harness, fake, turn) == KEPT
    assert await _sent_back(harness, fake, turn, system=LATER) == KEPT  # it covers the question alone
    turn["reasoning_details"][0]["question_digest"] = "0" * 32  # another question, or other RAG context on it
    assert await _sent_back(harness, fake, turn) == LEFT_OUT


# ----------------------------------------------------------------------
# Efforts
# ----------------------------------------------------------------------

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
