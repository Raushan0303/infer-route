"""Text that is only blank space never goes to Claude as a text block (WIRE-W1).

The Messages API refuses one, whatever the role. A blank line before a tool
call is common in what models write, so a tool loop that sent it back was a
400 on Claude and an answer on every other provider.
"""
import pytest

from tests.adapters.anthropic_fake import FakeAnthropic, message, text, tool_use
from tests.adapters.test_anthropic_adapter import _adapter, _msgs
from tests.adapters.test_anthropic_thinking import SIGNATURE, THOUGHT, _round_trip, _thinking

BLANK = ["\n", "  ", "\n\n\t", "\u00a0"]
HI = {"role": "user", "content": "hi"}
MORE = {"role": "user", "content": "go on"}
CALL = {"id": "c", "type": "function", "function": {"name": "clock", "arguments": "{}"}}
RESULT = {"role": "tool", "tool_call_id": "c", "content": "noon"}
USE = {"type": "tool_use", "id": "c", "name": "clock", "input": {}}


def _sent(*messages: dict, **fields) -> dict:
    params, _ = _adapter(FakeAnthropic()).build_params(_msgs(*messages, **fields))
    return params


def _blank_blocks(params: dict) -> list[dict]:
    turns = [turn["content"] for turn in params["messages"]] + [params.get("system") or []]
    return [block for turn in turns if isinstance(turn, list) for block in turn
            if block["type"] == "text" and not block["text"].strip()]


@pytest.mark.parametrize("blank", BLANK)
def test_blank_text_before_a_tool_call_is_left_out(blank):
    params = _sent(HI, {"role": "assistant", "content": blank, "tool_calls": [CALL]}, RESULT)
    assert params["messages"][1] == {"role": "assistant", "content": [USE]}


@pytest.mark.parametrize("blank", BLANK)
def test_an_assistant_turn_of_blank_text_alone_is_left_out_as_an_empty_one_is(blank):
    params = _sent(HI, {"role": "assistant", "content": blank}, MORE)
    assert params["messages"] == _sent(HI, {"role": "assistant", "content": ""}, MORE)["messages"]
    assert [turn["role"] for turn in params["messages"]] == ["user", "user"]


def test_an_assistant_turn_of_thinking_and_blank_text_is_left_out():
    turn = {"role": "assistant", "content": "\n", "reasoning_details": [
        {"type": "reasoning.text", "text": THOUGHT, "signature": SIGNATURE, "format": "anthropic-claude-v1"}]}
    assert [sent["role"] for sent in _sent(HI, turn, MORE)["messages"]] == ["user", "user"]


@pytest.mark.parametrize("blank", BLANK)
def test_a_system_prompt_of_blank_text_alone_is_no_system_prompt(blank):
    assert "system" not in _sent({"role": "system", "content": blank}, HI)
    params = _sent({"role": "system", "content": "Be brief."}, {"role": "developer", "content": blank}, HI)
    assert [block["text"] for block in params["system"]] == ["Be brief."]


def test_blank_text_after_a_breakpoint_in_the_system_prompt_is_left_out():
    parts = [{"type": "text", "text": "Rules.", "cache_control": {"type": "ephemeral"}}, {"type": "text", "text": "\n"}]
    params = _sent({"role": "system", "content": parts}, HI)
    assert [block["text"] for block in params["system"]] == ["Rules."]


@pytest.mark.parametrize("model", ["claude-sonnet-5-5", "claude-haiku-4-5"])
@pytest.mark.parametrize("blank", BLANK)
def test_a_later_system_message_of_blank_text_is_left_out(blank, model):
    params = _sent(HI, {"role": "system", "content": blank}, model=model)
    assert params["messages"] == [HI]


@pytest.mark.parametrize("blank", BLANK)
def test_a_blank_tool_result_is_an_empty_one(blank):
    params = _sent(HI, {"role": "assistant", "content": None, "tool_calls": [CALL]}, {**RESULT, "content": blank})
    assert params["messages"][2]["content"] == [{"type": "tool_result", "tool_use_id": "c"}]


@pytest.mark.asyncio
async def test_the_blocks_around_blank_text_keep_their_places():
    """The offsets count the text as the client has it, blank space included."""
    first, second = _thinking(THOUGHT, SIGNATURE), _thinking("more", "EqQsig2==")
    call = tool_use("toolu_1", "lookup", {"id": 7})
    sent = await _round_trip(text("\n\n"), first, text("Looking."), second, text(" \n"), call)
    assert sent == [first, text("Looking."), second, call]


def test_text_with_something_in_it_keeps_its_blank_space():
    params = _sent({"role": "system", "content": "\nBe brief.\n"}, HI,
                   {"role": "assistant", "content": "\n\nLooking.\n", "tool_calls": [CALL]}, RESULT)
    assert params["system"][0]["text"] == "\nBe brief.\n"
    assert params["messages"][1]["content"] == [text("\n\nLooking.\n"), USE]


@pytest.mark.asyncio
async def test_a_whole_conversation_with_blank_text_everywhere_sends_none():
    fake = FakeAnthropic(message(text("done")))
    await _adapter(fake).complete(_msgs(
        {"role": "system", "content": " "}, HI, {"role": "assistant", "content": "\n", "tool_calls": [CALL]}, RESULT,
        {"role": "system", "content": "\n"}, {"role": "assistant", "content": "\t"}, MORE))
    assert _blank_blocks(fake.last_body) == []
