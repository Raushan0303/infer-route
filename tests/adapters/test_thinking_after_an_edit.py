"""Claude's thinking goes back only while everything before it is sent as it was (WIRE-N1).

Claude ties each thinking block to the system prompt, the tools and the
messages before it, and to the thinking block before it. Its newest models
refuse the whole request when any of that has changed (claude-api reference,
shared/model-migration.md, "thinking blocks are preserved only in the
conversation that produced them"). The OpenAI SDK sends the thinking back by
itself, so an agent with the time in its system prompt got a 400 on turn 2.

`Claude` below keeps that check as the reference's own differ describes it
(preserved-thinking-migration/prefix_diff.py): cache breakpoints, the order
of the tools and of a schema's keys, and an image's signed address do not count.
"""
import hashlib
import json
import random

import pytest

from app.adapters.anthropic import AnthropicAdapter, question_digest
from app.gateway.models import InferRouteMessage, InferRouteRequest, ReasoningDetail
from app.gateway.openai_format import assistant_message
from tests.adapters.anthropic_fake import FakeAnthropic, message, text, tool_use

CHECKED = ("claude-opus-5-6", "claude-sonnet-5-6", "claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5",
           "claude-fable-5-2", "claude-fable-5-1")
UNCHECKED = ("claude-opus-5", "claude-sonnet-5", "claude-opus-4-8")
LEFT_OUT = "messages.reasoning_details"
SYSTEM = {"role": "system", "content": "You help."}
ASK = {"role": "user", "content": "Is order 7 refundable?"}


def _tool(name: str, description: str = "d", *, turned: bool = False) -> dict:
    properties = {"a": {"type": "string"}, "b": {"type": "integer"}}
    if turned:  # the same schema, its keys the other way round
        properties = dict(reversed(properties.items()))
    return {"type": "function", "function": {"name": name, "description": description,
                                             "parameters": {"type": "object", "properties": properties}}}


def _blocks(content) -> list[dict]:
    return [{"type": "text", "text": content}] if isinstance(content, str) else content


def _compared(block: dict) -> dict:
    kept = {key: value for key, value in block.items() if key != "cache_control"}
    if kept.get("type") == "image" and kept["source"]["type"] == "url":
        kept["source"] = kept["source"]["url"].split("?")[0]
    return kept


class Claude:
    """What each thinking block was written after, and which blocks of a request no longer come after that."""

    def __init__(self) -> None:
        self._made: dict[str, tuple[str | None, str | None]] = {}  # signature -> the conversation, the thinking before

    @staticmethod
    def _state(params: dict, before: list) -> str:
        head = [[_compared(b) for b in _blocks(params.get("system") or [])],
                {tool["name"]: _compared(tool) for tool in params.get("tools") or []}]
        return hashlib.sha256(json.dumps([head, before], sort_keys=True).encode()).hexdigest()

    def read(self, params: dict) -> tuple[list, str | None, list[str], list[str]]:
        """The conversation, its last thinking, and the signatures of all thinking and of that which does not fit."""
        before: list = []
        last, sent, refused = None, [], []
        for turn in params["messages"]:
            for block in _blocks(turn["content"]):
                if block["type"] != "thinking":
                    before.append([turn["role"], _compared(block)])
                    continue
                signature = block["signature"]
                made_after, made_with = self._made[signature]
                if made_after is not None and (made_after != self._state(params, before)
                                               or (last is not None and made_with != last)):
                    refused.append(signature)
                sent.append(signature)
                last = signature
        return before, last, sent, refused

    def write(self, params: dict, shape: str) -> list[dict]:
        """A reply's blocks: T for thinking, t for text, u for a tool call."""
        before, last, _, _ = self.read(params)
        written = []
        for kind in shape:
            name = f"{len(self._made)}-{len(written)}"
            if kind == "T":
                record = self._state(params, before) if params["model"] in CHECKED else None
                self._made["s" + name] = (record, last)
                last = "s" + name
                written.append({"type": "thinking", "thinking": "", "signature": last})
                continue
            written.append(text(f"say {name}. ") if kind == "t" else tool_use("c" + name, "ls", {"n": 1.5}))
            before.append(["assistant", _compared(written[-1])])
        return written


def _adapter(fake: FakeAnthropic | None = None, *, api_key: str = "sk-ant-test-key", **options) -> AnthropicAdapter:
    return AnthropicAdapter(base_url="https://api.anthropic.test/v1", api_key=api_key,
                            http_client=(fake or FakeAnthropic()).http_client(), **options)


def _request(messages: list[dict], model: str = "claude-opus-5-6", **fields) -> InferRouteRequest:
    fields = {"tools": [_tool("ls")], "user": "u_1", **fields}
    return InferRouteRequest.model_validate({"model": model, "messages": messages, **fields})


async def _turn(adapter: AnthropicAdapter, fake: FakeAnthropic, request: InferRouteRequest, *content: dict) -> dict:
    """The assistant message the client gets for `request`, after a trip through JSON."""
    fake.replies = [message(*content, model=request.model, stop_reason="end_turn")]
    return json.loads(json.dumps(assistant_message(await adapter.complete(request))))


def _thought(signature: str) -> dict:
    return {"type": "thinking", "thinking": "", "signature": signature}


def _thinking_sent(params: dict) -> list[str]:
    return [block["signature"] for turn in params["messages"] for block in _blocks(turn["content"])
            if block["type"] == "thinking"]


async def _one_turn_later(model: str = "claude-opus-5-6", **options) -> tuple[AnthropicAdapter, list[dict]]:
    """An adapter, and a history of one answered question with its thinking, and the next question."""
    fake = FakeAnthropic()
    adapter = _adapter(fake, **options)
    history = [SYSTEM, ASK]
    answer = await _turn(adapter, fake, _request(history, model), _thought("s1"), text("Yes."))
    return adapter, [*history, answer, {"role": "user", "content": "and order 8?"}]


# ----------------------------------------------------------------------
# Whole conversations against a Claude that checks
# ----------------------------------------------------------------------

def _edited(rng: random.Random, history: list[dict], fields: dict) -> list[dict]:
    """`history` after one of the edits agents make, most of which Claude counts as one."""
    asks = [i for i, m in enumerate(history) if m["role"] == "user"]
    thoughts = [m for m in history if m.get("reasoning_details")]
    results = [m for m in history if m["role"] == "tool"]
    says = [m for m in history if m["role"] == "assistant" and m.get("content")]
    edit = rng.choice(["clock", "tool", "description", "window", "question", "result", "text", "thinking", "first"])
    if edit == "clock":
        history = [{"role": "system", "content": f"It is 10:0{rng.randrange(3)}."}, *history[1:]]
    elif edit == "tool":
        fields["tools"] = [_tool("ls"), _tool("cat"), _tool("rm")][:rng.randrange(1, 4)]
    elif edit == "description":
        fields["tools"] = [_tool("ls", rng.choice("xyz")), *fields["tools"][1:]]
    elif edit == "window":
        history = [history[0], *history[rng.choice(asks):]]
    elif edit == "question":
        history[asks[0]]["content"] = rng.choice(["one", "two"])
    elif edit == "result" and results:
        rng.choice(results)["content"] = "cleared"
    elif edit == "text" and says:
        rng.choice(says)["content"] += " edited"
    elif edit == "thinking" and thoughts:
        del rng.choice(thoughts)["reasoning_details"]
    elif edit == "first" and thoughts:
        del thoughts[0]["reasoning_details"]
    return history


async def _conversation(seed: int, *, edits: bool, models: tuple[str, ...]) -> tuple[int, int]:
    """One conversation of six turns: the thinking blocks the client carried, and those Claude was sent."""
    rng, claude, fake = random.Random(seed), Claude(), FakeAnthropic()
    adapter = _adapter(fake, cache_per_tenant=rng.random() < 0.5, prompt_caching=rng.random() < 0.8)
    history, fields = [SYSTEM, ASK], {"tools": [_tool("ls"), _tool("cat")]}
    carried = sent = 0
    for turn in range(6):
        model = rng.choice(models)
        request = _request(history, model, **fields, prompt_cache=rng.choice([None, "1h", "off"]),
                           reasoning_effort=rng.choice([None, "none", "high"]))
        params, dropped = adapter.build_params(request)
        _, _, blocks, refused = claude.read(params)
        assert not refused or model in UNCHECKED, (seed, turn)
        here = sum(len(m.get("reasoning_details") or ()) for m in history)
        assert (LEFT_OUT in dropped) is (len(blocks) < here)
        carried, sent = carried + here, sent + len(blocks)

        answer = await _turn(adapter, fake, request, *claude.write(params, rng.choice(
            ["Tt", "Tu", "TtTu", "TtuTu", "Ttu", "t", "TTu", "TuTu"])))
        history = [*history, answer, *({"role": "tool", "tool_call_id": call["id"], "content": "r"}
                                       for call in answer.get("tool_calls") or ())]
        if rng.random() < 0.3:
            history.append({"role": rng.choice(["system", "developer"]), "content": f"note {turn}"})
        if not answer.get("tool_calls") or rng.random() < 0.3:
            history.append({"role": "user", "content": f"next {turn}"})
        # Neither of these is an edit to Claude.
        fields["tools"] = [_tool(t["function"]["name"], t["function"]["description"], turned=rng.random() < 0.5)
                           for t in rng.sample(fields["tools"], len(fields["tools"]))]
        if edits and rng.random() < 0.5:
            history = _edited(rng, history, fields)
    return carried, sent


@pytest.mark.asyncio
@pytest.mark.parametrize("models", [CHECKED, UNCHECKED, CHECKED + UNCHECKED])
async def test_an_agent_that_only_appends_keeps_every_thinking_block(models):
    for seed in range(40):
        carried, sent = await _conversation(seed, edits=False, models=models)
        assert sent == carried > 0


@pytest.mark.asyncio
@pytest.mark.parametrize("models", [CHECKED, CHECKED + UNCHECKED])
async def test_claude_never_gets_thinking_it_would_refuse_however_the_history_was_edited(models):
    totals = [await _conversation(seed, edits=True, models=models) for seed in range(120)]
    carried, sent = (sum(column) for column in zip(*totals, strict=True))
    assert carried / 4 < sent < carried  # it was not made safe by sending none


# ----------------------------------------------------------------------
# What counts as an edit
# ----------------------------------------------------------------------

@pytest.mark.asyncio
async def test_thinking_is_left_out_after_a_change_and_the_reply_says_so():
    adapter, history = await _one_turn_later()
    params, dropped = adapter.build_params(_request(history))
    assert _thinking_sent(params) == ["s1"] and dropped == []

    params, dropped = adapter.build_params(_request([{**SYSTEM, "content": "It is 10:01."}, *history[1:]]))
    assert _thinking_sent(params) == [] and dropped == [LEFT_OUT]
    assert params["messages"][1]["content"] == [{"type": "text", "text": "Yes."}]


@pytest.mark.asyncio
@pytest.mark.parametrize("fields", [
    {"tools": None}, {"tools": [_tool("ls"), _tool("cat")]}, {"tools": [_tool("ls", "other")]}])
async def test_a_changed_tool_list_is_an_edit(fields):
    adapter, history = await _one_turn_later()
    assert _thinking_sent(adapter.build_params(_request(history, **fields))[0]) == []


@pytest.mark.asyncio
async def test_the_same_words_said_by_another_role_are_an_edit():
    fake = FakeAnthropic()
    adapter = _adapter(fake)
    asked = [ASK, {"role": "system", "content": "Be brief."}]
    answer = await _turn(adapter, fake, _request(asked), _thought("s1"), text("Yes."))
    for role, sent in (("system", ["s1"]), ("user", [])):
        params, _ = adapter.build_params(_request([ASK, {"role": role, "content": "Be brief."}, answer, ASK]))
        assert params["messages"][1]["role"] == role and _thinking_sent(params) == sent


@pytest.mark.asyncio
async def test_a_tool_call_still_waiting_for_its_result_goes_back_without_thinking_that_no_longer_fits():
    # The reference's own "drop_block" does the same: "including blocks in an assistant turn whose tool_use is
    # still waiting on its tool_result", and "the request proceeds".
    fake = FakeAnthropic()
    adapter = _adapter(fake)
    answer = await _turn(adapter, fake, _request([SYSTEM, ASK]), _thought("s1"), tool_use("c1", "ls", {}))
    result = {"role": "tool", "tool_call_id": "c1", "content": "r"}
    params, _ = adapter.build_params(_request([{**SYSTEM, "content": "later"}, ASK, answer, result]))
    assert [b["type"] for b in params["messages"][1]["content"]] == ["tool_use"]


@pytest.mark.asyncio
async def test_a_breakpoint_an_effort_and_another_model_are_no_edits():
    adapter, history = await _one_turn_later()
    marked = [SYSTEM, {**ASK, "content": [{"type": "text", "text": ASK["content"],
                                           "cache_control": {"type": "ephemeral"}}]}, *history[2:]]
    for request in (_request(marked), _request(history, prompt_cache="off"), _request(history, "claude-haiku-5-5"),
                    _request(history, reasoning_effort="low", max_tokens=9, tool_choice="none")):
        assert _thinking_sent(adapter.build_params(request)[0]) == ["s1"]


@pytest.mark.asyncio
async def test_an_image_whose_address_was_signed_again_is_the_same_image():
    def asked(url: str) -> dict:
        return {"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]}

    fake = FakeAnthropic()
    adapter = _adapter(fake)
    answer = await _turn(adapter, fake, _request([asked("https://x.test/cat.png?sig=1")]), _thought("s1"), text("Cat."))
    for url, sent in (("https://x.test/cat.png?sig=2", ["s1"]), ("https://x.test/dog.png?sig=1", [])):
        params, _ = adapter.build_params(_request([asked(url), answer, ASK]))
        assert _thinking_sent(params) == sent


@pytest.mark.asyncio
async def test_thinking_taken_from_the_middle_takes_the_thinking_after_it_along():
    fake = FakeAnthropic()
    adapter = _adapter(fake)
    history = [ASK]
    for turn in range(3):
        history.append(await _turn(adapter, fake, _request(history), _thought(f"s{turn}"), text("ok")))
        history.append({"role": "user", "content": "go on"})

    def without(*turns: int) -> list[str]:
        cut = [{k: v for k, v in m.items() if k != "reasoning_details"} if i // 2 in turns else m
               for i, m in enumerate(history)]
        return _thinking_sent(adapter.build_params(_request(cut))[0])

    assert without() == ["s0", "s1", "s2"]
    assert without(0) == ["s1", "s2"] and without(0, 1) == ["s2"]  # from the front: Claude takes that
    assert without(1) == ["s0"]  # s2 was written right after s1


@pytest.mark.asyncio
async def test_a_model_that_does_not_check_keeps_thinking_after_an_edit():
    adapter, history = await _one_turn_later()
    params, dropped = adapter.build_params(_request([{**SYSTEM, "content": "x"}, *history[1:]], "claude-opus-5"))
    assert _thinking_sent(params) == ["s1"] and dropped == []


@pytest.mark.asyncio
async def test_a_turn_that_is_left_out_whole_does_not_take_another_block_with_it():
    # Blocks are known by their id(): one of a turn that was dropped must not lend its id to a later block.
    alone = {"role": "assistant", "content": None, "reasoning_details": [
        {"type": "reasoning.text", "text": "", "signature": "s0", "format": "anthropic-claude-v1",
         "question_digest": "0" * 32}]}
    call = {"role": "assistant", "content": "Looking.", "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "ls", "arguments": "{}"}}]}
    result = {"role": "tool", "tool_call_id": "c1", "content": "r"}
    params, _ = _adapter().build_params(_request([ASK, *([alone, ASK, call, result] * 50)]))
    assert [len(t["content"]) for t in params["messages"] if t["role"] == "assistant"] == [2] * 50


# ----------------------------------------------------------------------
# The note itself: older ones, another key's, forged ones, and what it tells
# ----------------------------------------------------------------------

def _carried(note: str | None, signature: str = "s1") -> dict:
    return {"role": "assistant", "content": "Yes.", "reasoning_details": [
        ReasoningDetail(type="reasoning.text", text="", signature=signature, format="anthropic-claude-v1",
                        text_offset=0, tool_call_offset=0, question_digest=note).model_dump(exclude_none=True)]}


def _note(message: dict) -> str:
    return message["reasoning_details"][0]["question_digest"]


@pytest.mark.asyncio
async def test_thinking_an_earlier_release_handed_out_still_goes_back():
    asked = question_digest(InferRouteMessage.model_validate(ASK))
    for note, sent in ((None, ["s1"]), (asked, ["s1"]), ("0" * 32, [])):
        params, _ = _adapter().build_params(_request([SYSTEM, ASK, _carried(note), ASK]))
        assert _thinking_sent(params) == sent
    # Written after a release was taken back: that release had left out the thinking with a note of this one.
    adapter, history = await _one_turn_later()
    next_question = question_digest(InferRouteMessage.model_validate(history[-1]))
    params, _ = adapter.build_params(_request([*history, _carried(next_question, "s2"), ASK]))
    assert _thinking_sent(params) == ["s1"]


@pytest.mark.asyncio
async def test_after_a_new_api_key_an_agent_that_only_appends_keeps_its_thinking():
    _, history = await _one_turn_later()
    params, dropped = _adapter(api_key="sk-ant-another-key").build_params(_request(history))
    assert _thinking_sent(params) == ["s1"] and dropped == []


@pytest.mark.asyncio
async def test_a_forged_note_decides_only_about_its_own_thinking():
    adapter, history = await _one_turn_later()
    honest = _note(history[2])
    for note in ("", ".", "..", "x.y", "\ud7ff.\u00e9.0", honest + ".", honest[:9], honest.upper(), "9" * 5000 + ".",
                 honest.replace(honest[9:41], "0" * 32)):
        params, _ = adapter.build_params(_request([SYSTEM, ASK, _carried(note), ASK]))
        assert _thinking_sent(params) in ([], ["s1"])
        assert [b for b in params["messages"][1]["content"] if b["type"] != "thinking"] == [
            {"type": "text", "text": "Yes."}]
        assert [turn["role"] for turn in params["messages"]] == ["user", "assistant", "user"]


@pytest.mark.asyncio
async def test_a_note_tells_nothing_about_the_prompt():
    _, history = await _one_turn_later()
    note = _note(history[2])
    # No digest anyone can compute from a guess at the prompt is in it.
    params, _ = _adapter().build_params(_request([SYSTEM, ASK]))
    guesses = [ASK["content"], SYSTEM["content"], json.dumps(params["messages"]), json.dumps(params, sort_keys=True)]
    for guess in guesses:
        for name in ("md5", "sha1", "sha256", "blake2b"):
            digest = hashlib.new(name, guess.encode()).hexdigest()
            assert all(part not in digest for part in note.split("."))
    assert question_digest(InferRouteMessage.model_validate(ASK)) not in note

    # Another tenant that asks the gateway the same gets another note, so it cannot test a guess either.
    fake = FakeAnthropic()
    theirs = await _turn(_adapter(fake), fake, _request([SYSTEM, ASK], user="u_2"), _thought("s1"), text("Yes."))
    ours = await _turn(_adapter(fake), fake, _request([SYSTEM, ASK]), _thought("s1"), text("Yes."))
    assert _note(ours) == note
    assert not set(_note(theirs).split(".")) & set(note.split("."))


@pytest.mark.asyncio
async def test_a_paid_reply_whose_turn_cannot_be_sent_back_is_served_without_a_note():
    fake = FakeAnthropic()
    answer = await _turn(_adapter(fake), fake, _request([ASK]), _thought("s1"), tool_use("c1", "ls", {"n": float("inf")}))
    assert answer["tool_calls"][0]["id"] == "c1" and "question_digest" not in answer["reasoning_details"][0]
