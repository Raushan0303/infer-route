"""A good answer is served even when something in it, or beside it, could not be written or counted (SK3-2, SK3-4).

Providers send JSON, and JSON can hold what no reply can carry: half of a
letter ("\\ud83d"), NaN, a count past the usage row's column. Each cost the
caller an answer that was paid for: a 500 with X-InferRoute-Billed: yes, or a
stream that ended in "The gateway failed while streaming the reply".
"""
import json

import httpx
import httpx2
import pytest

from app.adapters.anthropic import AnthropicAdapter
from app.adapters.openai import OpenAIAdapter
from app.adapters.stream_events import StreamEnd, StreamStart
from app.adapters.token_counts import MAX_COUNT, token_count, total_count
from app.core.foreign_text import writable_text
from app.gateway.models import InferRouteResponse, InferRouteUsage
from tests.adapters.anthropic_fake import FakeAnthropic, message, sse_body, sse_events, text, thinking, tool_use
from tests.adapters.test_openai_stream import _chunk, _req, _sse
from tests.gateway.app_harness import FakeAdapter, Limits, reply
from tests.gateway.conftest import harness  # noqa: F401 - the fixture

FIRST, SECOND = "\ud83d", "\ude00"  # the halves of one letter
INT32_MAX = 2**31 - 1
CLAUDE = "claude-sonnet-5-5"
USAGE = {"prompt_tokens": 9000, "completion_tokens": 12}


@pytest.mark.parametrize("sent, written", [
    ("plain", "plain"), ("é\U0001F600", "é\U0001F600"), (FIRST + SECOND, "\U0001F600"), (FIRST, "\ufffd"),
    (f"a{SECOND}{FIRST}b", "a\ufffd\ufffdb"), (f"{FIRST}{FIRST}{SECOND}", "\ufffd\U0001F600"), ("", ""),
])
def test_a_text_is_made_whole(sent, written):
    assert writable_text(sent) == written


# -- OpenAI and what speaks its API -------------------------------------------------


def openai_answer(pieces: list[str], *, stream: bool, usage: dict | None = None, call: bool = False,
                  **top) -> httpx.Response:
    """One reply whose text (or whose tool call's arguments) came in `pieces`."""
    if stream:
        deltas = [{"tool_calls": [{"index": 0, "function": {"arguments": p}}]} if call else {"content": p}
                  for p in pieces]
        if call:
            deltas.insert(0, {"tool_calls": [{"index": 0, "id": "c", "function": {"name": "f", "arguments": ""}}]})
        return _sse(*(_chunk(delta, **top) for delta in deltas), _chunk({}, "stop", **top),
                    _chunk(usage=usage or USAGE, **top))
    said = {"content": None, "tool_calls": [{"id": "c", "function": {"name": "f", "arguments": "".join(pieces)}}]} \
        if call else {"content": "".join(pieces)}
    body = {"id": "i", "model": "gpt-4o", "usage": usage or USAGE, **top,
            "choices": [{"message": said, "finish_reason": "stop"}]}
    return httpx.Response(200, content=json.dumps(body).encode(), headers={"content-type": "application/json"})


async def served(harness, answer: httpx.Response, *, stream: bool) -> httpx.Response:  # noqa: F811
    """The gateway's reply, once it is known to be one: served, priced once, and asked of no second provider."""
    second = FakeAdapter(reply("SECOND", model="gpt-4o", provider="backup"))
    first = OpenAIAdapter("https://api.openai.com/v1", "k", openai_fields=True,
                          transport=httpx.MockTransport(lambda request: answer))
    harness.providers(openai=("gpt-4o", ("gpt-4o*",), first), backup=("gpt-4o", ("gpt-4o*",), second))
    r = await harness.chat(model="gpt-4o", stream=stream)
    assert r.status_code == 200 and '"error"' not in r.text, r.text[-300:]
    assert second.requests == [] and len(harness.usage_rows) == 1
    return r


def deltas(r: httpx.Response) -> list[dict]:
    chunks = [json.loads(line[6:]) for line in r.text.splitlines() if line.startswith("data: {")]
    return [choice["delta"] for chunk in chunks for choice in chunk["choices"]]


PIECES = {
    "a letter cut in two": (["hi " + FIRST, SECOND + " there"], "hi \U0001F600 there"),
    "a half alone": (["hi " + FIRST, " there"], "hi \ufffd there"),
    "a half at the end": (["hi", FIRST], "hi\ufffd"),
    "nothing but halves": ([FIRST, SECOND], "\U0001F600"),
    "a letter in three": (["a", FIRST, "", SECOND, "b"], "a\U0001F600b"),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("name", PIECES)
@pytest.mark.parametrize("call", [False, True])
async def test_a_text_with_half_a_letter_is_served(harness, name, call):  # noqa: F811
    pieces, whole = PIECES[name]
    plain = (await served(harness, openai_answer(pieces, stream=False, call=call), stream=False)).json()
    said = plain["choices"][0]["message"]
    assert (said["tool_calls"][0]["function"]["arguments"] if call else said["content"]) == whole
    harness.usage_rows.clear()
    streamed = deltas(await served(harness, openai_answer(pieces, stream=True, call=call), stream=True))
    if call:
        assert "".join(d["tool_calls"][0]["function"]["arguments"] for d in streamed if "tool_calls" in d) == whole
    else:
        assert "".join(d.get("content") or "" for d in streamed) == whole


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("field", ["id", "model", "system_fingerprint", "service_tier"])
async def test_so_is_one_with_half_a_letter_in_another_field(harness, field, stream):  # noqa: F811
    r = await served(harness, openai_answer(["hi"], stream=stream, **{field: "x" + FIRST}), stream=stream)
    assert "\\ud83d" not in r.text
    assert "hi" in r.text


DETAILS = [
    (b'{"reasoning_tokens": 7, "audio_tokens": 0}', {"reasoning_tokens": 7, "audio_tokens": 0}),
    (b'{"reasoning_tokens": NaN, "audio_tokens": 3}', {"audio_tokens": 3}),
    (b'{"reasoning_tokens": 1e999}', None),
    (b'{"x\\ud800": 1}', {"x\ufffd": 1}),
    (b'{"text": "\\ud800", "list": [1], "yes": true, "less": -1}', None),
    (b'{"a":' * 500 + b"1" + b"}" * 500, None),  # a reply can be 254 deep; Python 3.11 reads less than 1,000
    (b"[1]", None),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("details, passed_on", DETAILS, ids=range(len(DETAILS)))
async def test_details_that_are_no_counts_are_left_out_of_a_good_answer(harness, details, passed_on):  # noqa: F811
    whole = openai_answer(["hi"], stream=False).content
    odd = whole.replace(b'"completion_tokens": 12', b'"completion_tokens": 12, "completion_tokens_details": ' + details)
    r = await served(harness, httpx.Response(200, content=odd), stream=False)
    assert r.json()["usage"].get("completion_tokens_details") == passed_on


# -- Claude -------------------------------------------------------------------------


def claude(*blocks: dict, cut: str | None = None, usage: dict | None = None, **fields) -> AnthropicAdapter:
    """Claude's reply; `cut` is a letter whose two halves come in two deltas."""
    events = sse_events(message(*blocks, usage=usage, **fields))
    if cut is not None:
        at = next(i for i, e in enumerate(events) if e["type"] == "content_block_delta"
                  and cut in e["delta"].get("text", ""))
        before, after = events[at]["delta"]["text"].split(cut)
        halves = [{**events[at], "delta": {"type": "text_delta", "text": part}}
                  for part in (before + FIRST, SECOND + after)]
        events[at:at + 1] = halves
    answer = httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=sse_body(events))
    return AnthropicAdapter("https://api.anthropic.com", "k", http_client=FakeAnthropic(answer).http_client())


async def read(adapter: AnthropicAdapter) -> tuple[InferRouteResponse, list]:
    """The plain reply, and the events of the same reply streamed."""
    plain = await adapter.complete(_req(model=CLAUDE, stream=False))
    return plain, [event async for event in adapter.stream(_req(model=CLAUDE))]


@pytest.mark.asyncio
async def test_claudes_letter_cut_in_two_is_one_letter():
    adapter = claude(text("hi \U0001F600 there"), thinking("then"), text("more"), cut="\U0001F600")
    plain, events = await read(adapter)
    assert plain.content == "hi \U0001F600 theremore"
    # The place of the thinking counts the letters the client has, not the halves they came in.
    assert [d.text_offset for d in plain.reasoning_details or ()] == [len("hi \U0001F600 there")]
    assert isinstance(events[-1], StreamEnd) and events[-1].reply.content == plain.content


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_a_client_of_claude_gets_the_letter_whole(harness, stream):  # noqa: F811
    harness.providers(anthropic=(CLAUDE, ("claude-*",), claude(text("hi \U0001F600 there"), cut="\U0001F600")))
    r = await harness.chat(stream=stream)
    said = "".join(d.get("content") or "" for d in deltas(r)) if stream \
        else r.json()["choices"][0]["message"]["content"]
    assert (r.status_code, said) == (200, "hi \U0001F600 there")


ODD_USAGE = [
    {"input_tokens": "many", "output_tokens": 30}, {"input_tokens": -5, "output_tokens": 30},
    {"input_tokens": 10**12, "output_tokens": 30},
    {"input_tokens": 10**9, "output_tokens": 30, "cache_read_input_tokens": 10**9,
     "cache_creation_input_tokens": 10**9},
]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("usage", ODD_USAGE, ids=["text", "negative", "huge", "a sum too large"])
async def test_claudes_answer_beside_a_usage_nobody_can_read_is_served_and_charged(harness, usage, stream):  # noqa: F811
    harness.providers(anthropic=(CLAUDE, ("claude-*",), claude(text("ANSWER"), usage=usage)))
    harness.keys_mode()
    harness.budgets()
    key = await harness.issue("acme", limits=Limits(monthly_usd=0.05))
    answers = [await harness.chat(key, max_tokens=2000, stream=stream) for _ in range(2)]
    # Each call may cost over half the cap: the second fits only if the first was charged nothing.
    assert [r.status_code for r in answers] == [200, 402], answers[1].text
    assert "ANSWER" in answers[0].text and '"error"' not in answers[0].text
    [row] = harness.usage_rows
    assert row["cost_status"] == ("estimated" if stream else "unknown")
    assert 0 <= row["input_tokens"] + row["output_tokens"] <= INT32_MAX


@pytest.mark.asyncio
async def test_a_discarded_stream_beside_such_a_usage_is_not_booked_as_nothing(harness):  # noqa: F811
    adapter = claude(text("half an answer"), usage=ODD_USAGE[0], stop_reason="schema_enforcement_failed")
    harness.providers(anthropic=(CLAUDE, ("claude-*",), adapter))
    r = await harness.chat(stream=True)
    assert "schema_enforcement_failed" in r.text
    [row] = harness.usage_rows
    assert row["cost_status"] == "estimated" and min(row["input_tokens"], row["output_tokens"]) > 0


@pytest.mark.asyncio
async def test_a_stream_starts_without_a_usage_that_cannot_be_read():
    _, events = await read(claude(tool_use("t", "f", {"a": 1}), usage=ODD_USAGE[0], stop_reason="tool_use"))
    assert isinstance(events[0], StreamStart) and events[0].usage is None
    assert events[-1].usage_reported is False


# -- counts -------------------------------------------------------------------------


def test_whatever_is_taken_fits_the_usage_rows_columns():
    assert MAX_COUNT * 2 <= INT32_MAX  # total_tokens is the input and the output
    assert total_count(MAX_COUNT - 1, 1) == MAX_COUNT
    with pytest.raises(ValueError):
        total_count(MAX_COUNT, 1)


def test_a_count_left_out_is_none_at_all_and_a_whole_float_is_a_count():
    assert [token_count(value) for value in (None, 0, 12.0)] == [0, 0, 12]


def test_every_text_of_a_reply_is_whole_wherever_it_sits():
    half = "x" + FIRST
    made = InferRouteResponse(
        id=half, content=half, model=half, provider="p", usage=InferRouteUsage(input_tokens=1, output_tokens=1),
        tool_calls=[{"id": half, "function": {"name": half, "arguments": half}}],
        reasoning_details=[{"type": "reasoning.text", "text": half}], stop_reason=half, refusal=half)
    assert FIRST not in repr(made) and "\\ud83d" not in repr(made)
    assert json.dumps(made.model_dump(mode="json"), ensure_ascii=False).encode().count("x\ufffd".encode()) == 9


@pytest.mark.asyncio
async def test_claudes_thinking_adds_nothing_to_an_estimated_bill(harness):  # noqa: F811
    # Its text is not sent as part of the answer, so an estimate counts the answer alone: 4 bytes, 2 tokens.
    harness.providers(anthropic=(CLAUDE, ("claude-*",), claude(thinking("a long thought"), text("done"), usage=ODD_USAGE[0])))
    r = await harness.chat(stream=True)
    assert "a long thought" in r.text and "done" in r.text
    [row] = harness.usage_rows
    assert (row["cost_status"], row["output_tokens"]) == ("estimated", 2)
