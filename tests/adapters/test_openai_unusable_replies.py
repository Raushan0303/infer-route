"""An OpenAI-compatible provider's answers that hold nothing to use, and streams that are read wrong.

- A 200 with usage and no usable choice was run and billed: it is paid for
  once, and never sent to the next provider as if it had cost nothing.
- A 200 that is not JSON, or a stream whose first chunk is not, may be billed:
  it is charged as such and never sent on (MONEY-S1).
- An answer with a broken usage field is still the answer: its cost is unknown.
- An SSE line ends at \\n, \\r\\n or \\r only (WIRE-P4).
- Two streamed tool calls that share an index stay two calls (WIRE-P5).
"""
import json

import httpx
import pytest

from app.adapters.errors import ProviderError
from app.adapters.sse import sse_lines
from app.adapters.stream_events import StreamEnd, TextDelta, ToolCallDelta
from app.gateway.errors import from_routing_failure, from_stream_failure
from tests.adapters.test_openai_stream import Upstream, _adapter, _chunk, _req, _sse
from tests.gateway.app_harness import FakeAdapter, Limits, reply
from tests.gateway.test_budget_routes import month_ledger
from tests.gateway.conftest import harness  # noqa: F401 - the fixture

USAGE = {"prompt_tokens": 90_000, "completion_tokens": 3_000}


def _ok(**body) -> httpx.Response:
    return httpx.Response(200, json={"id": "c1", "model": "gpt-4o", **body})


async def _plain_error(response: httpx.Response) -> ProviderError:
    with pytest.raises(ProviderError) as failed:
        await _adapter(Upstream(response)).complete(_req(stream=False))
    return failed.value


# --- A 200 with nothing to use ----------------------------------------

UNUSABLE = [
    {}, {"choices": []}, {"choices": None}, {"choices": {}}, {"choices": ["text"]},
    {"choices": [{"message": "text"}]},
    {"choices": [{"index": 0, "finish_reason": "stop"}]},
    {"choices": [{"message": None, "finish_reason": None}]},
    {"choices": [{"message": {"role": "assistant", "content": None}, "finish_reason": None}]},
    {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": []}}]},
    {"choices": [{"message": {"content": {"no": "text"}}}]},
    {"choices": [{"message": {"tool_calls": [{"id": "a"}]}}]},
]


@pytest.mark.asyncio
@pytest.mark.parametrize("body", UNUSABLE)
async def test_a_200_with_usage_and_no_usable_choice_was_billed(body):
    error = await _plain_error(_ok(usage=USAGE, **body))
    assert (error.status, error.code, error.provider_answered, error.billable) == (502, "unusable_reply", True, True)
    assert (error.billed.usage.input_tokens, error.billed.usage.output_tokens) == (90_000, 3_000)
    assert (error.billed.model, error.billed.content) == ("gpt-4o", None)
    assert from_routing_failure(error).billed == "yes"


@pytest.mark.asyncio
@pytest.mark.parametrize("usage", [None, {}, {"prompt_tokens": 0, "completion_tokens": 0}, {"prompt_tokens": "?"}, 7,
                                   {"prompt_tokens": -9000, "completion_tokens": 300}])
async def test_a_200_with_no_choice_and_no_usage_is_an_ordinary_failure(usage):
    error = await _plain_error(_ok(choices=[], usage=usage))
    assert (error.status, error.billable) == (502, False)


@pytest.mark.asyncio
@pytest.mark.parametrize("message,finish_reason", [
    ({"content": "whole"}, None),  # some servers never send a finish reason; the body arrived whole
    ({"refusal": "no"}, None),
    ({"content": None}, "length"),  # it thought until its cap: an empty answer, and the caller's to see
    ({"content": ""}, "stop"),
])
async def test_an_answer_or_a_finish_reason_makes_a_reply(message, finish_reason):
    body = _ok(usage=USAGE, choices=[{"message": message, "finish_reason": finish_reason}])
    got = await _adapter(Upstream(body)).complete(_req(stream=False))
    assert (got.content, got.finish_reason, got.stop_reason) == (
        message.get("content"), finish_reason or "stop", finish_reason)


# --- A 200 nobody can read ---------------------------------------------

UNREADABLE = {"a page": b"<html>busy</html>", "cut short": b'{"choices": [{"message": {"content": "Hel', "nothing": b""}


@pytest.mark.asyncio
@pytest.mark.parametrize("body", UNREADABLE.values(), ids=UNREADABLE)
async def test_a_200_that_is_not_json_is_charged_and_not_sent_to_another_provider(harness, body):  # noqa: F811
    first, second = Upstream(httpx.Response(200, content=body)), FakeAdapter(reply(model="gpt-4o", provider="openai_eu"))
    harness.providers(openai=("gpt-4o", ("gpt-4o*",), _adapter(first)), openai_eu=("gpt-4o", ("gpt-4o*",), second))
    harness.keys_mode()
    harness.budgets()
    key = await harness.issue("acme", limits=Limits(monthly_usd=10))
    r = await harness.chat(key, model="gpt-4o")
    assert (r.status_code, r.json()["error"]["code"]) == (502, "upstream_disconnected_maybe_billed")
    assert (r.headers["x-inferroute-billed"], r.headers["x-should-retry"]) == ("maybe", "false")
    assert (len(first.requests), second.requests) == (1, [])
    [row] = harness.usage_rows
    assert (row["provider"], row["cost_status"]) == ("openai", "unknown")
    spent, held = await month_ledger(harness)
    assert spent > 0 and held == 0  # the bound that was held for the call, now charged


@pytest.mark.asyncio
@pytest.mark.parametrize("line", ["<html>", "[1]", '{"choices": [{"delta": 7}]}', "[" * 200_000])
async def test_a_stream_whose_first_chunk_nobody_can_read_may_be_billed(line):
    sse = httpx.Response(200, headers={"content-type": "text/event-stream"}, content=f"data: {line}\n\n".encode())
    with pytest.raises(ProviderError) as failed:
        [event async for event in _adapter(Upstream(sse)).stream(_req())]
    assert (failed.value.status, failed.value.unanswered, failed.value.model) == (502, True, "gpt-4o")
    assert from_routing_failure(failed.value).billed == "maybe"


@pytest.mark.asyncio
async def test_the_tier_a_discarded_reply_ran_at_decides_its_price():
    adapter = _adapter(Upstream(_ok(choices=[], usage=USAGE, service_tier="priority")), openai_fields=True)
    with pytest.raises(ProviderError) as failed:
        await adapter.complete(_req(stream=False))
    assert failed.value.billed.usage.service_tier == "priority"


@pytest.mark.asyncio
async def test_a_billed_reply_with_no_choice_is_booked_and_not_sent_to_another_provider(harness):  # noqa: F811
    second = FakeAdapter(reply(model="gpt-4o", provider="openai_eu"))
    harness.providers(openai=("gpt-4o", ("gpt-4o*",), _adapter(Upstream(_ok(choices=[], usage=USAGE)))),
                      openai_eu=("gpt-4o", ("gpt-4o*",), second))
    r = await harness.chat(model="gpt-4o")
    assert (r.status_code, r.json()["error"]["code"]) == (502, "unusable_reply")
    assert (r.headers["x-inferroute-billed"], r.headers["x-should-retry"]) == ("yes", "false")
    assert second.requests == []
    assert [(row["input_tokens"], row["output_tokens"], row["cost_status"]) for row in harness.usage_rows] == [
        (90_000, 3_000, "priced")]


# --- A good answer whose usage nobody can read (SK2-2) ----------------

UNREADABLE_USAGE = [
    None, {}, [1], "many", {"prompt_tokens": 0, "completion_tokens": 0},
    {"prompt_tokens": "9000", "completion_tokens": "12"},
    {"prompt_tokens": 9000.5, "completion_tokens": 12},
    {"prompt_tokens": -1, "completion_tokens": -1},
    {"prompt_tokens": 9000, "completion_tokens": -12},
    {"prompt_tokens": True, "completion_tokens": 12},
    {"prompt_tokens": 10**30, "completion_tokens": 12},  # more than the usage row can hold
    {"prompt_tokens": 9000, "completion_tokens": None},  # it wrote an answer, so it wrote tokens
    {"prompt_tokens": 9000, "completion_tokens": 12, "prompt_tokens_details": [1]},
    {"prompt_tokens": 9000, "completion_tokens": 12, "prompt_tokens_details": {"cached_tokens": -5}},
    {"prompt_tokens": 10**9, "completion_tokens": 12,  # each fits the row's column, and their sum does not
     "prompt_tokens_details": {"cached_tokens": 10**9, "cache_write_tokens": 10**9}},
]


def _answer(stream: bool, usage: object) -> httpx.Response:
    if stream:
        return _sse(_chunk({"content": "ANSWER"}), _chunk({}, "stop"), _chunk(usage=usage))
    return _ok(usage=usage, choices=[{"message": {"content": "ANSWER"}, "finish_reason": "stop"}])


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("usage", UNREADABLE_USAGE)
async def test_an_answer_with_unreadable_usage_is_served_and_never_paid_for_twice(harness, usage, stream):  # noqa: F811
    second = FakeAdapter(reply("SECOND", model="gpt-4o", provider="openai_eu"))
    harness.providers(openai=("gpt-4o", ("gpt-4o*",), _adapter(Upstream(_answer(stream, usage)))),
                      openai_eu=("gpt-4o", ("gpt-4o*",), second))
    r = await harness.chat(model="gpt-4o", stream=stream)
    assert r.status_code == 200 and "ANSWER" in r.text and '"error"' not in r.text
    assert second.requests == []
    [row] = harness.usage_rows
    # A stream has the text it relayed to estimate from; a plain call says it does not know, never $0.
    assert row["cost_status"] == ("estimated" if stream else "unknown")
    assert min(row["input_tokens"], row["output_tokens"]) >= 0
    if not stream:
        assert (r.json()["cost_usd"], r.headers["x-inferroute-cost-status"]) == (None, "unknown")


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("details", [{"cached_tokens": 5000}, {"cached_tokens": 1000, "cache_write_tokens": 1}])
async def test_openai_counts_cached_tokens_within_the_prompt_so_more_of_them_is_no_count(stream, details):
    # 1,000 prompt tokens of which 5,000 were cached billed $0.00975, "priced"; they cost $0.0035 at most (MONEY-T1).
    usage = {"prompt_tokens": 1000, "completion_tokens": 100, "prompt_tokens_details": details}
    adapter = _adapter(Upstream(_answer(stream, usage)), openai_fields=True)
    if stream:
        end = [event async for event in adapter.stream(_req())][-1]
        assert end.reply.content == "ANSWER" and not end.usage_reported
    else:
        reply_ = await adapter.complete(_req(stream=False))
        assert reply_.content == "ANSWER" and not reply_.usage.reported


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("cached, tokens, billed", [(5000, None, "maybe"), (1000, 1000, "yes")])
async def test_a_reply_openai_wrote_nothing_in_is_billed_only_by_counts_that_can_be(stream, cached, tokens, billed):
    adapter = _adapter(Upstream(_nothing_said(stream, cached)), openai_fields=True)
    with pytest.raises(ProviderError) as failed:
        if stream:
            [event async for event in adapter.stream(_req())]
        else:
            await adapter.complete(_req(stream=False))
    error = failed.value
    assert (error.billed.usage.input_tokens if error.billed else None) == tokens
    assert (from_stream_failure(error) if stream else from_routing_failure(error)).billed == billed
    # A stream had started, so its accounting has the call; a plain one is told as an answer that never came.
    assert (error.status, error.unanswered) == (502, not stream and billed == "maybe")


def _nothing_said(stream: bool, cached: int) -> httpx.Response:
    usage = {"prompt_tokens": 1000, "completion_tokens": 100, "prompt_tokens_details": {"cached_tokens": cached}}
    return _sse(_chunk({}), _chunk(usage=usage)) if stream else _ok(usage=usage, choices=[])


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_no_choice_beside_a_count_that_cannot_be_is_paid_for_once(harness, stream):  # noqa: F811
    # It was told as "not billed", sent to a second provider and paid for twice, with no row for the first run.
    first, second = Upstream(_nothing_said(stream, 5000)), FakeAdapter(reply(model="gpt-4o", provider="openai_eu"))
    harness.providers(openai=("gpt-4o", ("gpt-4o*",), _adapter(first, openai_fields=True)),
                      openai_eu=("gpt-4o", ("gpt-4o*",), second))
    harness.keys_mode()
    harness.budgets()
    key = await harness.issue("acme", limits=Limits(monthly_usd=10))
    r = await harness.chat(key, model="gpt-4o", max_tokens=200, stream=stream)
    assert (len(first.requests), second.requests) == (1, [])
    [row] = harness.usage_rows
    spent, held = await month_ledger(harness)
    assert spent > 200 * 10_000 and held == 0  # the bound: 200 output tokens at $10 per million, and the input
    if stream:
        assert '"code":"stream_cut_off_maybe_billed"' in r.text and '"billed":"maybe"' in r.text
        assert (row["provider"], row["cost_status"]) == ("openai", "estimated")
    else:
        assert (r.status_code, r.json()["error"]["code"]) == (502, "upstream_disconnected_maybe_billed")
        assert (r.headers["x-inferroute-billed"], r.headers["x-should-retry"]) == ("maybe", "false")
        assert (row["provider"], row["cost_status"]) == ("openai", "unknown")


@pytest.mark.asyncio
async def test_a_capped_tenant_pays_the_held_bound_for_an_answer_of_unknown_cost(harness):  # noqa: F811
    harness.providers(openai=("gpt-4o", ("gpt-4o*",), _adapter(Upstream(_answer(False, [1])))))
    harness.keys_mode()
    harness.budgets()
    key = await harness.issue("acme", limits=Limits(monthly_usd=0.02))
    # Each call may cost just over half the cap: the second fits only if the first was charged nothing.
    answers = [(await harness.chat(key, model="gpt-4o", max_tokens=1100)).status_code for _ in range(2)]
    assert answers == [200, 402]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("usage,counted", [
    ({"prompt_tokens": 9000.0, "completion_tokens": 12.0}, (9000, 12, 0)),
    ({"prompt_tokens": 9000, "completion_tokens": 12, "prompt_tokens_details": []}, (9000, 12, 0)),
    ({"prompt_tokens": 9000, "completion_tokens": 12, "prompt_tokens_details": {"cached_tokens": 8000}},
     (9000, 12, 8000)),
])
async def test_usage_that_can_be_read_is_a_price(stream, usage, counted):
    adapter = _adapter(Upstream(_answer(stream, usage)))
    if stream:
        end = [event async for event in adapter.stream(_req())][-1]
        assert end.usage_reported
        got = end.reply.usage
    else:
        got = (await adapter.complete(_req(stream=False))).usage
    assert (got.input_tokens, got.output_tokens, got.cache_read_tokens) == counted and got.reported


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_odd_fields_beside_an_answer_do_not_lose_it(stream):
    odd = {"model": 7, "id": 7}
    if stream:
        body = _sse(_chunk({"content": "ANSWER"}, ["stop"], **odd), _chunk(usage=USAGE))
        got = [event async for event in _adapter(Upstream(body)).stream(_req())][-1].reply
    else:
        body = httpx.Response(200, json={**odd, "usage": USAGE, "choices": [
            {"message": {"content": "ANSWER"}, "finish_reason": ["stop"]}]})
        got = await _adapter(Upstream(body)).complete(_req(stream=False))
    assert (got.content, got.model, got.id, got.finish_reason) == ("ANSWER", "gpt-4o", "7", "stop")


@pytest.mark.asyncio
@pytest.mark.parametrize("call", [{"id": 5, "function": {"name": "f"}}, {"id": "c1", "function": {"name": {"a": 1}}}])
async def test_a_streamed_tool_call_nobody_could_answer_is_refused_before_it_goes_out(call):
    error = await _stream_error(_sse(_chunk({"tool_calls": [{"index": 0, **call}]}), _chunk({}, "tool_calls")))
    assert "without an id or name" in error.message


@pytest.mark.asyncio
@pytest.mark.parametrize("number", ["9" * 5000, "[" * 150_000 + "]" * 150_000])
async def test_a_reply_python_cannot_read_is_the_providers_failure(number):
    body = '{"choices": [], "x": ' + number + "}"
    assert "unreadable" in (await _plain_error(httpx.Response(200, content=body))).message
    assert "unreadable" in (await _stream_error(httpx.Response(200, content=f"data: {body}\n\n"))).message


async def _stream_error(response: httpx.Response) -> ProviderError:
    with pytest.raises(ProviderError) as failed:
        [event async for event in _adapter(Upstream(response)).stream(_req())]
    return failed.value


@pytest.mark.asyncio
async def test_a_stream_that_is_done_with_usage_and_no_answer_was_billed():
    error = await _stream_error(_sse(_chunk(), _chunk(usage=USAGE)))
    assert error.billed.usage.output_tokens == 3_000 and from_stream_failure(error).billed == "yes"


@pytest.mark.asyncio
async def test_usage_still_being_counted_is_not_a_price():
    # vLLM can send the count so far with every chunk; this stream was cut off, not done.
    error = await _stream_error(_sse(_chunk({"content": "a"}, usage=USAGE), done=False))
    assert error.billed is None and from_stream_failure(error).billed == "maybe"


@pytest.mark.asyncio
async def test_a_200_whose_stream_never_starts_may_be_billed():
    error = await _stream_error(httpx.Response(200, content=b""))
    assert (error.status, error.unanswered, from_routing_failure(error).billed) == (502, True, "maybe")


@pytest.mark.asyncio
@pytest.mark.parametrize("chunk", [{"choices": 5}, {"choices": [{"delta": "x"}]}, {"x_groq": "x"}])
async def test_a_chunk_of_another_shape_is_the_providers_failure(chunk):
    error = await _stream_error(_sse(_chunk({"content": "a"}), chunk))
    assert "unreadable chunk" in error.message


# --- Lines ------------------------------------------------------------


async def _lines(*chunks: bytes) -> list[str]:
    async def body():
        for chunk in chunks:
            yield chunk
    return [line async for line in sse_lines(body())]


@pytest.mark.asyncio
@pytest.mark.parametrize("chunks,lines", [
    ((b"a\nb\r\nc\rd\n",), ["a", "b", "c", "d"]),
    ((b"a\r", b"\nb\n"), ["a", "b"]),  # one \r\n, cut between two chunks
    ((b"a\r", b"", b"\n", b"\nb"), ["a", "", "b"]),  # that \r\n, then an empty line
    ((b"a\r", b"b\r", b"\r"), ["a", "b", ""]),
    ((b"da", b"ta: x", b"y\n"), ["data: xy"]),
    (("caf\u00e9\n".encode()[:4], "caf\u00e9\n".encode()[4:]), ["caf\u00e9"]),  # a character cut in two
    (("a\u2028b\u2029c\u0085d\x0be\x0cf\x1cg\n".encode(),), ["a\u2028b\u2029c\u0085d\x0be\x0cf\x1cg"]),
    ((b"no end",), ["no end"]),
    ((), []),
])
async def test_a_line_ends_only_where_sse_says(chunks, lines):
    assert await _lines(*chunks) == lines


@pytest.mark.asyncio
@pytest.mark.parametrize("separator", ["\u2028", "\u2029", "\u0085"])
async def test_a_line_separator_in_the_text_reaches_the_client(separator):
    chunks = [_chunk({"content": f"a{separator}b"}), _chunk({}, "stop")]
    raw = "".join(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
    events = [e async for e in _adapter(Upstream(httpx.Response(200, content=raw.encode()))).stream(_req())]
    assert [e.text for e in events if isinstance(e, TextDelta)] == [f"a{separator}b"]
    assert isinstance(events[-1], StreamEnd)


# --- Tool calls -------------------------------------------------------


def _piece(arguments: str, **fields) -> dict:
    name = fields.pop("name", None)
    return _chunk({"tool_calls": [{**fields, "function": {"arguments": arguments, **({"name": name} if name else {})}}]})


async def _calls(*pieces: dict) -> list[tuple[str, str]]:
    events = [e async for e in _adapter(Upstream(_sse(*pieces, _chunk({}, "tool_calls")))).stream(_req())]
    streamed: dict[int, tuple[str, str]] = {}
    for event in events:
        if isinstance(event, ToolCallDelta):
            known = streamed.get(event.index, (event.id, ""))
            streamed[event.index] = (known[0], known[1] + event.arguments)
    whole = [(call.id, call.function.arguments) for call in events[-1].reply.tool_calls]
    assert list(streamed.values()) == whole  # what was streamed is what the reply says
    return whole


@pytest.mark.asyncio
@pytest.mark.parametrize("place", [{"index": 0}, {}])
async def test_two_calls_sent_at_one_index_stay_two_calls(place):
    assert await _calls(
        _piece('{"city": "Pune"}', id="a", name="get_weather", **place),
        _piece('{"city": ', id="b", name="get_weather", **place),
        _piece('"Delhi"}', **place),
    ) == [("a", '{"city": "Pune"}'), ("b", '{"city": "Delhi"}')]


@pytest.mark.asyncio
@pytest.mark.parametrize("later", [{}, {"id": "a"}, {"id": "a", "name": "f"}, {"id": "made-up"}])
async def test_a_piece_goes_on_with_the_call_at_its_index(later):
    assert await _calls(_piece('{"x"', index=0, id="a", name="f"), _piece(": 1}", index=0, **later)) == [
        ("a", '{"x": 1}')]


@pytest.mark.asyncio
async def test_calls_written_in_turns_keep_their_own_arguments():
    assert await _calls(
        _piece("{", index=0, id="a", name="f"), _piece("[", index=1, id="b", name="g"),
        _piece("}", index=0), _piece("]", index=1),
    ) == [("a", "{}"), ("b", "[]")]
    assert await _calls(  # with no index, the id says which
        _piece("{", id="a", name="f"), _piece("[", id="b", name="g"), _piece("}", id="a", name="f"),
    ) == [("a", "{}"), ("b", "[")]


@pytest.mark.asyncio
@pytest.mark.parametrize("later", [{}, {"name": "f"}])
async def test_a_known_id_goes_back_to_its_call_on_a_shared_index(later):
    assert await _calls(
        _piece("{", index=0, id="a", name="f"), _piece("[", index=0, id="b", name="g"),
        _piece("}", index=0, id="a", **later), _piece("]", index=0, id="b"),
    ) == [("a", "{}"), ("b", "[]")]


@pytest.mark.asyncio
async def test_two_indexes_are_two_calls_even_under_one_id():
    assert await _calls(_piece("{}", index=0, id="a", name="f"), _piece("[]", index=1, id="a", name="f")) == [
        ("a", "{}"), ("a", "[]")]
