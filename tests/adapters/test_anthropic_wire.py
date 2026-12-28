"""What Claude is asked and what its answer is read as, in the corners that cost money or a turn.

Where a system message may stand, which usage and model a reply is billed as, when a broken reply may have been
billed, and connections given back. The usual path is in test_anthropic_adapter.py and test_anthropic_stream.py.
"""
import asyncio
import time
from types import SimpleNamespace

import anyio
import httpx2
import pytest
from anthropic.lib.streaming import BetaAsyncMessageStreamManager
from prometheus_client import REGISTRY

from app.adapters import anthropic as anthropic_module
from app.adapters.anthropic import CLAUDE_REASONING_FORMAT, AnthropicAdapter, question_digest
from app.adapters.errors import ProviderError, ProviderUnreachable
from app.adapters.stream_events import TextDelta, ToolCallDelta
from app.gateway.models import InferRouteMessage, ReasoningDetail
from app.resilience.call_progress import tracking_progress
from tests.adapters.anthropic_fake import FakeAnthropic, fallback, message, sse_body, sse_events, text, tool_use
from tests.adapters.loopback_server import kept_once, loopback
from tests.adapters.test_anthropic_adapter import REMINDER, _adapter, _msgs, _req
from tests.adapters.test_anthropic_stream import _block, _end, _json_delta, _sse, _start, _text_delta
from tests.adapters.test_kept_connections import CLAUDE
from tests.virtual_time import run_in_virtual_time

SONNET, HAIKU = "claude-sonnet-5-5", "claude-haiku-5-5"  # both take a system message between turns


async def _complete(reply, request=None, **adapter):
    return await _adapter(FakeAnthropic(reply), **adapter).complete(request or _req())


async def _streamed(reply, request=None) -> list:
    return [event async for event in _adapter(FakeAnthropic(reply)).stream(request or _req())]


@pytest.mark.asyncio
async def test_the_latency_of_a_reply_is_in_milliseconds_and_a_write_may_take_half_a_minute(monkeypatch):
    monkeypatch.setattr(anthropic_module, "time", SimpleNamespace(monotonic=iter([10.0, 12.5]).__next__))
    claude = FakeAnthropic(message(text("hi")))
    adapter = _adapter(claude)
    assert (await adapter.complete(_req())).latency_ms == 2500.0
    assert adapter._timeout(SONNET).write == 30  # a server that stops reading is given up then


# -- What Claude is asked ------------------------------------------------------------------


def _turns(*turns: tuple[str, str], model: str = SONNET) -> list[tuple[str, object]]:
    params, _ = _adapter(FakeAnthropic()).build_params(
        _msgs(*({"role": role, "content": content} for role, content in turns), model=model))
    return [(turn["role"], turn["content"]) for turn in params["messages"]]


def _reminder(words: str) -> list[dict]:
    return [{"type": "text", "text": REMINDER.format(words)}]


def test_a_system_message_with_no_user_turn_beside_it_gets_a_turn_of_its_own():
    # Claude refuses one that does not follow a user turn. It is an instruction: it may not just go.
    assert _turns(("user", "hi"), ("assistant", "hello"), ("system", "Be terse."), ("assistant", "ok"),
                  ("user", "go"))[2] == ("user", _reminder("Be terse."))
    assert _turns(("user", "hi"), ("assistant", "hello"), ("system", "Be terse."))[2:] == [
        ("user", _reminder("Be terse."))]


def test_a_system_message_before_another_user_turn_is_a_reminder_on_every_model():
    # Claude takes one after a user turn only as the last message or right before an assistant turn.
    for after in ([("user", "more")], [("user", "more"), ("assistant", "ok"), ("user", "go")]):
        turns = _turns(("user", "hi"), ("system", "Be terse."), *after)
        assert "system" not in [role for role, _ in turns]
        assert REMINDER.format("Be terse.") in str([block.get("text") for block in turns[0][1]]).replace("\\n", "\n")


def test_system_messages_in_a_row_are_one():
    assert _turns(("user", "hi"), ("system", "Be terse."), ("system", "In French.")) == [
        ("user", "hi"), ("system", "Be terse.\n\nIn French.")]


def _system(*contents) -> list[dict]:
    params, _ = _adapter(FakeAnthropic()).build_params(
        _msgs(*({"role": "system", "content": content} for content in contents), {"role": "user", "content": "hi"}))
    return params["system"]


def test_an_empty_system_message_adds_nothing_to_the_prompt():
    [block] = _system("a", "", "b")
    assert block["text"] == "a\n\nb"


def test_an_unnamed_message_s_name_is_not_reported_as_left_out():
    def dropped(**fields) -> list[str]:
        return _adapter(FakeAnthropic()).build_params(_msgs({"role": "user", "content": "hi", **fields}))[1]

    assert "messages.name" in dropped(name="ada") and "messages.name" not in dropped()


def test_the_cache_scope_of_a_tenant_keeps_the_longest_lifetime_a_tool_asked_for():
    def tool(name: str, ttl: str) -> dict:
        return {"type": "function", "function": {"name": name, "parameters": {"type": "object"}},
                "cache_control": {"type": "ephemeral", "ttl": ttl}}

    request = _msgs({"role": "user", "content": "hi"}, tools=[tool("f", "1h"), tool("g", "5m")], user="t_1")
    params, _ = _adapter(FakeAnthropic(), cache_per_tenant=True).build_params(request)
    assert params["system"][0]["cache_control"]["ttl"] == "1h"  # else the 1-hour price buys five minutes


def test_only_whole_pieces_of_claude_s_thinking_go_back_to_claude():
    def detail(**fields) -> dict:
        return ReasoningDetail(format=CLAUDE_REASONING_FORMAT, **fields).model_dump(exclude_none=True)

    whole = [detail(type="reasoning.text", text="hm", signature="sig"), detail(type="reasoning.encrypted", data="xx")]
    # A client that lost the signature, the data or a model's name has nothing Claude would take: a 400 for the whole turn.
    broken = [detail(type="reasoning.text", text="hm"), detail(type="reasoning.encrypted"),
              detail(type="fallback", from_model=SONNET)]
    params, _ = _adapter(FakeAnthropic()).build_params(_msgs(
        {"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok", "reasoning_details": broken + whole},
        {"role": "user", "content": "go"}))
    assert params["messages"][1]["content"] == [{"type": "thinking", "thinking": "hm", "signature": "sig"},
                                                {"type": "redacted_thinking", "data": "xx"},
                                                {"type": "text", "text": "ok"}]


def test_a_question_s_digest_is_the_one_earlier_releases_gave_out():
    # Clients hold it between turns: a different one for the same question drops the thinking of every open run.
    assert question_digest(InferRouteMessage(role="user", content="2+2?")) == "5785c7b820e9c8e5ff9c9c7dd9a4c13b"


STRICT = {"type": "json_schema", "json_schema": {"name": "r", "strict": True, "schema": {
    "type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"], "additionalProperties": False}}}


@pytest.mark.asyncio
async def test_a_tenant_s_strict_schemas_are_checked_in_its_own_turn():
    adapter = _adapter(FakeAnthropic(message(text('{"a": "b"}'))))
    callers = []

    class Checks:
        """The schema checks, noting whose turn each took (app/adapters/schema_checks.py shares them out by caller)."""

        def __init__(self, checks):
            self._checks = checks

        async def schema_problem(self, schemas, *, caller):
            callers.append(caller)
            return await self._checks.schema_problem(schemas, caller=caller)

        async def violation(self, replies, *, caller):
            callers.append(caller)
            return await self._checks.violation(replies, caller=caller)

        async def close(self):
            await self._checks.close()

    adapter._schemas = Checks(adapter._schemas)
    try:
        await adapter.complete(_req(response_format=STRICT, user="t_1"))
    finally:
        await adapter.close()
    assert callers == ["t_1", "t_1"]


@pytest.mark.asyncio
async def test_a_tool_that_asks_for_no_strictness_is_not_held_to_any():
    # Its schema is not one a reply can be checked against, and nobody asked for that.
    tool = {"type": "function", "function": {"name": "f", "parameters": {
        "type": "object", "properties": {"a": {"type": "string", "pattern": "("}}}}}
    reply = await _complete(message(tool_use("c1", "f", {"a": "x"}), stop_reason="tool_use"),
                            _msgs({"role": "user", "content": "hi"}, tools=[tool]))
    assert [call.function.name for call in reply.tool_calls] == ["f"]


# -- What the answer is billed as ----------------------------------------------------------


@pytest.mark.asyncio
async def test_a_plain_reply_is_billed_at_its_own_tier_and_region_and_as_no_fallback():
    usage = {"input_tokens": 10, "output_tokens": 3, "service_tier": "priority", "inference_geo": "us"}
    reply = await _complete(message(text("hi"), usage=usage))
    assert (reply.usage.service_tier, reply.usage.inference_geo) == ("priority", "us")
    assert (reply.billed_usage, reply.fallback_from) == (None, None)


def _attempt(kind: str, model: str, tokens: int) -> dict:
    return {"type": kind, "model": model, "input_tokens": tokens, "output_tokens": 1, "cache_creation": None,
            "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}


@pytest.mark.asyncio
async def test_a_reply_with_one_attempt_listed_is_no_fallback():
    usage = {"input_tokens": 10, "output_tokens": 1, "iterations": [_attempt("message", SONNET, 10)]}
    reply = await _complete(message(text("hi"), usage=usage))
    assert (reply.billed_usage, reply.fallback_from) == (None, None)


@pytest.mark.asyncio
async def test_a_turn_that_stayed_with_the_fallback_is_billed_to_it_and_says_what_it_fell_back_from():
    # A sticky fallback: one attempt, by the fallback model, and no block that says so.
    usage = {"input_tokens": 10, "output_tokens": 1, "service_tier": "priority", "inference_geo": "us",
             "iterations": [_attempt("fallback_message", HAIKU, 10)]}
    reply = await _complete(message(text("hi"), model=HAIKU, usage=usage))
    assert [(part.model, part.input_tokens) for part in reply.billed_usage] == [(HAIKU, 10)]
    assert (reply.usage.service_tier, reply.usage.inference_geo, reply.fallback_from) == ("priority", "us", SONNET)


@pytest.mark.asyncio
async def test_a_fallback_named_by_its_block_is_from_the_model_the_block_names():
    usage = {"input_tokens": 10, "output_tokens": 1,
             "iterations": [_attempt("message", "claude-opus-5-5", 10), _attempt("fallback_message", HAIKU, 10)]}
    reply = await _complete(message(fallback("claude-opus-5-5", HAIKU), text("hi"), model=HAIKU, usage=usage))
    assert reply.fallback_from == "claude-opus-5-5" and len(reply.billed_usage) == 2


@pytest.mark.asyncio
async def test_a_tool_call_between_two_fallbacks_belongs_to_a_model_that_declined():
    reply = await _complete(message(fallback(SONNET, "claude-opus-5-5"), tool_use("no", "f", {}),
                                    fallback("claude-opus-5-5", HAIKU), tool_use("yes", "f", {}),
                                    stop_reason="tool_use"))
    assert [call.id for call in reply.tool_calls] == ["yes"]


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_the_latency_is_the_call_s_own_in_milliseconds(stream):
    body = sse_body(sse_events(message(text("hi"))))

    class Slow(httpx2.AsyncByteStream):
        async def __aiter__(self):
            await asyncio.sleep(0.05)
            yield body

    slow = httpx2.Response(200, headers={"content-type": "text/event-stream"}, stream=Slow())
    began = time.monotonic()
    reply = (await _streamed(slow))[-1].reply if stream else await _complete(slow)
    assert 45 <= reply.latency_ms <= (time.monotonic() - began) * 1000


# -- What the client is sent ---------------------------------------------------------------


@pytest.mark.asyncio
async def test_two_blocks_of_text_both_go_out():
    events = await _streamed(_sse([_start(), *_block(0, {"type": "text", "text": ""}, _text_delta("one ")),
                                   *_block(1, {"type": "text", "text": ""}, _text_delta("two")), *_end()]))
    assert [event.text for event in events if isinstance(event, TextDelta)] == ["one ", "two"]


@pytest.mark.asyncio
async def test_a_tool_call_s_empty_pieces_are_not_sent():
    # Claude opens every tool call's arguments with an empty piece.
    tool = {"type": "tool_use", "id": "c1", "name": "f", "input": {}}
    events = await _streamed(_sse([_start(), *_block(0, tool, _json_delta(""), _json_delta('{"a"'), _json_delta(":1}")),
                                   *_end("tool_use")]))
    assert [event for event in events if isinstance(event, ToolCallDelta)] == [
        ToolCallDelta(0, id="c1", name="f"), ToolCallDelta(0, arguments='{"a"'), ToolCallDelta(0, arguments=":1}")]


@pytest.mark.asyncio
async def test_pieces_that_are_not_whole_json_are_replaced_by_the_arguments_the_reply_has():
    tool = {"type": "tool_use", "id": "c1", "name": "f", "input": {}}
    events = await _streamed(_sse([_start(), *_block(0, tool, _json_delta('{"a": 1')), *_end("tool_use")]))
    sent = "".join(event.arguments for event in events if isinstance(event, ToolCallDelta))
    assert sent == '{"a": 1}' == events[-1].reply.tool_calls[0].function.arguments


# -- A reply that breaks, and the connection it came on --------------------------------------


class Body(httpx2.AsyncByteStream):
    """A streamed answer: `parts`, then `then` raised, if given. It notes being closed."""

    def __init__(self, *parts: bytes, then: Exception | None = None):
        self.parts, self.then, self.closed = parts, then, False

    async def __aiter__(self):
        for part in self.parts:
            yield part
        if self.then is not None:
            raise self.then

    async def aclose(self):
        self.closed = True

    def answer(self) -> httpx2.Response:
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, stream=self)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("failure, status", [(httpx2.ReadTimeout("quiet"), 504), (httpx2.ReadError("reset"), 502)])
async def test_a_reply_that_breaks_off_says_how_and_gives_its_connection_back(stream, failure, status):
    body = Body(sse_body([{"type": "ping"}, *([] if stream else [_start()])]), then=failure)
    with pytest.raises(ProviderError) as e:
        await (_streamed(body.answer()) if stream else _complete(body.answer()))
    assert (e.value.status, e.value.billable, body.closed) == (status, True, True)


@pytest.mark.asyncio
async def test_an_error_in_place_of_a_reply_is_free_and_after_the_first_event_may_be_billed():
    overloaded = {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}
    for before, billable in (([], False), ([_start()], True)):
        with pytest.raises(ProviderError) as e:
            await _complete(_sse([*before, overloaded]))
        assert (e.value.billable, e.value.overloaded) == (billable, not billable)
    with pytest.raises(ProviderError) as e:  # a stream's first event is where its caller could still go elsewhere
        await _streamed(_sse([overloaded]))
    assert e.value.overloaded and not e.value.billable


@pytest.mark.asyncio
@pytest.mark.parametrize("first, stream", [("message_start", False), ("content_block_stop", False),
                                           ("content_block_stop", True)])
@pytest.mark.parametrize("kind, status", [("timeout_error", 504), ("overloaded_error", 502)])
async def test_an_error_after_a_first_event_is_a_call_claude_had(first, stream, kind, status):
    # Claude was at work, so no other provider is asked, and paid, as well. A stream's client had nothing yet
    # when the first event is not the reply's start, and its attempt is judged as a plain call's.
    begun = _start() if first == "message_start" else {"type": first, "index": 0}
    error = {"type": "error", "error": {"type": kind, "message": "sorry"}}
    with pytest.raises(ProviderError) as e:
        await (_streamed if stream else _complete)(_sse([begun, error]))
    assert (e.value.status, e.value.billable) == (status, True)


@pytest.mark.asyncio
async def test_a_reply_nobody_can_read_is_logged_with_the_place_it_broke(monkeypatch, caplog):
    def broken(*args, **kwargs):
        raise IndexError("the reply's own words")

    monkeypatch.setattr(anthropic_module, "translate_reply", broken)
    with pytest.raises(ProviderError):
        await _complete(message(text("hi")))
    [line] = [r.getMessage() for r in caplog.records if "could not be read" in r.getMessage()]
    assert "IndexError" in line and "test_anthropic_wire.py" in line  # where it was raised, not who called that
    assert "own words" not in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("failure, status, message", [
    (httpx2.WriteTimeout("slow"), 504, "timed out waiting for Anthropic"),
    (httpx2.WriteError("gone"), 502, "could not reach Anthropic")])
async def test_a_request_that_was_never_sent_whole_says_so(failure, status, message):
    with pytest.raises(ProviderError) as e:
        await _complete(failure)
    assert (e.value.status, e.value.message, e.value.billable) == (status, message, False)


@pytest.mark.asyncio
async def test_a_stream_its_caller_abandons_gives_its_connection_back():
    body = Body(sse_body([_start(), *_block(0, {"type": "text", "text": ""}, _text_delta("hi")), *_end()]))
    stream = _adapter(FakeAnthropic(body.answer())).stream(_req())
    await anext(stream)
    assert not body.closed
    await stream.aclose()
    assert body.closed  # else each such stream would hold one of the pool's connections


def _on_close(monkeypatch, closing) -> None:
    """`closing` is awaited where the SDK closes a stream whose reply is read, before it does."""
    real = BetaAsyncMessageStreamManager.__aexit__

    async def slow(self, *error):
        await closing()
        await real(self, *error)

    monkeypatch.setattr(BetaAsyncMessageStreamManager, "__aexit__", slow)


def _warnings(caplog) -> int:
    return sum("closing the reply's stream" in record.getMessage() for record in caplog.records)


@pytest.mark.asyncio
async def test_a_reply_in_hand_does_not_wait_for_a_stream_that_never_closes(monkeypatch, caplog):
    assert (await _complete(message(text("hi")))).content == "hi" and _warnings(caplog) == 0
    monkeypatch.setattr(anthropic_module, "_CLOSE_WAIT_S", 0.05)
    _on_close(monkeypatch, asyncio.Event().wait)
    async with asyncio.timeout(30):
        assert (await _complete(message(text("hi")))).content == "hi"
    assert _warnings(caplog) == 1


@pytest.mark.asyncio
async def test_a_cancel_that_lands_while_the_stream_closes_does_not_lose_the_reply(monkeypatch):
    async def closing():
        scope.cancel()  # the call's deadline, just now: Claude has billed the reply already
        await asyncio.sleep(0)

    _on_close(monkeypatch, closing)
    reply = None
    with anyio.CancelScope() as scope:
        reply = await _complete(message(text("hi")))
    assert reply is not None and reply.content == "hi"


@pytest.mark.asyncio
@pytest.mark.usefixtures("every_close_is_soon")
async def test_a_claude_request_closed_unread_twice_ran_nowhere_and_is_sent_no_third_time():
    def resent() -> float:
        return REGISTRY.get_sample_value("inferroute_requests_resent_total", {"provider": "anthropic"}) or 0

    before = resent()
    async with loopback(kept_once(CLAUDE)) as server:
        adapter = AnthropicAdapter(base_url=server.url, api_key="sk-ant-test")
        try:
            await asyncio.gather(*(adapter.complete(_req(content=f"warm {n}")) for n in range(3)))
            with tracking_progress() as progress, pytest.raises(ProviderUnreachable) as e:
                await adapter.complete(_req(content="unlucky"))
        finally:
            await adapter.close()
    assert [body["messages"][0]["content"] for body in server.received[3:]] == ["unlucky", "unlucky"]
    assert not e.value.billable and progress.sent and progress.in_doubt == 0  # a call cut off now costs nothing
    assert resent() - before == 1


@pytest.mark.asyncio
async def test_close_closes_the_connections_calls_were_made_on():
    adapter = AnthropicAdapter(base_url="https://api.anthropic.test", api_key="sk-ant-test")
    clients = [adapter._client, adapter._probe_client]
    assert not any(client.is_closed() for client in clients)
    await adapter.close()
    assert all(client.is_closed() for client in clients)


def test_a_reply_in_hand_waits_five_seconds_for_its_stream_to_close(monkeypatch):
    _on_close(monkeypatch, asyncio.Event().wait)  # never

    async def handed_over_after() -> float:
        began = asyncio.get_running_loop().time()
        assert (await _complete(message(text("hi")))).content == "hi"
        return asyncio.get_running_loop().time() - began

    assert run_in_virtual_time(handed_over_after()) == pytest.approx(5.0)
