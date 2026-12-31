"""A provider that sends signs of life and nothing else is given up (ROUTE-C2).

Every byte met the read timeout, so a Claude that stalled behind its pings held each call to its whole
deadline and no breaker heard of it: 14 plain calls of 14, one after another. Here time passes on the
loop's own clock (tests/virtual_time.py), and each body says what comes when.
"""
import asyncio
import json
from types import SimpleNamespace

import httpx
import httpx2
import pytest

from app.adapters.anthropic import AnthropicAdapter
from app.adapters.errors import FailureKind, ProviderError
from app.adapters.openai import OpenAIAdapter
from app.adapters.schema_check import SchemaChecker
from app.adapters.silence import SILENCE_PER_READ_TIMEOUT, UNSEEN_WORK_S, silence_limit_s
from app.adapters.stream_events import StillWriting, StreamEnd, TextDelta
from app.gateway.models import InferRouteRequest
from app.resilience.breakers import TENANT_HEADER
from app.resilience.circuit_breaker import CircuitBreaker, CircuitBreakerState
from app.resilience.timeouts import ReadTimeouts
from app.routing.provider_registry import ProviderRegistry
from app.routing.routing_service import RoutingService
from tests.adapters.anthropic_fake import sse_body
from tests.adapters.test_anthropic_stream import _block, _end, _json_delta, _start, _text_delta
from tests.adapters.test_openai_stream import USAGE, _body, _chunk
from tests.gateway.app_harness import FakeAdapter, reply
from tests.virtual_time import run_in_virtual_time

pytestmark = pytest.mark.filterwarnings("ignore:The executor did not finish")  # its 300 s pass at once here

LIMIT_S = 240.0  # twice the read timeout of 120 s
PING_S = 15.0
SCHEMA = {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"], "additionalProperties": False}


class Paced:
    """A body: each number is a time in which only `life` arrives, once every PING_S; each bytes a part of the reply."""

    def __init__(self, life: bytes, *parts: bytes | float):
        self.life, self.parts, self.closed = life, parts, False

    async def __aiter__(self):
        for part in self.parts:
            if isinstance(part, bytes):
                yield part
                continue
            until = asyncio.get_running_loop().time() + part
            while (left := until - asyncio.get_running_loop().time()) > 0:
                await asyncio.sleep(min(left, PING_S))
                yield self.life

    async def aclose(self):
        self.closed = True


class ClaudeBody(Paced, httpx2.AsyncByteStream):
    def __init__(self, *parts):
        super().__init__(b'event: ping\ndata: {"type": "ping"}\n\n',
                         *(part if isinstance(part, float) else sse_body(part) for part in parts))


class OpenAIBody(Paced, httpx.AsyncByteStream):
    pass


def _ask(stream: bool, **fields) -> InferRouteRequest:
    return InferRouteRequest.model_validate({"model": "m", "messages": [{"role": "user", "content": "hi"}],
                                             "stream": stream, **fields})


def _ended(adapter, request: InferRouteRequest, reading_s: float = 0.0) -> tuple[float, ProviderError | str]:
    """After how long the call ended, and with what: its error, or the text of its reply."""
    async def call():
        loop = asyncio.get_running_loop()
        began = loop.time()
        try:
            if not request.stream:
                said = (await adapter.complete(request)).content
                return loop.time() - began, said
            last = None
            async for event in adapter.stream(request):
                last = event
                await asyncio.sleep(reading_s)
            assert isinstance(last, StreamEnd)
            return loop.time() - began, last.reply.content
        except ProviderError as error:
            return loop.time() - began, error

    return run_in_virtual_time(call())


def _claude(body: ClaudeBody, **adapter) -> AnthropicAdapter:
    def answer(request):
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, stream=body)

    return AnthropicAdapter(base_url="https://api.anthropic.test/v1", api_key="sk-ant-test",
                            http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(answer)),
                            **{"read_timeouts": ReadTimeouts(120.0), **adapter})


def _ask_claude(stream: bool, **fields) -> InferRouteRequest:
    return _ask(stream, **{"model": "claude-sonnet-5-5", **fields})


def _is_a_timeout_that_may_be_billed(error, model: str) -> None:
    assert isinstance(error, ProviderError)
    assert (error.kind, error.status) == (FailureKind.PROVIDER, 504)
    assert error.unanswered and error.billable and not error.provider_answered  # never repeated, and on the breakers
    assert error.model == model


# -- Claude: pings ---------------------------------------------------------------------------------------------------
TEXT = {"type": "text", "text": ""}
TOOL = {"type": "tool_use", "id": "c1", "name": "f", "input": {}}
THINKING = {"type": "thinking", "thinking": "", "signature": ""}
OPEN_TEXT = [_start(), *_block(0, TEXT, _text_delta("hi"))[:-1]]
STALLS = 7200.0


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("before", [[], [_start()], OPEN_TEXT, [_start(), *_block(0, TOOL)], [*OPEN_TEXT[:-1], {
    "type": "content_block_stop", "index": 0}]],
    ids=["before a word", "started", "mid text", "after a tool call", "between blocks"])
def test_a_claude_that_only_pings_is_given_up_after_twice_the_read_timeout(before, stream):
    body = ClaudeBody(before, STALLS)
    after_s, error = _ended(_claude(body), _ask_claude(stream))
    assert after_s == LIMIT_S
    _is_a_timeout_that_may_be_billed(error, "claude-sonnet-5-5")
    assert "pings" in str(error) and body.closed


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("block", [THINKING, TOOL], ids=["thinking", "a tool's input"])
def test_a_claude_at_work_out_of_sight_has_fifteen_minutes(block, stream):
    """Its thinking is not shown, and a tool's input is held back until a parameter is whole."""
    after_s, error = _ended(_claude(ClaudeBody([_start(), *_block(0, block)[:-1]], STALLS)), _ask_claude(stream))
    assert after_s == UNSEEN_WORK_S
    _is_a_timeout_that_may_be_billed(error, "claude-sonnet-5-5")


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("fields", [
    {"response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": SCHEMA, "strict": True}}},
    {"tools": [{"type": "function", "function": {"name": "f", "parameters": SCHEMA, "strict": True}}]},
], ids=["a schema", "a strict tool"])
def test_so_has_one_whose_reply_is_checked_before_it_is_sent_once_it_has_begun(fields, stream, monkeypatch):
    async def valid(self, schemas, caller):  # the real check runs in a process of its own, on real time
        return None

    monkeypatch.setattr(SchemaChecker, "schema_problem", valid)
    begun = _ended(_claude(ClaudeBody(OPEN_TEXT, STALLS)), _ask_claude(stream, **fields))
    assert begun[0] == UNSEEN_WORK_S
    assert _ended(_claude(ClaudeBody([], STALLS)), _ask_claude(stream, **fields))[0] == LIMIT_S  # not before


@pytest.mark.parametrize("stream", [False, True])
def test_a_healthy_claude_that_thinks_for_half_an_hour_and_writes_long_tool_inputs_is_never_cut(stream):
    nothing_new = {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": ""}}
    thinking = _block(0, THINKING)
    writing = _block(1, TOOL, _json_delta('{"a": "long"}'))
    answer = _block(2, TEXT, _text_delta("done"))
    body = ClaudeBody([], 200.0, [_start(), thinking[0]], 800.0, *[[nothing_new], 60.0] * 30, [thinking[-1]], 230.0,
                      writing[:1], 850.0, writing[1:], 230.0, answer[:2], 230.0, [answer[-1], *_end()])
    after_s, said = _ended(_claude(body), _ask_claude(stream))
    assert said == "done" and after_s == 200 + 800 + 30 * 60 + 230 + 850 + 230 + 230


def test_a_client_that_reads_slowly_is_not_claudes_silence():
    events = [_start(), *_block(0, TEXT, _text_delta("a"), _text_delta("b")), *_end()]
    assert _ended(_claude(ClaudeBody(events)), _ask_claude(True), reading_s=1000.0)[1] == "ab"


def test_a_model_with_a_longer_read_timeout_may_be_silent_for_longer():
    timeouts = ReadTimeouts(120.0, (("claude-opus-*", 600.0),))
    assert silence_limit_s(timeouts, "claude-opus-5-5") == 600.0 * SILENCE_PER_READ_TIMEOUT
    for model, limit_s in (("claude-opus-5-5", 1200.0), ("claude-sonnet-5-5", LIMIT_S)):
        adapter = _claude(ClaudeBody(OPEN_TEXT, STALLS), read_timeouts=timeouts)
        assert _ended(adapter, _ask_claude(True, model=model))[0] == limit_s
    thinks = ClaudeBody([_start(), *_block(0, THINKING)[:-1]], STALLS)
    assert _ended(_claude(thinks, read_timeouts=timeouts), _ask_claude(True, model="claude-opus-5-5"))[0] == 1200.0


@pytest.mark.parametrize("stream", [False, True])
def test_five_silent_calls_shut_claude_and_no_other_provider_is_asked_for_any_of_them(stream):
    """Claude may be billing each: it is not sent again. The sixth goes elsewhere at once."""
    async def first(providers, request=None):
        return providers[0]

    registry = ProviderRegistry(strategy=SimpleNamespace(select=first))
    claude, other = _claude(ClaudeBody([], STALLS)), FakeAdapter(reply(provider="openai"))
    registry.register("anthropic", claude, "http://a", default_model="claude-sonnet-5-5", model_patterns=("claude-*",))
    registry.register("openai", other, "http://o", default_model="gpt-4o-mini", model_patterns=("gpt-*",))
    service = RoutingService(registry)
    for provider in ("anthropic", "openai"):
        service.register_circuit_breaker(provider, CircuitBreaker(provider, failure_threshold=5, cooldown_seconds=15))

    async def calls():
        call = service.open_stream if stream else service.route
        for tenant in "abcde":
            with pytest.raises(ProviderError):
                await call(_ask(stream, model="auto"), {TENANT_HEADER: tenant})
        assert service._circuit_breakers["anthropic"].state is CircuitBreakerState.OPEN
        assert other.requests == []
        await call(_ask(stream, model="auto"), {TENANT_HEADER: "f"})
        assert len(other.requests) == 1

    run_in_virtual_time(calls())


# -- OpenAI-compatible: comments, empty chunks, blank lines ----------------------------------------------------------
def _openai(body: OpenAIBody, **adapter) -> OpenAIAdapter:
    def answer(request):
        kind = "text/event-stream" if json.loads(request.content).get("stream") else "application/json"
        return httpx.Response(200, headers={"content-type": kind}, stream=body)

    return OpenAIAdapter("https://vllm.test/v1", "sk-test", transport=httpx.MockTransport(answer),
                         **{"read_timeouts": ReadTimeouts(120.0), **adapter})


COMMENT = b": keep-alive\n\n"
EMPTY_CHUNK = _body(_chunk({}), done=False)
NO_CHOICES = _body(_chunk(), done=False)
EMPTY_TEXT = _body(_chunk({"role": "assistant", "content": ""}), done=False)
FIRST = _body(_chunk({"role": "assistant", "content": "hi"}), done=False)
LAST = _body(_chunk({}, "stop"), _chunk(usage=USAGE))


@pytest.mark.parametrize("life", [COMMENT, EMPTY_CHUNK, NO_CHOICES, EMPTY_TEXT, b"\n"])
@pytest.mark.parametrize("before", [[], [FIRST]], ids=["before a word", "mid text"])
def test_an_openai_stream_of_nothing_but_signs_of_life_is_given_up(life, before):
    body = OpenAIBody(life, *before, STALLS)
    after_s, error = _ended(_openai(body), _ask(True))
    # The first chunk starts the reply, though empty: the silence runs from there.
    starts_late = not before and life not in (COMMENT, b"\n")
    assert after_s == LIMIT_S + (PING_S if starts_late else 0)
    assert (error.kind, error.status, error.provider_answered) == (FailureKind.PROVIDER, 504, False)
    assert body.closed


@pytest.mark.parametrize("life", [b"\n", b" \r\n"])
def test_a_plain_reply_of_nothing_but_blank_lines_is_given_up(life):
    body = OpenAIBody(life, STALLS)
    after_s, error = _ended(_openai(body), _ask(False))
    assert after_s == LIMIT_S and body.closed
    _is_a_timeout_that_may_be_billed(error, "m")


def test_a_plain_reply_after_blank_lines_is_read_whole():
    whole = json.dumps({"id": "c", "model": "m", "usage": USAGE, "choices": [
        {"index": 0, "message": {"role": "assistant", "content": "hé"}, "finish_reason": "stop"}]},
        ensure_ascii=False).encode()
    body = OpenAIBody(b"\n", 200.0, whole[:1], 200.0, whole[1:])
    assert _ended(_openai(body), _ask(False)) == (400.0, "hé") and body.closed


@pytest.mark.parametrize("piece", [
    _chunk({"reasoning_content": "hm"}), _chunk({"reasoning": "hm"}), _chunk({"content": "x"}),
    _chunk({"tool_calls": [{"index": 0, "id": "c", "function": {"name": "f", "arguments": ""}}]}),
    _chunk({}, usage={"prompt_tokens": 20, "completion_tokens": 1}),
])
def test_a_model_that_says_something_now_and_then_is_never_cut(piece):
    """Reasoning too, which no event tells of."""
    said = _body(piece, done=False)
    body = OpenAIBody(COMMENT, FIRST, *[230.0, said] * 20, 230.0, LAST)
    after_s, text = _ended(_openai(body), _ask(True))
    assert after_s == 21 * 230 and text.startswith("hi")


def test_the_finish_reason_and_the_usage_are_something_said_too():
    finish, usage = _body(_chunk({}, "stop"), done=False), _body(_chunk(usage=USAGE), done=False)
    body = OpenAIBody(COMMENT, FIRST, 230.0, finish, 230.0, usage, b"data: [DONE]\n\n")
    assert _ended(_openai(body), _ask(True)) == (460.0, "hi")


def test_a_slow_reader_is_not_an_openai_providers_silence():
    body = OpenAIBody(COMMENT, FIRST, COMMENT, COMMENT, _body(_chunk({"content": "!"}), done=False), COMMENT, LAST)
    assert _ended(_openai(body), _ask(True), reading_s=1000.0)[1] == "hi!"


def test_an_openai_model_with_a_longer_read_timeout_may_be_silent_for_longer():
    timeouts = ReadTimeouts(120.0, (("slow-*", 600.0),))
    for stream, life in ((True, COMMENT), (False, b"\n")):
        adapter = _openai(OpenAIBody(life, STALLS), read_timeouts=timeouts)
        assert _ended(adapter, _ask(stream, model="slow-1"))[0] == 1200.0


# -- what the breakers hear of it ------------------------------------------------------------------------------------
def _claude_that(block: dict, *deltas: dict) -> AnthropicAdapter:
    """It opens `block`, and then sends a delta a second, and only pings once those are out."""
    opened, *written = _block(0, block, *deltas)[:-1]
    return _claude(ClaudeBody([_start(), opened], *(part for delta in written for part in (1.0, [delta])), STALLS))


def _openai_that(piece: bytes) -> OpenAIAdapter:
    return _openai(OpenAIBody(COMMENT, FIRST, *([1.0, piece] * 6), STALLS))


@pytest.mark.parametrize("adapter, model, at_work", [
    (lambda: _claude_that(THINKING, *[{"delta": {"type": "thinking_delta", "thinking": ""}}] * 6), "claude-sonnet-5-5", True),
    (lambda: _claude_that(TOOL, _json_delta('{"a": "'), *[_json_delta("x")] * 5), "claude-sonnet-5-5", True),
    (lambda: _claude_that(THINKING), "claude-sonnet-5-5", False),
    (lambda: _openai_that(_body(_chunk({"reasoning_content": "hm"}), done=False)), "m", True),
    (lambda: _openai_that(EMPTY_CHUNK), "m", False),
    (lambda: _openai_that(COMMENT), "m", False),
], ids=["thinks", "writes a tool's input", "only pings", "reasons", "empty chunks", "only comments"])
def test_a_provider_that_works_out_of_sight_passes_its_test_and_one_that_only_pings_does_not(adapter, model, at_work):
    """What it writes has no event of its own. The breakers hear that it wrote, and the client gets nothing."""
    async def call():
        registry = ProviderRegistry(strategy_name="round_robin")
        registry.register("p", adapter(), "http://p", default_model=model, model_patterns=("*",))
        service = RoutingService(registry)
        breaker = CircuitBreaker("p", failure_threshold=5, cooldown_seconds=15, half_open_max_calls=1,
                                 clock=asyncio.get_running_loop().time)
        service.register_circuit_breaker("p", breaker)
        failed = [(source, await breaker.admit(source)) for source in "abcde"]
        for _, admission in failed:
            await breaker.record_start(admission)
        await asyncio.sleep(120)  # replies that began and stalled
        for source, admission in failed:
            await breaker.record_failure(admission, source)
        await asyncio.sleep(15)
        assert breaker.state is CircuitBreakerState.HALF_OPEN
        opened = await service.open_stream(_ask(True, model="auto"), {TENANT_HEADER: "x"})
        passed_on = []

        async def read():
            async for event in opened:
                passed_on.append(event)

        reading = asyncio.create_task(read())
        await asyncio.sleep(20)
        state = breaker.state
        reading.cancel()
        await asyncio.wait([reading])
        await opened.aclose()
        assert not any(isinstance(event, StillWriting) for event in passed_on)
        assert all(event == TextDelta("hi") for event in passed_on)
        return state

    assert run_in_virtual_time(call()) is (CircuitBreakerState.CLOSED if at_work else CircuitBreakerState.HALF_OPEN)
