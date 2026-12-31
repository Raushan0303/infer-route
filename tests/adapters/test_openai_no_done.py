"""A stream whose answer is whole ends, whether or not the server says [DONE] and closes (WIRE-W2).

Some OpenAI-compatible servers send the finish reason and the usage, and then
leave the connection open. The gateway waited for more until its read timeout
and told the client that a whole answer had failed.
"""
import json
import time

import httpx
import pytest

from app.adapters import openai
from app.adapters.errors import ProviderError
from app.adapters.openai import ChunkReader, OpenAIAdapter
from app.adapters.stream_events import StreamEnd, TextDelta
from tests.adapters.loopback_server import Abrupt, loopback
from tests.adapters.test_openai_stream import USAGE, _body, _chunk, _req

# No length and no chunks: the body ends when the connection does.
HEAD = b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\n\r\n"
TEXT = _chunk({"role": "assistant", "content": "Hi"})
FINISH = _chunk({}, "stop")
COUNT = _chunk(usage=USAGE)


async def _stream(out: bytes, monkeypatch, *, read_s: float = 30.0) -> tuple[list, float]:
    async with loopback(lambda served, body: out) as server:
        adapter = OpenAIAdapter(server.url, "")
        monkeypatch.setattr(adapter, "_timeout", lambda model: httpx.Timeout(read_s))
        began = time.monotonic()
        try:
            return [event async for event in adapter.stream(_req())], time.monotonic() - began
        finally:
            await adapter.close()


def _whole(events: list) -> StreamEnd:
    end = events[-1]
    assert isinstance(end, StreamEnd) and [e.text for e in events if isinstance(e, TextDelta)] == ["Hi"]
    assert (end.reply.content, end.reply.finish_reason) == ("Hi", "stop")
    return end


@pytest.mark.asyncio
@pytest.mark.parametrize("chunks", [(TEXT, FINISH, COUNT), (TEXT, _chunk({}, "stop", usage=USAGE))],
                         ids=["usage apart", "usage with the finish reason"])
async def test_an_answer_with_its_count_does_not_wait_for_a_done_that_never_comes(monkeypatch, chunks):
    monkeypatch.setattr(openai, "DONE_WAIT_S", 0.2)
    events, took = await _stream(HEAD + _body(*chunks, done=False), monkeypatch)
    end = _whole(events)
    assert end.usage_reported and end.reply.usage.output_tokens == 4
    assert took < 10  # the read timeout is 30


def test_an_answer_is_whole_once_it_has_its_finish_reason_and_its_count_and_not_with_one_of_them():
    """Only a whole answer stops waiting: a count that comes 3 s after the finish reason is still what the call costs."""
    for first, second in ((FINISH, COUNT), (COUNT, FINISH)):
        reader = ChunkReader("openai", "gpt-4o")
        for chunk, whole in ((TEXT, False), (first, False), (second, True)):
            reader.feed(f"data: {json.dumps(chunk)}")
            assert reader.whole is whole
    assert openai.DONE_WAIT_S == 2.0  # as CHANGES-agents-gateway.md tells the owner


@pytest.mark.asyncio
async def test_a_count_that_comes_again_after_the_finish_reason_is_the_last_one(monkeypatch):
    """vLLM can count in every chunk: what comes within the wait is still read."""
    final = {**USAGE, "completion_tokens": 9}
    events, _ = await _stream(HEAD + _body(TEXT, _chunk({}, "stop", usage=USAGE), _chunk(usage=final)), monkeypatch)
    assert _whole(events).reply.usage.output_tokens == 9


@pytest.mark.asyncio
@pytest.mark.parametrize("out", [HEAD, b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: 9999\r\n\r\n"],
                         ids=["left open", "dropped"])
async def test_a_finished_answer_without_its_count_is_served_and_its_cost_is_estimated(monkeypatch, out):
    body = out + _body(TEXT, FINISH, done=False)
    events, _ = await _stream(body if out is HEAD else Abrupt(body), monkeypatch, read_s=0.3)
    assert not _whole(events).usage_reported


@pytest.mark.asyncio
async def test_an_answer_that_never_finished_is_still_a_failure(monkeypatch):
    with pytest.raises(ProviderError) as failed:
        await _stream(HEAD + _body(TEXT, COUNT, done=False), monkeypatch, read_s=0.3)
    assert failed.value.status == 504


@pytest.mark.asyncio
async def test_an_error_said_after_the_answer_is_still_an_error(monkeypatch):
    with pytest.raises(ProviderError):
        await _stream(HEAD + _body(TEXT, FINISH, COUNT, {"error": {"message": "boom"}}, done=False), monkeypatch)
