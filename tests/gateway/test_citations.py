"""The pages OpenAI's web search cites reach the caller: plain, streamed and from the cache (WIRE-C2).

web_search_options was sent on, since it changes the answer, and message.annotations was never read: the
caller paid for a search and got the text without its sources, with nothing to say so. Checked by the
official SDK, whose own types say what the shape is.
"""
import json

import httpx
import httpx2
import openai
import pytest

from app.adapters.openai import OpenAIAdapter
from app.adapters.stream_events import AnnotationsDelta
from app.cache.coalescer import RequestCoalescer
from app.cache.exact_cache import ExactMatchCache
from app.cache.pipeline import CachePipeline
from app.gateway.models import InferRouteRequest
from app.main import app
from tests.adapters.test_openai_stream import Upstream, _chunk, _sse

FIRST = {"type": "url_citation",
         "url_citation": {"start_index": 0, "end_index": 5, "title": "Forecast", "url": "https://a.example/paris"}}
SECOND = {"type": "url_citation",
          "url_citation": {"start_index": 7, "end_index": 12, "title": "Archive", "url": "https://b.example/"}}
# Beside a good answer, none of these may lose it, or reach a client whose SDK reads OpenAI's shape.
ODD = [None, 7, {}, {"type": "url_citation"}, {"type": "file_citation", "file_citation": {"file_id": "f"}},
       {"type": "url_citation", "url_citation": {"start_index": "x", "end_index": 5, "title": "T", "url": "u"}}]
USAGE = {"prompt_tokens": 20, "completion_tokens": 4}
ASK = {"model": "gpt-4o", "messages": [{"role": "user", "content": "Weather in Paris?"}]}


class Search:
    """OpenAI after a web search: `annotations` in the message, or in one stream chunk each."""

    def __init__(self, *annotations: object):
        self.annotations = list(annotations)
        self.calls = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        if not json.loads(request.content).get("stream"):
            message = {"role": "assistant", "content": "Sunny, 21 C.", "annotations": self.annotations}
            body = json.dumps({"id": "c1", "model": "gpt-4o", "usage": USAGE, "choices": [
                {"index": 0, "message": message, "finish_reason": "stop"}]})
            return httpx.Response(200, headers={"content-type": "application/json"}, content=body.encode())
        deltas = [{"role": "assistant", "content": "Sunny, 21 C."}, *({"annotations": [a]} for a in self.annotations)]
        chunks = [{"id": "c1", "model": "gpt-4o", "choices": [{"index": 0, "delta": d, "finish_reason": None}]}
                  for d in deltas]
        chunks.append({"id": "c1", "model": "gpt-4o", "usage": USAGE,
                       "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
        body = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=body.encode())


def _adapter(search) -> OpenAIAdapter:
    return OpenAIAdapter("https://api.openai.test/v1", "sk-test", openai_fields=True,
                         transport=httpx.MockTransport(search))


def _sdk(harness, search) -> openai.AsyncOpenAI:
    harness.open_mode()
    service = harness.providers(openai=("gpt-4o", ("gpt-*",), _adapter(search)))
    harness.set_state(cache_pipeline=CachePipeline(ExactMatchCache(harness.redis), None, RequestCoalescer(), service))
    return openai.AsyncOpenAI(api_key="ir-test-key", base_url="http://test/v1", max_retries=0,
                              http_client=httpx2.AsyncClient(transport=httpx2.ASGITransport(app=app)))


@pytest.mark.asyncio
async def test_a_plain_reply_and_its_cached_copy_name_their_sources(harness):
    search = Search(FIRST, SECOND)
    client = _sdk(harness, search)
    replies = [await client.chat.completions.create(**ASK, web_search_options={}) for _ in range(2)]
    assert [r.x_routing["cache_status"] for r in replies] == ["upstream", "exact"] and search.calls == 1
    for reply in replies:
        assert [a.model_dump() for a in reply.choices[0].message.annotations] == [FIRST, SECOND]


@pytest.mark.asyncio
async def test_a_stream_names_them_all_at_once_just_before_it_finishes(harness):
    stream = await _sdk(harness, Search(FIRST, SECOND)).chat.completions.create(**ASK, stream=True)
    choices = [chunk.choices[0] async for chunk in stream if chunk.choices]
    deltas = [choice.delta.model_dump(exclude_unset=True) for choice in choices]
    assert deltas[-2:] == [{"annotations": [FIRST, SECOND]}, {}] and choices[-1].finish_reason == "stop"
    assert not any("annotations" in delta for delta in deltas[:-2])
    assert "".join(d.get("content") or "" for d in deltas) == "Sunny, 21 C."


TEXT = {"role": "assistant", "content": "Sunny, 21 C."}
CALL = {"tool_calls": [{"index": 0, "id": "t1", "type": "function", "function": {"name": "ls", "arguments": "{}"}}]}
USED = _chunk(usage=USAGE)
# Two lists of citations, wherever OpenAI may put them around the rest of a stream.
STREAMS = {
    "one chunk each": [_chunk(TEXT), _chunk({"annotations": [FIRST]}), _chunk({"annotations": [SECOND]}),
                       _chunk({}, "stop"), USED],
    "the last beside the finish reason": [_chunk(TEXT), _chunk({"annotations": [FIRST]}),
                                          _chunk({"annotations": [SECOND]}, "stop"), USED],
    "beside the text": [_chunk({**TEXT, "annotations": [FIRST]}), _chunk({"content": "", "annotations": [SECOND]}),
                        _chunk({}, "stop"), USED],
    "around a tool call": [_chunk(TEXT), _chunk({"annotations": [FIRST]}), _chunk(CALL),
                           _chunk({"annotations": [SECOND]}), _chunk({}, "tool_calls"), USED],
    "after the finish reason": [_chunk(TEXT), _chunk({"annotations": [FIRST]}), _chunk({}, "stop"),
                                _chunk({"annotations": [SECOND]}), USED],
    "beside the usage": [_chunk(TEXT), _chunk({"annotations": [FIRST]}),
                         _chunk({"annotations": [SECOND]}, "stop", usage=USAGE)],
}


@pytest.mark.asyncio
@pytest.mark.parametrize("chunks", STREAMS.values(), ids=STREAMS)
@pytest.mark.parametrize("asked", [{}, {"stream_options": {"include_usage": True}}], ids=["", "usage"])
async def test_the_sdks_stream_helper_reads_a_stream_with_citations_to_its_end(harness, chunks, asked):
    # It joins the lists of two deltas by each entry's "index", and OpenAI's citations have none: a second list
    # ended the caller's stream with a RuntimeError, part-way through an answer it had paid for.
    client = _sdk(harness, Upstream(_sse(*chunks)).handler)
    async with client.chat.completions.stream(**ASK, **asked) as stream:
        said = (await stream.get_final_completion()).choices[0]
    assert said.message.content == "Sunny, 21 C." and len(said.message.tool_calls or []) == (CALL in _deltas(chunks))
    assert [a.model_dump() for a in said.message.annotations] == [FIRST, SECOND]


def _deltas(chunks: list[dict]) -> list[dict]:
    return [choice["delta"] for chunk in chunks for choice in chunk["choices"]]


@pytest.mark.asyncio
@pytest.mark.parametrize("last", [[], [{"error": {"message": "overloaded", "type": "server_error"}}]],
                         ids=["no finish reason", "an error"])
async def test_a_stream_that_breaks_off_ends_in_its_error_and_names_no_pages(harness, last):
    chunks = [_chunk(TEXT), _chunk({"annotations": [FIRST]}), _chunk({"annotations": [SECOND]}), *last]
    client = _sdk(harness, Upstream(_sse(*chunks, done=False)).handler)
    deltas = []
    with pytest.raises(openai.APIError) as broke:
        async for chunk in await client.chat.completions.create(**ASK, stream=True):
            deltas.append(chunk.choices[0].delta.model_dump(exclude_unset=True))
    assert broke.value.code == "stream_cut_off_maybe_billed"
    assert deltas == [{"role": "assistant", "content": ""}, {"content": "Sunny, 21 C."}]


@pytest.mark.asyncio
async def test_a_reply_that_cites_nothing_has_no_annotations(harness):
    client = _sdk(harness, Search())
    assert "annotations" not in (await client.chat.completions.create(**ASK)).choices[0].message.model_fields_set


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_an_annotation_not_in_openais_shape_is_left_out_and_the_answer_kept(stream):
    adapter = _adapter(Search(*ODD, FIRST))
    request = InferRouteRequest.model_validate({**ASK, "stream": stream})
    if stream:
        events = [event async for event in adapter.stream(request)]
        reply = events[-1].reply
        assert [len(e.annotations) for e in events if isinstance(e, AnnotationsDelta)] == [1]
    else:
        reply = await adapter.complete(request)
    assert reply.content == "Sunny, 21 C." and [a.model_dump() for a in reply.annotations] == [FIRST]


@pytest.mark.asyncio
@pytest.mark.parametrize("annotations", ["many", {"a": 1}, 7])
async def test_annotations_that_are_no_list_are_none(annotations):
    search = Search()
    search.annotations = annotations
    assert (await _adapter(search).complete(InferRouteRequest.model_validate(ASK))).annotations is None


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True])
async def test_half_a_letter_in_a_title_does_not_end_the_reply(harness, stream):
    cut = {"type": "url_citation", "url_citation": {**FIRST["url_citation"], "title": "Rain \ud83d"}}
    harness.open_mode()
    harness.providers(openai=("gpt-4o", ("gpt-*",), _adapter(Search(cut))))
    r = await harness.chat(model="gpt-4o", stream=stream)
    assert r.status_code == 200 and '"error"' not in r.text and "Sunny" in r.text
    assert "Rain \ufffd" in r.text or "Rain \\ufffd" in r.text


@pytest.mark.asyncio
async def test_an_assistant_turn_replayed_with_its_citations_is_taken(harness):
    client = _sdk(harness, Search(FIRST))
    said = (await client.chat.completions.create(**ASK)).choices[0].message
    turns = [*ASK["messages"], said.model_dump(exclude_none=True), {"role": "user", "content": "And tomorrow?"}]
    again = await client.chat.completions.create(model="gpt-4o", messages=turns)
    assert again.choices[0].message.annotations
